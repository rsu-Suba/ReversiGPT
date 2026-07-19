import numpy as np
import random
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import argparse
import math
import time
import sys
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from AI.cpp.reversi_bitboard_cpp import ReversiBitboard
from AI.cpp.reversi_mcts_cpp import MCTS
from AI.models.model_selector import try_load_model
from AI.config_loader import load_config
from keras import mixed_precision

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='m2')
parser.add_argument('--model_path', type=str, default=None, help='Direct path to model file')
parser.add_argument('--games', type=int, default=10)
parser.add_argument('--batch', type=int, default=8)
args = parser.parse_args()

config = load_config(args)
try: mixed_precision.set_global_policy('mixed_float16')
except: pass

MCTS_SIMS_PER_MOVE = 256
C_PUCT = 7.5
MODEL_PATH = args.model_path if args.model_path else config.get('model_save_path', './models/TF/model.h5')

class GlobalPredictor:
    def __init__(self, model_path, config):
        self.model = try_load_model(model_path, config)
        self.num_inputs = len(self.model.inputs) if hasattr(self.model, 'inputs') else 1
        
        input_shape = self.model.inputs[0].shape
        self.is_3_plane = (input_shape[-1] == 3)
        
        self.request_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.MAX_BATCH_SIZE = 256

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[self.MAX_BATCH_SIZE, 128], dtype=tf.int8),
            tf.TensorSpec(shape=[self.MAX_BATCH_SIZE], dtype=tf.int32)
        ], jit_compile=True)
        def predict_step(b, p):
            bs = tf.shape(b)[0]
            b2d = tf.reshape(b[:, :64], (bs, 8, 8))
            legal2d = tf.reshape(b[:, 64:], (bs, 8, 8))
            pval = tf.reshape(tf.cast(p, tf.int8), (bs, 1, 1))
            me = tf.cast(tf.equal(b2d, pval), tf.float32); opp = tf.cast(tf.equal(b2d, 3 - pval), tf.float32)
            
            if self.is_3_plane:
                legal = tf.cast(legal2d, tf.float32)
                planes = tf.stack([me, opp, legal], axis=-1)
            else:
                planes = tf.stack([me, opp], axis=-1)
                
            if self.num_inputs == 1: out = self.model(planes, training=False)
            else:
                dummy = [planes] + [tf.zeros_like(planes) for _ in range(self.num_inputs - 1)]
                out = self.model(dummy, training=False)
                
            policy = out[0]
            value = out[1]
            if len(value.shape) == 1 or value.shape[-1] == 1:
                value = tf.reshape(value, [-1, 1])
                value = tf.concat([value, value], axis=-1)
            return policy, value
        self.predict_step = predict_step
        
        # Warmup
        dummy_b = tf.zeros((self.MAX_BATCH_SIZE, 128), dtype=tf.int8)
        dummy_p = tf.ones((self.MAX_BATCH_SIZE,), dtype=tf.int32)
        _, v_out = self.predict_step(dummy_b, dummy_p)
        v_shape = v_out.numpy().shape
        # self.is_two_value = not (len(v_shape) == 1 or v_shape[-1] == 1)
        self.is_two_value = False

        self.worker_thread = threading.Thread(target=self._worker); self.worker_thread.daemon = True; self.worker_thread.start()

    def _worker(self):
        while not self.stop_event.is_set():
            batch = []; refs = []; current_size = 0
            try: 
                req = self.request_queue.get(timeout=0.01)
                batch.append(req[0]); refs.append(req[1])
                current_size += len(req[0][0])
            except queue.Empty: continue
            
            while True:
                try: 
                    if len(self.request_queue.queue) > 0:
                        next_req = self.request_queue.queue[0]
                        if current_size + len(next_req[0][0]) > self.MAX_BATCH_SIZE:
                            break
                        req = self.request_queue.get_nowait()
                        batch.append(req[0]); refs.append(req[1])
                        current_size += len(req[0][0])
                    else:
                        break
                except queue.Empty: break
                
            try:
                all_b = np.concatenate([b for b, p in batch], axis=0)
                all_p = np.concatenate([p for b, p in batch], axis=0)
                actual_size = all_b.shape[0]

                pad_size = self.MAX_BATCH_SIZE - actual_size
                if pad_size > 0:
                    padded_b = np.pad(all_b, ((0, pad_size), (0, 0)), mode='constant')
                    padded_p = np.pad(all_p, ((0, pad_size),), mode='constant')
                else:
                    padded_b = all_b
                    padded_p = all_p

                p_out, v_out = self.predict_step(
                    tf.convert_to_tensor(padded_b, dtype=tf.int8), 
                    tf.convert_to_tensor(padded_p, dtype=tf.int32)
                )
                
                p_np = p_out.numpy()[:actual_size]
                v_np_raw = v_out.numpy()[:actual_size]
                
                if len(v_np_raw.shape) == 1 or v_np_raw.shape[-1] == 1:
                    v_np_raw = np.reshape(v_np_raw, [-1, 1])
                    v_np_raw = np.concatenate([v_np_raw, v_np_raw], axis=-1)
                v_np = v_np_raw.flatten()
                
                curr = 0
                for i, (b, p) in enumerate(batch):
                    size = len(p)
                    refs[i]['p'] = p_np[curr:curr+size]
                    refs[i]['v'] = v_np[curr*2:(curr+size)*2]
                    refs[i]['event'].set()
                    curr += size
            except Exception as e:
                import traceback, sys
                print(f"Exception in GlobalPredictor worker thread: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                for r in refs:
                    r['event'].set()
    def predict(self, boards, players):
        res = {'event': threading.Event(), 'p': None, 'v': None}
        self.request_queue.put(((boards, players), res)); res['event'].wait()
        return res['p'], res['v']

def play_one_game(predictor, game_idx):
    game = ReversiBitboard()
    class Proxy:
        def __init__(self, p): self._predict_internal_cpp = p.predict
    mcts = MCTS(Proxy(predictor), c_puct=C_PUCT, batch_size=args.batch)
    is_ai_black = (game_idx % 2 == 0)
    while not game.is_game_over():
        valid = game.get_legal_moves()
        if not valid: game.apply_move(-1); continue
        cp = game.current_player
        if (cp == 1 and is_ai_black) or (cp == 2 and not is_ai_black):
            root = mcts.search(game, cp, MCTS_SIMS_PER_MOVE, False)
            if not root.children: action = random.choice(valid)
            else:
                action = max(root.children.items(), key=lambda x: x[1].n_visits)[0]
        else: action = random.choice(valid)
        game.apply_move(action)
    
    black_stones = game.count_set_bits(game.black_board)
    white_stones = game.count_set_bits(game.white_board)
    winner = game.get_winner()
    if winner == 1:
        black_stones += 64 - (black_stones + white_stones)
    elif winner == 2:
        white_stones += 64 - (black_stones + white_stones)
        
    ai_stones = black_stones if is_ai_black else white_stones
    bot_stones = white_stones if is_ai_black else black_stones
    return ai_stones, bot_stones

def main():
    print(f"--- Random (Sims={MCTS_SIMS_PER_MOVE}, C_PUCT={C_PUCT}) ---")
    predictor = GlobalPredictor(MODEL_PATH, config)
    start_time = time.time(); results = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(play_one_game, predictor, i) for i in range(args.games)]
        for i, f in enumerate(futures):
            ai_st, bot_st = f.result()
            results.append(ai_st)
            print(f"G{i+1:2}: (AI: {ai_st:2d} vs Bot: {bot_st:2d}) stones. Current AI Avg: {np.mean(results):.2f}")
    print(f"\nAvg Stones: {np.mean(results):.2f} | Time: {time.time()-start_time:.1f}s")

if __name__ == "__main__":
    main()
