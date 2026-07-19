import os
import sys
import shutil
import numpy as np
import random
import time
import multiprocessing
from multiprocessing import shared_memory
import traceback

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from AI.cpp.reversi_bitboard_cpp import ReversiBitboard
from AI.cpp.reversi_mcts_cpp import MCTS as MCTS_CPP
from AI.config_loader import load_config

STATUS_IDLE = 0
STATUS_REQ_READY = 1
STATUS_PROCESSING = 2
STATUS_RES_READY = 3
STATUS_ERROR = -1

global_worker_id = None
global_shm_input_board = None
global_shm_input_player = None
global_shm_output_policy = None
global_shm_output_value = None
global_shm_status = None
global_shm_counts = None
global_shm_input_model_idx = None

def create_shm_array(shm, shape, dtype):
    return np.ndarray(shape, dtype=dtype, buffer=shm.buf)

class DummyArgs:
    def __init__(self, p):
        p_lower = p.lower()
        if "m2" in p_lower or "moe-2" in p_lower:
            self.model = "m2"
        elif "m1-2" in p_lower or "moe-1-2" in p_lower:
            self.model = "m1_2"
        elif "m1" in p_lower or "moe-1" in p_lower:
            self.model = "m1"
        elif "heavy" in p_lower or "tf3" in p_lower or "3g" in p_lower or "4g" in p_lower:
            self.model = "heavy"
        else:
            self.model = "m2"

def prediction_worker(m1_path, m2_path, shm_names, shapes, stop_event, batch_size_limit):
    os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
    import tensorflow as tf
    from keras import mixed_precision
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from AI.models.model_selector import try_load_model

    mixed_precision.set_global_policy('mixed_float16')

    shm_input_board = shared_memory.SharedMemory(name=shm_names['input_board'])
    shm_input_player = shared_memory.SharedMemory(name=shm_names['input_player'])
    shm_output_policy = shared_memory.SharedMemory(name=shm_names['output_policy'])
    shm_output_value = shared_memory.SharedMemory(name=shm_names['output_value'])
    shm_status = shared_memory.SharedMemory(name=shm_names['status'])
    shm_counts = shared_memory.SharedMemory(name=shm_names['counts'])
    shm_input_model_idx = shared_memory.SharedMemory(name=shm_names['input_model_idx'])

    np_input_board = create_shm_array(shm_input_board, shapes['input_board'], np.int8)
    np_input_player = create_shm_array(shm_input_player, shapes['input_player'], np.int32)
    np_output_policy = create_shm_array(shm_output_policy, shapes['output_policy'], np.float32)
    np_output_value = create_shm_array(shm_output_value, shapes['output_value'], np.float32)
    np_status = create_shm_array(shm_status, shapes['status'], np.int8)
    np_counts = create_shm_array(shm_counts, shapes['counts'], np.int32)
    np_input_model_idx = create_shm_array(shm_input_model_idx, shapes['input_model_idx'], np.int32)

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            pass

    models_dict = {}
    predict_funcs = {}

    for i, p in enumerate([m1_path, m2_path]):
        if p.lower() == "random":
            continue
        try:
            args = DummyArgs(p)
            config = load_config(args)
            m_obj = try_load_model(p, config)
            models_dict[i] = m_obj
            num_inputs = len(m_obj.inputs) if hasattr(m_obj, 'inputs') else 1

            def make_predict_step(model_obj, n_inp):
                input_shape = model_obj.inputs[0].shape
                is_3_plane = (input_shape[-1] == 3)
                
                @tf.function(
                    input_signature=[
                        tf.TensorSpec(shape=[256, 128], dtype=tf.int8),
                        tf.TensorSpec(shape=[256], dtype=tf.int32)
                    ],
                    jit_compile=True
                )
                def step(b, p_batch):
                    bs = tf.shape(b)[0]
                    b2d = tf.reshape(b[:, :64], (bs, 8, 8))
                    legal2d = tf.reshape(b[:, 64:], (bs, 8, 8))
                    pval = tf.reshape(tf.cast(p_batch, tf.int8), (bs, 1, 1))
                    me = tf.cast(tf.equal(b2d, pval), tf.float32)
                    opp = tf.cast(tf.equal(b2d, 3 - pval), tf.float32)
                    
                    if is_3_plane:
                        legal = tf.cast(legal2d, tf.float32)
                        planes = tf.stack([me, opp, legal], axis=-1)
                    else:
                        planes = tf.stack([me, opp], axis=-1)
                        
                    if n_inp == 1: out = model_obj(planes, training=False)
                    else:
                        dummy = [planes] + [tf.zeros_like(planes) for _ in range(n_inp - 1)]
                        out = model_obj(dummy, training=False)
                    
                    policy = out[0]
                    value = out[1]
                    if len(value.shape) == 1 or value.shape[-1] == 1:
                        value = tf.reshape(value, [-1, 1])
                        value = tf.concat([value, value], axis=-1)
                    return policy, value
                
                # Warmup
                dummy_b = tf.zeros((256, 128), dtype=tf.int8)
                dummy_p = tf.ones((256,), dtype=tf.int32)
                step(dummy_b, dummy_p)
                return step

            predict_funcs[i] = make_predict_step(m_obj, num_inputs)
        except Exception as e:
            print(f"FATAL: Model load error for {p}: {e}")
            return

    num_parallel = shapes['status'][0]

    print("[PredictionWorker] All models loaded.", flush=True)

    while not stop_event.is_set():
        ready_indices = np.where(np_status == STATUS_REQ_READY)[0]
        num_ready = len(ready_indices)

        if num_ready > 0:
            start_wait = time.time()
            while num_ready < num_parallel and (time.time() - start_wait) < 0.002:
                time.sleep(0.0005)
                ready_indices = np.where(np_status == STATUS_REQ_READY)[0]
                num_ready = len(ready_indices)

            np_status[ready_indices] = STATUS_PROCESSING
            
            model_groups = {}
            for worker_idx in ready_indices:
                m_id = np_input_model_idx[worker_idx]
                count = np_counts[worker_idx]
                if count <= 0 or count > batch_size_limit:
                    np_status[worker_idx] = STATUS_ERROR
                    continue
                if m_id not in model_groups: model_groups[m_id] = []
                model_groups[m_id].append((worker_idx, count))
                
            for m_id, group in model_groups.items():
                if m_id not in predict_funcs:
                    for w_idx, _ in group: np_status[w_idx] = STATUS_ERROR
                    continue
                    
                total_boards = []
                total_players = []
                worker_map = []
                current_idx = 0
                for w_idx, count in group:
                    b = np_input_board[w_idx, :count, :]
                    p = np_input_player[w_idx, :count]
                    total_boards.append(b)
                    total_players.append(p)
                    worker_map.append((w_idx, current_idx, count))
                    current_idx += count
                    
                combined_boards = np.concatenate(total_boards, axis=0)
                combined_players = np.concatenate(total_players, axis=0)
                
                try:
                    actual_size = combined_boards.shape[0]
                    pad_size = 256 - actual_size
                    if pad_size > 0:
                        padded_b = np.pad(combined_boards, ((0, pad_size), (0, 0)), mode='constant')
                        padded_p = np.pad(combined_players, ((0, pad_size),), mode='constant')
                    else:
                        padded_b = combined_boards
                        padded_p = combined_players

                    policy_batch, value_batch = predict_funcs[m_id](
                        tf.convert_to_tensor(padded_b, dtype=tf.int8), 
                        tf.convert_to_tensor(padded_p, dtype=tf.int32)
                    )
                    policy_np = policy_batch.numpy()[:actual_size]
                    value_np = value_batch.numpy()[:actual_size]
                    
                    for w_idx, start_idx, count in worker_map:
                        np_output_policy[w_idx, :count, :] = policy_np[start_idx:start_idx+count, :]
                        np_output_value[w_idx, :count, :] = value_np[start_idx:start_idx+count, :]
                        np_status[w_idx] = STATUS_RES_READY
                except Exception as e:
                    for w_idx, _, _ in worker_map: np_status[w_idx] = STATUS_ERROR

global_shm_objects_list = []

def worker_init(id_q, shm_names, shapes):
    global global_worker_id
    global global_shm_input_board
    global global_shm_input_player
    global global_shm_output_policy
    global global_shm_output_value
    global global_shm_status
    global global_shm_counts
    global global_shm_input_model_idx
    global global_shm_objects_list

    global_worker_id = id_q.get()

    shm_input_board = shared_memory.SharedMemory(name=shm_names['input_board'])
    shm_input_player = shared_memory.SharedMemory(name=shm_names['input_player'])
    shm_output_policy = shared_memory.SharedMemory(name=shm_names['output_policy'])
    shm_output_value = shared_memory.SharedMemory(name=shm_names['output_value'])
    shm_status = shared_memory.SharedMemory(name=shm_names['status'])
    shm_counts = shared_memory.SharedMemory(name=shm_names['counts'])
    shm_input_model_idx = shared_memory.SharedMemory(name=shm_names['input_model_idx'])

    global_shm_objects_list.extend([
        shm_input_board, shm_input_player, shm_output_policy,
        shm_output_value, shm_status, shm_counts, shm_input_model_idx
    ])

    global_shm_input_board = create_shm_array(shm_input_board, shapes['input_board'], np.int8)
    global_shm_input_player = create_shm_array(shm_input_player, shapes['input_player'], np.int32)
    global_shm_output_policy = create_shm_array(shm_output_policy, shapes['output_policy'], np.float32)
    global_shm_output_value = create_shm_array(shm_output_value, shapes['output_value'], np.float32)
    global_shm_status = create_shm_array(shm_status, shapes['status'], np.int8)
    global_shm_counts = create_shm_array(shm_counts, shapes['counts'], np.int32)
    global_shm_input_model_idx = create_shm_array(shm_input_model_idx, shapes['input_model_idx'], np.int32)

def c_predict_callback(board_batch, player_batch):
    try:
        worker_id = global_worker_id
        batch_size = len(board_batch)
        
        board_batch_np = np.array(board_batch, dtype=np.int8)
        player_batch_np = np.array(player_batch, dtype=np.int32)
        
        global_shm_input_board[worker_id, :batch_size, :] = board_batch_np
        global_shm_input_player[worker_id, :batch_size] = player_batch_np
        global_shm_counts[worker_id] = batch_size
        global_shm_status[worker_id] = STATUS_REQ_READY

        while global_shm_status[worker_id] == STATUS_REQ_READY or global_shm_status[worker_id] == STATUS_PROCESSING:
            time.sleep(0.0001)

        if global_shm_status[worker_id] == STATUS_ERROR:
            return np.zeros((batch_size, 64), dtype=np.float32), np.zeros((batch_size,), dtype=np.float32)

        policy = global_shm_output_policy[worker_id, :batch_size, :].copy()
        value = global_shm_output_value[worker_id, :batch_size, 0].copy() # Return 1D array
        global_shm_status[worker_id] = STATUS_IDLE
        
        return policy, value
    except Exception as e:
        print(f"[c_predict_callback] FATAL ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise e

class CppProxy:
    def _predict_internal_cpp(self, b, p):
        return c_predict_callback(b, p)

def game_worker(game_id, m1_is_random, m2_is_random, sims_n_1, sims_n_2, puct_1, puct_2):
    seed = game_id * 1000 + os.getpid() % 1000
    np.random.seed(seed)
    random.seed(seed)

    worker_id = global_worker_id
    game = ReversiBitboard()
    
    mcts_1 = MCTS_CPP(CppProxy(), c_puct=puct_1, batch_size=8)
    mcts_2 = MCTS_CPP(CppProxy(), c_puct=puct_2, batch_size=8)
    
    m1_is_black = (game_id % 2 == 1)
    model_black_idx = 0 if m1_is_black else 1
    model_white_idx = 1 if m1_is_black else 0
    is_black_random = m1_is_random if m1_is_black else m2_is_random
    is_white_random = m2_is_random if m1_is_black else m1_is_random
    
    q_vals_1, q_vals_2 = [], []

    while not game.is_game_over():
        valid = game.get_legal_moves()
        if not valid:
            game.apply_move(-1)
            continue

        cp = game.current_player
        current_m_idx = model_black_idx if cp == 1 else model_white_idx
        is_random = is_black_random if cp == 1 else is_white_random
        is_m1_turn = (cp == 1 and m1_is_black) or (cp == 2 and not m1_is_black)

        if is_random:
            action = random.choice(valid)
        else:
            global_shm_input_model_idx[worker_id] = current_m_idx
            current_sims = sims_n_1 if is_m1_turn else sims_n_2
            current_mcts = mcts_1 if is_m1_turn else mcts_2
            
            root = current_mcts.search(game, cp, current_sims, True)
            if not root.children:
                action = random.choice(valid)
            else:
                num_turns = len(game.history)
                temp = 1.0 if num_turns < 8 else 0.0
                moves = list(root.children.keys())
                visits = np.array([root.children[m].n_visits for m in moves], dtype=np.float64)

                if temp == 0:
                    noise = np.random.dirichlet([0.03] * len(moves))
                    visits_noisy = visits + noise * 0.05 * np.max(visits)
                    action = moves[np.argmax(visits_noisy)]
                else:
                    noise = np.random.dirichlet([0.3] * len(moves))
                    visits = 0.75 * visits + 0.25 * noise * np.sum(visits)
                    scaled = visits ** (1.0 / max(temp, 1e-3))
                    if np.sum(scaled) == 0:
                        probs = np.ones_like(scaled) / len(scaled)
                    else:
                        probs = scaled / np.sum(scaled)
                    action = np.random.choice(moves, p=probs)
                    
                q = -root.children[action].q_value
                if is_m1_turn: q_vals_1.append(q)
                else: q_vals_2.append(q)

        game.apply_move(action)

    black_stones = game.count_set_bits(game.black_board)
    white_stones = game.count_set_bits(game.white_board)
    winner = game.get_winner()
    if winner == 1: black_stones += 64 - (black_stones + white_stones)
    elif winner == 2: white_stones += 64 - (black_stones + white_stones)
    
    m1_stones = black_stones if m1_is_black else white_stones
    m2_stones = white_stones if m1_is_black else black_stones
    
    res_winner = 0
    if m1_stones > m2_stones: res_winner = 1
    elif m2_stones > m1_stones: res_winner = 2

    return res_winner, m1_stones, m2_stones, np.mean(q_vals_1) if q_vals_1 else 0.0, np.mean(q_vals_2) if q_vals_2 else 0.0

def _worker_wrapper(args):
    try: return game_worker(*args)
    except Exception as e:
        print(f"Error in game {args[0]}: {e}")
        return None

def run_comparison_fast(m1_path, m1_name, m2_path, m2_name, num_games, sims_1, sims_2, workers=20, puct_1=0.75, puct_2=0.75):
    start_time = time.time()
    shapes = {
        'input_board': (workers, 8, 128),
        'input_player': (workers, 8),
        'output_policy': (workers, 8, 64),
        'output_value': (workers, 8, 2),
        'status': (workers,),
        'counts': (workers,),
        'input_model_idx': (workers,)
    }
    dtypes = {
        'input_board': np.int8,
        'input_player': np.int32,
        'output_policy': np.float32,
        'output_value': np.float32,
        'status': np.int8,
        'counts': np.int32,
        'input_model_idx': np.int32
    }
    
    shm_objects, shm_names = {}, {}
    try:
        for key, shape in shapes.items():
            shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(dtypes[key]).itemsize)
            shm_objects[key] = shm; shm_names[key] = shm.name

        ctx = multiprocessing.get_context("spawn")
        id_queue = ctx.Queue()
        for i in range(workers): id_queue.put(i)

        stop_event = ctx.Event()
        pred_process = ctx.Process(target=prediction_worker, args=(m1_path, m2_path, shm_names, shapes, stop_event, 8))
        pred_process.start()
        
        print("Waiting for GPU prediction server to initialize (10s)...", flush=True)
        time.sleep(10)

        m1_is_random = (m1_path.lower() == 'random')
        m2_is_random = (m2_path.lower() == 'random')

        stats = {m1_name: {'wins': 0, 'stones': []}, m2_name: {'wins': 0, 'stones': []}, 'draws': 0}
        q1_all, q2_all = [], []

        print(f"--- Fast Match: {m1_name}(Sims:{sims_1}, PUCT:{puct_1}) vs {m2_name}(Sims:{sims_2}, PUCT:{puct_2}) ({num_games} games) ---")
        with ctx.Pool(workers, initializer=worker_init, initargs=(id_queue, shm_names, shapes)) as pool:
            args = [(i + 1, m1_is_random, m2_is_random, sims_1, sims_2, puct_1, puct_2) for i in range(num_games)]
            for i, result in enumerate(pool.imap_unordered(_worker_wrapper, args)):
                if not result: continue
                res_winner, m1_stones, m2_stones, q1, q2 = result
                stats[m1_name]['stones'].append(m1_stones)
                stats[m2_name]['stones'].append(m2_stones)
                q1_all.append(q1); q2_all.append(q2)
                
                if res_winner == 1: stats[m1_name]['wins'] += 1
                elif res_winner == 2: stats[m2_name]['wins'] += 1
                else: stats['draws'] += 1
                
                w_str = m1_name if res_winner == 1 else (m2_name if res_winner == 2 else "Draw")
                print(f"[{i+1}/{num_games}] {m1_name}:{m1_stones} vs {m2_name}:{m2_stones} | Winner: {w_str}")
                
        stop_event.set()
        pred_process.join()

        m1_avg_stones = np.mean(stats[m1_name]['stones'])
        m2_avg_stones = np.mean(stats[m2_name]['stones'])
        stats[m1_name]['stones'] = float(m1_avg_stones)
        stats[m2_name]['stones'] = float(m2_avg_stones)

        print(f"\n--- Results ---")
        print(f"Total Time : {time.time() - start_time:.2f} sec")
        print(f"{m1_name} wins : {stats[m1_name]['wins']}")
        print(f"{m2_name} wins : {stats[m2_name]['wins']}")
        print(f"Draws      : {stats['draws']}")
        print(f"-----------------")
        print(f"{m1_name} avg stones : {m1_avg_stones:.1f}")
        print(f"{m2_name} avg stones : {m2_avg_stones:.1f}")
        print(f"{m1_name} avg Q val  : {np.mean(q1_all):.4f}")
        print(f"{m2_name} avg Q val  : {np.mean(q2_all):.4f}")
        print(f"-----------------")
        return stats
    finally:
        for shm in shm_objects.values():
            shm.close()
            shm.unlink()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--m1', type=str, default='./models/TF/M6-1.keras')
    parser.add_argument('--m1_name', type=str, default='M6.1')
    parser.add_argument('--m2', type=str, default='./models/TF/M6-2.keras')
    parser.add_argument('--m2_name', type=str, default='M6.2')
    parser.add_argument('--sims1', type=int, default=1000)
    parser.add_argument('--sims2', type=int, default=100)
    parser.add_argument('--games', type=int, default=20)
    parser.add_argument('--puct1', type=float, default=1.0)
    parser.add_argument('--puct2', type=float, default=1.0)
    args = parser.parse_args()

    stats = run_comparison_fast(args.m1, args.m1_name, args.m2, args.m2_name, args.games, args.sims1, args.sims2, workers=20, puct_1=args.puct1, puct_2=args.puct2)
    print(f"\nFinal Stats: {stats}")
