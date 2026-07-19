import numpy as np
import random
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from AI.config import Play_Games_Num
from AI.models.model_selector import try_load_model
import math
from AI.cpp.reversi_bitboard_cpp import ReversiBitboard
from AI.cpp.reversi_mcts_cpp import MCTS
from keras import mixed_precision
from AI.config_loader import load_config

config = load_config()
print(f"Loaded config for model: {config['model_name']}")

try:
    mixed_precision.set_global_policy('mixed_float16')
except:
    pass

MCTS_SIMS_PER_MOVE = 400
C_PUCT = 1.41
MCTS_BATCH_SIZE = 50
NUM_GAMES_TO_PLAY = Play_Games_Num
MODEL_PATH = config.get('model_save_path', './models/TF/model.h5')

def play_game(model, mcts_sims, game_idx):
    import AI.cpp.reversi_bitboard_cpp as rb
    game = rb.ReversiBitboard()
    mcts = MCTS(model, c_puct=C_PUCT, batch_size=MCTS_BATCH_SIZE)
    
    is_ai_black = (game_idx % 2 == 0)
    
    while not game.is_game_over():
        valid_moves = game.get_legal_moves()
        cp = game.current_player
        is_ai_turn = (cp == 1 and is_ai_black) or (cp == 2 and not is_ai_black)

        if not valid_moves:
            game.apply_move(-1)
            continue

        if is_ai_turn:
            root = mcts.search(game, game.current_player, mcts_sims, False)
            children = root.children
            if not children:
                action = random.choice(valid_moves)
            else:
                best_move = -1
                max_visits = max(node.n_visits for node in children.values())
                best_q = -float('inf')
                
                for move, node in children.items():
                    if node.n_visits >= max_visits * 0.8:
                        val = -node.q_value 
                        if val > best_q:
                            best_q = val
                            best_move = move
                action = best_move
        else:
            action = random.choice(valid_moves)
        
        game.apply_move(action)

    black_stones = game.count_set_bits(game.black_board)
    white_stones = game.count_set_bits(game.white_board)
    
    winner = game.get_winner()
    if winner == 1:
        black_stones += 64 - (black_stones + white_stones)
    elif winner == 2:
        white_stones += 64 - (black_stones + white_stones)
        
    ai_stones = black_stones if is_ai_black else white_stones
    
    res = "Win " if ai_stones > 32 else ("Draw" if ai_stones == 32 else "Loss")
    return res, ai_stones, is_ai_black

def setup_model_for_cpp(model):
    @tf.function(reduce_retracing=True, jit_compile=False)
    def predict_tf(boards_tensor, players_tensor):
        boards_2d = tf.reshape(boards_tensor, (-1, 8, 8))
        players_val = tf.reshape(tf.cast(players_tensor, tf.int8), (-1, 1, 1))
        
        me_mask = tf.cast(tf.equal(boards_2d, players_val), tf.float32)
        opp_mask = tf.cast(tf.equal(boards_2d, 3 - players_val), tf.float32)
        input_planes = tf.stack([me_mask, opp_mask], axis=-1)
        
        p, v = model(input_planes, training=False)
        return p, v
    
    model.compiled_predict_func = predict_tf

    def _predict_internal_cpp(board_list, player_list):
        boards_tensor = tf.convert_to_tensor(board_list, dtype=tf.int8)
        players_tensor = tf.convert_to_tensor(player_list, dtype=tf.int8)
        p, v = model.compiled_predict_func(boards_tensor, players_tensor)
        return p.numpy(), v.numpy().flatten()

    model._predict_internal_cpp = _predict_internal_cpp

def main():
    print(f"--- Random (Sims={MCTS_SIMS_PER_MOVE}, C_PUCT={C_PUCT}) ---")
    model = try_load_model(MODEL_PATH, config)
    setup_model_for_cpp(model)
    
    total_stones = 0
    games_played = 0
    for i in range(NUM_GAMES_TO_PLAY):
        res, ai_stones, is_black = play_game(model, MCTS_SIMS_PER_MOVE, i)
        total_stones += ai_stones
        games_played += 1
        print(f"G{i+1:2}: {res} (AI:{ai_stones:2} Bot:{64-ai_stones:2}) Avg:{total_stones/games_played:.2f}")

    print(f"\n[FINAL RESULT] AvgStones: {total_stones / NUM_GAMES_TO_PLAY:.2f}")

if __name__ == "__main__":
    main()
