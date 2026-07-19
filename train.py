import os
import shutil
# os.environ['TF_CPP_MIN_LOG_LEVEL']='3'

import numpy as np
import random
import time
import msgpack
import multiprocessing
from multiprocessing import shared_memory
import traceback
from datetime import datetime
from AI.cpp.reversi_bitboard_cpp import ReversiBitboard
from AI.cpp.reversi_mcts_cpp import MCTS as MCTS_CPP
import uuid
from AI.config_loader import load_config
from AI.config import (
    NUM_PARALLEL_GAMES,
    SIMS_N,
    C_PUCT,
    TOTAL_GAMES,
    TRAINING_HOURS,
    TRAINING_DATA_DIR,
    CURRENT_GENERATION_DATA_SUBDIR,
    SAVE_DATA_EVERY_N_GAMES,
    SELF_PLAY_MODEL_PATH,
    MCTS_PREDICT_BATCH_SIZE,
    MODELS_DIR
)

try:
    config = load_config()
    print(f"Using model configuration: {config['model_name']}")
    main_model_path = config.get('model_save_path', SELF_PLAY_MODEL_PATH)
    print(f"Model path: {main_model_path}")
    
    OPPONENT_POOL = [
        {"name": config['model_name'], "path": main_model_path, "prob": 1.0},
        {"name": "Rd", "path": "random", "prob": 0.0},
    ]
    IS_MOE = 'm' in config['model_name'].lower()
    
except Exception as e:
    print(f"Config loading failed: {e}. Falling back to default AI.config settings.")
    IS_MOE = False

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


def prediction_worker(model_pool, shm_names, shapes, stop_event):
    os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
    import tensorflow as tf
    from keras import mixed_precision
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from AI.models.model_selector import try_load_model

    mixed_precision.set_global_policy('mixed_float16')

    def board_to_input_planes_tf(board_1d_batch_tf, current_player_batch_tf, is_3_plane=True):
        batch_size = tf.shape(board_1d_batch_tf)[0]
        player_plane = tf.zeros((batch_size, 8, 8), dtype=tf.float32)
        opponent_plane = tf.zeros((batch_size, 8, 8), dtype=tf.float32)
        
        board_2d_batch_tf = tf.reshape(board_1d_batch_tf[:, :64], (batch_size, 8, 8))
        legal_2d_batch_tf = tf.reshape(board_1d_batch_tf[:, 64:], (batch_size, 8, 8))
        
        current_player_batch_expanded = tf.expand_dims(tf.expand_dims(tf.cast(current_player_batch_tf, tf.int8), -1), -1)
        current_player_mask = tf.cast(tf.equal(board_2d_batch_tf, current_player_batch_expanded), tf.float32)
        opponent_player_mask = tf.cast(tf.equal(board_2d_batch_tf, 3 - current_player_batch_expanded), tf.float32)

        player_plane += current_player_mask
        opponent_plane += opponent_player_mask
        
        if is_3_plane:
            legal_plane = tf.cast(legal_2d_batch_tf, tf.float32)
            return tf.stack([player_plane, opponent_plane, legal_plane], axis=-1)
        else:
            return tf.stack([player_plane, opponent_plane], axis=-1)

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
            print(f"[PredictionWorker] GPU Config Error: {e}")

    MAX_BATCH_SIZE = NUM_PARALLEL_GAMES * MCTS_PREDICT_BATCH_SIZE

    models_dict = {}
    predict_funcs = {}
    from AI.config_loader import load_config

    class DummyArgs:
        def __init__(self, p):
            import os
            basename = os.path.basename(p).lower()
            if "moe-1" in basename or "m1" in basename:
                self.model = "m1"
            elif "m2-1" in basename:
                self.model = "m2_1"
            elif "m2" in basename:
                self.model = "m2"
            elif "nano" in basename:
                self.model = "nano"
            else:
                self.model = "m2"

    for i, m_info in enumerate(model_pool):
        p = m_info["path"]
        if p.lower() == "random" or m_info.get("prob", 1.0) == 0.0:
            continue
        print(f"[PredictionWorker] Loading model {i} from {p}...")
        args = DummyArgs(p)
        config = load_config(args)
        try:
            m_obj = try_load_model(p, None)
            models_dict[i] = m_obj
            num_inputs = len(m_obj.inputs) if hasattr(m_obj, 'inputs') else 1

            def make_predict_step(model_obj, n_inp):
                input_shape = model_obj.inputs[0].shape
                is_3_plane = (input_shape[-1] == 3)
                
                @tf.function(
                    input_signature=[
                        tf.TensorSpec(shape=[None, 128], dtype=tf.int8),
                        tf.TensorSpec(shape=[None], dtype=tf.int32)
                    ],
                    jit_compile=True
                )
                def step(b, p_batch):
                    planes = board_to_input_planes_tf(b, p_batch, is_3_plane)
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
                return step

            predict_funcs[i] = make_predict_step(m_obj, num_inputs)
        except Exception as e:
            print(f"[PredictionWorker] FATAL: Model load error for {p}: {e}")

    print("[PredictionWorker] Ready. Starting shared memory polling loop.")

    last_log_time = time.time()
    batch_utilization_stats = []

    while not stop_event.is_set():
        ready_indices = np.where(np_status == STATUS_REQ_READY)[0]
        num_ready = len(ready_indices)

        if num_ready > 0:
            start_wait = time.time()
            while num_ready < int(NUM_PARALLEL_GAMES * 0.6) and (time.time() - start_wait) < 0.002:
                ready_indices = np.where(np_status == STATUS_REQ_READY)[0]
                num_ready = len(ready_indices)

            np_status[ready_indices] = STATUS_PROCESSING
            
            batch_utilization_stats.append(num_ready)
            if time.time() - last_log_time > 30.0:
                 if batch_utilization_stats:
                    avg_batch = sum(batch_utilization_stats) / len(batch_utilization_stats)
                    print(f"[PredictionWorker] Avg Workers/Batch: {avg_batch:.2f}/{NUM_PARALLEL_GAMES}", flush=True)
                 batch_utilization_stats = []
                 last_log_time = time.time()
            
            model_groups = {}
            for worker_idx in ready_indices:
                m_id = np_input_model_idx[worker_idx]
                count = np_counts[worker_idx]
                if count <= 0 or count > MCTS_PREDICT_BATCH_SIZE:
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
                total_samples = 0
                for w_idx, count in group:
                    b = np_input_board[w_idx, :count, :]
                    p = np_input_player[w_idx, :count]
                    total_boards.append(b)
                    total_players.append(p)
                    worker_map.append((w_idx, current_idx, count))
                    current_idx += count
                    total_samples += count
                    
                combined_boards = np.concatenate(total_boards, axis=0)
                combined_players = np.concatenate(total_players, axis=0)
                actual_batch_size = combined_boards.shape[0]
                
                target_batch_size = 1
                while target_batch_size < actual_batch_size:
                    target_batch_size *= 2
                
                if target_batch_size > MAX_BATCH_SIZE:
                    target_batch_size = MAX_BATCH_SIZE

                if actual_batch_size < target_batch_size:
                    pad_size = target_batch_size - actual_batch_size
                    b_pad = np.zeros((pad_size, 128), dtype=np.int8)
                    p_pad = np.ones((pad_size,), dtype=np.int32)
                    combined_boards = np.concatenate([combined_boards, b_pad], axis=0)
                    combined_players = np.concatenate([combined_players, p_pad], axis=0)
                
                try:
                    policy_batch, value_batch = predict_funcs[m_id](combined_boards, combined_players)
                    policy_np = policy_batch.numpy()[:actual_batch_size]
                    value_np = value_batch.numpy()[:actual_batch_size]
                    
                    for w_idx, start_idx, count in worker_map:
                        np_output_policy[w_idx, :count, :] = policy_np[start_idx:start_idx+count, :]
                        np_output_value[w_idx, :count, :] = value_np[start_idx:start_idx+count, :]
                        np_status[w_idx] = STATUS_RES_READY
                except Exception as e:
                    print(f"Prediction error for model {m_id}: {e}")
                    for w_idx, _, _ in worker_map: np_status[w_idx] = STATUS_ERROR
                
        else:
            time.sleep(0.00005)

    shm_input_board.close()
    shm_input_player.close()
    shm_output_policy.close()
    shm_output_value.close()
    shm_status.close()


class RemoteModelWrapper:
    def __init__(self):
        self.worker_id = global_worker_id
        self.shm_input_board_view = global_shm_input_board
        self.shm_input_player_view = global_shm_input_player
        self.shm_output_policy_view = global_shm_output_policy
        self.shm_output_value_view = global_shm_output_value
        self.shm_status_view = global_shm_status
        self.shm_counts_view = global_shm_counts

        if self.worker_id is None:
            raise RuntimeError("RemoteModelWrapper initialized without worker_id!")
        
        self._predict_internal_cpp = self._predict_internal_cpp_func

    def _predict_internal_cpp_func(self, board_batch, player_batch):
        board_batch_np = np.array(board_batch, dtype=np.int8)
        player_batch_np = np.array(player_batch, dtype=np.int32)

        batch_len = len(board_batch_np)
        if batch_len > MCTS_PREDICT_BATCH_SIZE:
             # print(f"WARN: Worker {self.worker_id}: Batch size {batch_len} exceeds limit {MCTS_PREDICT_BATCH_SIZE}. Truncating.")
             batch_len = MCTS_PREDICT_BATCH_SIZE
             board_batch_np = board_batch_np[:batch_len]
             player_batch_np = player_batch_np[:batch_len]

        self.shm_input_board_view[self.worker_id, :batch_len, :] = board_batch_np
        self.shm_input_player_view[self.worker_id, :batch_len] = player_batch_np
        self.shm_counts_view[self.worker_id] = batch_len
        self.shm_status_view[self.worker_id] = STATUS_REQ_READY
        start_wait = time.time()
        while True:
            status = self.shm_status_view[self.worker_id]
            
            if status == STATUS_RES_READY:
                break
            if status == STATUS_ERROR:
                self.shm_status_view[self.worker_id] = STATUS_IDLE
                raise RuntimeError(f"Worker {self.worker_id}: Prediction server reported an error.")
            
            if (time.time() - start_wait) > 60.0:
                self.shm_status_view[self.worker_id] = STATUS_IDLE
                raise RuntimeError(f"Worker {self.worker_id}: Timed out waiting for prediction server (60s).")
            
            time.sleep(0.00005)

        policy = self.shm_output_policy_view[self.worker_id, :batch_len, :].copy()
        value = self.shm_output_value_view[self.worker_id, :batch_len, 0].copy() # Return 1D array
        
        self.shm_status_view[self.worker_id] = STATUS_IDLE
        
        return policy, value

global_shm_objects = []

def worker_init(id_q, shm_names, shapes):
    global global_worker_id
    global global_shm_input_board
    global global_shm_input_player
    global global_shm_output_policy
    global global_shm_output_value
    global global_shm_status
    global global_shm_counts
    global global_shm_input_model_idx

    global_worker_id = id_q.get()

    shm_input_board = shared_memory.SharedMemory(name=shm_names['input_board'])
    shm_input_player = shared_memory.SharedMemory(name=shm_names['input_player'])
    shm_output_policy = shared_memory.SharedMemory(name=shm_names['output_policy'])
    shm_output_value = shared_memory.SharedMemory(name=shm_names['output_value'])
    shm_status = shared_memory.SharedMemory(name=shm_names['status'])
    shm_counts = shared_memory.SharedMemory(name=shm_names['counts'])
    shm_input_model_idx = shared_memory.SharedMemory(name=shm_names['input_model_idx'])

    global_shm_objects.extend([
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


def run_self_play_game_worker(game_id, sims_n, c_puct):
    seed_int = int(uuid.uuid4().int & (2**32 - 1))
    seed = seed_int
    random.seed(seed)
    np.random.seed(seed)

    seed_lock_dir = "./tmp/seeds"
    os.makedirs(seed_lock_dir, exist_ok=True)
    seed_lock_file = os.path.join(seed_lock_dir, str(seed))
    
    if os.path.exists(seed_lock_file):
        return run_self_play_game_worker(game_id, sims_n, c_puct)
    
    try:
        with open(seed_lock_file, 'w') as f:
            f.write(str(os.getpid()))
    except OSError:
        pass
    
    if game_id <= NUM_PARALLEL_GAMES:
        print(f"G{game_id}: Game start", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    
    try:
        model_wrapper = RemoteModelWrapper()
    except Exception as e:
        print(f"G{game_id}: Remote Model init error: {e}")
        return None

    worker_id = global_worker_id
    game_board = ReversiBitboard()
    game_board.history = []
    current_player = 1
    game_board.current_player = current_player

    probs = [info['prob'] for info in OPPONENT_POOL]
    chosen_idx = np.random.choice(len(OPPONENT_POOL), p=probs)
    
    if random.choice([True, False]):
        model_black_idx = 0
        model_white_idx = chosen_idx
    else:
        model_black_idx = chosen_idx
        model_white_idx = 0
        
    is_black_random = (OPPONENT_POOL[model_black_idx]['path'] == 'random')
    is_white_random = (OPPONENT_POOL[model_white_idx]['path'] == 'random')
    
    opponent_name = OPPONENT_POOL[chosen_idx]['name']

    try:
        mcts_ai = MCTS_CPP(model_wrapper, c_puct=c_puct, batch_size=MCTS_PREDICT_BATCH_SIZE)
    except Exception as e:
        print(f"FATAL: MCTS_CPP init failed: {e}")
        return None

    game_history = []
    start_time = time.time()

    while not game_board.is_game_over():
        legal_moves = game_board.get_legal_moves()
        if not legal_moves:
            game_board.apply_move(-1)
            current_player = game_board.current_player
            continue

        policy_target = np.zeros(64, dtype=np.float32)
        
        current_m_idx = model_black_idx if current_player == 1 else model_white_idx
        is_random = is_black_random if current_player == 1 else is_white_random
        
        if is_random:
            best_move = random.choice(legal_moves)
            policy = [0.0]*64
            policy[best_move] = 1.0
        else:
            global_shm_input_model_idx[worker_id] = current_m_idx
            add_noise = len(game_board.history) < 12
            root_node = mcts_ai.search(game_board, current_player, sims_n, add_noise)
            if root_node.children:
                total_visits = sum(child.n_visits for child in root_node.children.values())
                if total_visits > 0:
                    for move, child in root_node.children.items():
                        policy_target[move] = child.n_visits / total_visits

                if game_id == 1 and len(game_board.history) in [10, 20, 30, 40, 50]:
                    print(f"\n--- Game 1, Turn {len(game_board.history)} ---", flush=True)
                    sorted_visits = sorted([c.n_visits for c in root_node.children.values()], reverse=True)
                    for v in sorted_visits:
                        print(v, flush=True)

            if len(game_board.history) < 12:
                moves = list(root_node.children.keys())
                visits = [child.n_visits for child in root_node.children.values()]
                if sum(visits) == 0:
                    best_move = random.choice(legal_moves)
                else:
                    probabilities = np.array(visits, dtype=np.float32) / sum(visits)
                    best_move = np.random.choice(moves, p=probabilities)
            else:
                best_move = max(root_node.children.items(), key=lambda item: item[1].n_visits)[0]

        if not is_random:
            game_history.append({
                'board': game_board.board_to_numpy().tolist(),
                'player': current_player,
                'legal_moves': legal_moves,
                'policy': policy_target.tolist()
            })

        game_board.apply_move(best_move)
        current_player = game_board.current_player

    final_board_np = game_board.board_to_numpy()
    black_count = np.sum(final_board_np == 1)
    white_count = np.sum(final_board_np == 2)
    
    if black_count > white_count:
        winner = 1
    elif white_count > black_count:
        winner = 2
    else:
        winner = 0
        
    if winner == 1:
        black_count += 64 - (black_count + white_count)
    elif winner == 2:
        white_count += 64 - (black_count + white_count)
    
    end_time = time.time()
    duration = end_time - start_time
    end_time_str = datetime.fromtimestamp(end_time).strftime('%Y-%m-%d %H:%M:%S')

    print(f"G{game_id} [vs {opponent_name}]: Finish, B:{black_count} W:{white_count} (Winner:{winner}). Time: {duration:.2f}s", flush=True)
    
    num_turns = len(game_history)
    final_board_list = final_board_np.tolist()

    stone_diff_ratio = abs(black_count - white_count) / 64.0

    for t in range(num_turns):
        record = game_history[t]
        p_color = record['player']
        
        if winner == 0:
            record['value'] = [0.0, 0.0]
        elif p_color == winner:
            record['value'] = [1.0, stone_diff_ratio]
        else:
            record['value'] = [-1.0, -stone_diff_ratio]
            
    return game_history

def _worker_wrapper(args):
    try:
        return run_self_play_game_worker(*args)
    except Exception as e:
        print(f"Error in game worker {args[0] if args else ''}: {e}")
        traceback.print_exc()
        return None

def run_self_play():
    shutil.rmtree(".gemini/tmp/seeds", ignore_errors=True)

    game_results_buffer = []
    training_start_time = time.time()
    games_played = 0

    generation_data_path = os.path.join(TRAINING_DATA_DIR, CURRENT_GENERATION_DATA_SUBDIR)
    os.makedirs(generation_data_path, exist_ok=True)

    shapes = {
        'input_board': (NUM_PARALLEL_GAMES, MCTS_PREDICT_BATCH_SIZE, 128),
        'input_player': (NUM_PARALLEL_GAMES, MCTS_PREDICT_BATCH_SIZE),
        'output_policy': (NUM_PARALLEL_GAMES, MCTS_PREDICT_BATCH_SIZE, 64),
        'output_value': (NUM_PARALLEL_GAMES, MCTS_PREDICT_BATCH_SIZE, 2),
        'status': (NUM_PARALLEL_GAMES,),
        'counts': (NUM_PARALLEL_GAMES,),
        'input_model_idx': (NUM_PARALLEL_GAMES,)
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

    shm_objects = {}
    shm_names = {}

    try:
        for key, shape in shapes.items():
            dtype = dtypes[key]
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            shm = shared_memory.SharedMemory(create=True, size=size)
            shm_objects[key] = shm
            shm_names[key] = shm.name

        ctx = multiprocessing.get_context("spawn")
        id_queue = ctx.Queue() 
        for i in range(NUM_PARALLEL_GAMES):
            id_queue.put(i)

        print("Starting Prediction Server (Shared Memory Mode)...")
        stop_event = ctx.Event()
        pred_process = ctx.Process(
            target=prediction_worker, 
            args=(OPPONENT_POOL, shm_names, shapes, stop_event)
        )
        pred_process.start()
        
        print("Waiting for Prediction Server to initialize...")
        _wait_start = time.time()
        while (time.time() - _wait_start) < 30:
            if np.any(np_status_check := np.frombuffer(
                    shm_objects['status'].buf, dtype=np.int8)) is not None:
                break
            time.sleep(0.1)
        time.sleep(3)

        with ctx.Pool(NUM_PARALLEL_GAMES, initializer=worker_init, initargs=(id_queue, shm_names, shapes)) as pool:
            game_args = [(i + 1, SIMS_N, C_PUCT) for i in range(TOTAL_GAMES)]

            for game_history_result in pool.imap_unordered(_worker_wrapper, game_args):
                if game_history_result is None:
                    print(f"Main process: Skipped game due to worker error.")
                    continue

                game_results_buffer.append(game_history_result)
                games_played += 1

                if games_played > 0 and games_played % SAVE_DATA_EVERY_N_GAMES == 0:
                    data_time = int(time.time())
                    data_filename = f"{data_time}.msgpack"
                    data_filepath = os.path.join(generation_data_path, data_filename)
                    os.makedirs(generation_data_path, exist_ok=True)
                    with open(data_filepath, "wb") as f:
                        msgpack.pack(game_results_buffer, f)
                    print(f"{len(game_results_buffer)} states from {games_played} games saved -> {data_filepath}")
                    game_results_buffer.clear()

                if TRAINING_HOURS > 0 and (time.time() - training_start_time) / 3600 >= TRAINING_HOURS:
                    print("Reaching finish time")
                    break
                if TOTAL_GAMES > 0 and games_played >= TOTAL_GAMES:
                    print("Reaching finish games")
                    break

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc()
    finally:
        print("Shutting down...")
        if 'stop_event' in locals():
            stop_event.set()
        if 'pred_process' in locals():
            pred_process.join()
        
        for shm in shm_objects.values():
            try:
                shm.close()
                shm.unlink()
            except:
                pass

    print(f"Train finish, Games: {games_played}")

    if game_results_buffer:
        final_timestamp = int(time.time())
        final_data_filename = f"{final_timestamp}.msgpack"
        final_data_filepath = os.path.join(generation_data_path, final_data_filename)
        os.makedirs(generation_data_path, exist_ok=True)
        with open(final_data_filepath, "wb") as f:
            msgpack.pack(game_results_buffer, f)
        print(f"Final save: {len(game_results_buffer)} states saved -> {final_data_filepath}")

if __name__ == "__main__":
    run_self_play()
