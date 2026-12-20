import os
import sys
import glob
import random
import numpy as np
import msgpack
import tensorflow as tf
import multiprocessing
from tqdm import tqdm
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from AI.cpp.reversi_bitboard_cpp import ReversiBitboard
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
tf.config.set_visible_devices([], 'GPU')
from config import TRAINING_DATA_DIR, CURRENT_GENERATION_DATA_SUBDIR, NUM_PARALLEL_GAMES

def serialize_sample(input_planes, policy, value):
    feature = {
        'input_planes': tf.train.Feature(bytes_list=tf.train.BytesList(value=[tf.io.serialize_tensor(input_planes).numpy()])),
        'policy': tf.train.Feature(bytes_list=tf.train.BytesList(value=[tf.io.serialize_tensor(policy).numpy()])),
        'value': tf.train.Feature(float_list=tf.train.FloatList(value=[float(v) for v in value] if isinstance(value, list) else [float(value)]))
    }
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

def board_to_input_planes_tf(board_1d_tf, current_player_tf):
    board_2d_tf = tf.reshape(board_1d_tf, (8, 8))
    p_mask = tf.cast(tf.equal(board_2d_tf, tf.cast(current_player_tf, tf.int8)), tf.float32)
    o_mask = tf.cast(tf.equal(board_2d_tf, 3 - tf.cast(current_player_tf, tf.int8)), tf.float32)
    return tf.stack([p_mask, o_mask], axis=-1)

def process_and_write_file(args):
    msgpack_path, train_dir, val_dir = args
    sample_count = 0
    
    base_name = os.path.basename(msgpack_path).replace('.msgpack', '')
    train_writer_path = os.path.join(train_dir, f"{base_name}.tfrecord")
    val_writer_path = os.path.join(val_dir, f"{base_name}.tfrecord")

    try:
        with tf.io.TFRecordWriter(train_writer_path) as train_writer, \
             tf.io.TFRecordWriter(val_writer_path) as val_writer:
            
            with open(msgpack_path, 'rb') as f:
                unpacker = msgpack.Unpacker(f, raw=False, use_list=True)
                for unpacked_item in unpacker:
                    games = unpacked_item if (isinstance(unpacked_item, list) and len(unpacked_item) > 0 and isinstance(unpacked_item[0], list)) else [unpacked_item]

                    for game_history in games:
                        if not game_history: continue
                        
                        is_val = random.random() < 0.1
                        writer = val_writer if is_val else train_writer
                        
                        for record in game_history:
                            try:
                                board_np = np.array(record['board'], dtype=np.int8)
                                player = record['player']
                                policy_np = np.array(record['policy'], dtype=np.float32)
                                
                                legal_moves = record.get('legal_moves', [])
                                if not legal_moves:
                                    board_obj = ReversiBitboard()
                                    bb, wb = 0, 0
                                    for i in range(64):
                                        if board_np[i] == 1: bb |= (1 << i)
                                        elif board_np[i] == 2: wb |= (1 << i)
                                    board_obj.black_board = bb
                                    board_obj.white_board = wb
                                    board_obj.current_player = player
                                    legal_moves = board_obj.get_legal_moves()
                                
                                value_raw = record.get('value', 0.0)
                                if isinstance(value_raw, list):
                                    val_list = [float(v) for v in value_raw]
                                else:
                                    val_list = [float(value_raw)]
                                
                                # Construct (8, 8, 3) plane
                                input_planes = np.zeros((8, 8, 3), dtype=np.float32)
                                for i in range(64):
                                    r, c = divmod(i, 8)
                                    val = board_np[i]
                                    if val == player:
                                        input_planes[r, c, 0] = 1.0
                                    elif val == (3 - player):
                                        input_planes[r, c, 1] = 1.0
                                    if i in legal_moves:
                                        input_planes[r, c, 2] = 1.0
                                        
                                input_planes_tf = tf.convert_to_tensor(input_planes, dtype=tf.float32)
                                policy_tf = tf.convert_to_tensor(policy_np, dtype=tf.float32)
                                
                                feature = {
                                    'input_planes': tf.train.Feature(bytes_list=tf.train.BytesList(value=[tf.io.serialize_tensor(input_planes_tf).numpy()])),
                                    'policy': tf.train.Feature(bytes_list=tf.train.BytesList(value=[tf.io.serialize_tensor(policy_tf).numpy()])),
                                    'value': tf.train.Feature(float_list=tf.train.FloatList(value=val_list))
                                }
                                example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
                                writer.write(example_proto.SerializeToString())
                                sample_count += 1
                            except Exception as e: 
                                continue
    except Exception as e:
        print(f"Error processing {msgpack_path}: {e}")
        return 0
    return sample_count

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    print(f"--- TFRecord Converter (Greedy Value Mode) ---")
    
    source_dir = os.path.join(TRAINING_DATA_DIR, CURRENT_GENERATION_DATA_SUBDIR)
    output_dir = os.path.join(source_dir, 'tfrecords')
    train_dir = os.path.join(output_dir, 'train')
    val_dir = os.path.join(output_dir, 'val')
    os.makedirs(train_dir, exist_ok=True); os.makedirs(val_dir, exist_ok=True)

    msgpack_files = glob.glob(os.path.join(source_dir, '*.msgpack'))
    if not msgpack_files: 
        print(f"No msgpack files found in {source_dir}")
        exit()
    
    print(f"Converting {len(msgpack_files)} files...")
    num_workers = min(NUM_PARALLEL_GAMES, len(msgpack_files)) if len(msgpack_files) > 0 else 1
    
    with multiprocessing.Pool(num_workers) as pool:
        tasks = [(fp, train_dir, val_dir) for fp in msgpack_files]
        for _ in tqdm(pool.imap_unordered(process_and_write_file, tasks), total=len(tasks), desc="Converting"): pass

    print("\nConversion Complete (Greedy Value).")
