import os
import sys
import glob
import collections
import tensorflow as tf
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from AI.config import TRAINING_DATA_DIR, CURRENT_GENERATION_DATA_SUBDIR

def _parse_function(example_proto):
    feature_description = {
        'input_planes': tf.io.FixedLenFeature([], tf.string),
        'policy': tf.io.FixedLenFeature([], tf.string),
        'value': tf.io.FixedLenFeature([], tf.float32),
    }
    parsed = tf.io.parse_single_example(example_proto, feature_description)
    cb = tf.io.parse_tensor(parsed['input_planes'], out_type=tf.float32)
    return tf.reshape(cb, (8, 8, 2))

def analyze_tfrecords(directory_path):
    if not os.path.isdir(directory_path):
        print(f"Error: Directory not found at {directory_path}")
        return

    tfrecord_files = glob.glob(os.path.join(directory_path, '**', '*.tfrecord'), recursive=True)
    if not tfrecord_files:
        tfrecord_files = glob.glob(os.path.join(directory_path, '*.tfrecord'))
    
    if not tfrecord_files:
        print(f"No .tfrecord files found in {directory_path}")
        return

    print(f"--- Analyzing {len(tfrecord_files)} TFRecord files in {directory_path} ---")

    unique_boards = set()
    game_phase_counts = collections.Counter()
    total_states = 0
    
    total_files = len(tfrecord_files)

    for file_path in tqdm(tfrecord_files, desc="Analyzing Files"):
        try:
            raw_dataset = tf.data.TFRecordDataset(file_path)
            parsed_dataset = raw_dataset.map(_parse_function, num_parallel_calls=tf.data.AUTOTUNE)
            
            for board_tensor in parsed_dataset:
                total_states += 1
                board_np = board_tensor.numpy().astype(np.int8)
                
                my_stones = board_np[:,:,0].tobytes()
                opp_stones = board_np[:,:,1].tobytes()
                board_key = (my_stones, opp_stones)
                
                unique_boards.add(board_key)
                stone_count = np.sum(board_np)

                if stone_count < 20:
                    game_phase_counts['Opening (0-19)'] += 1
                elif stone_count < 40:
                    game_phase_counts['Mid-game (20-39)'] += 1
                else:
                    game_phase_counts['Endgame (40-64)'] += 1
                    
        except Exception as e:
            print(f"\nError processing {file_path}: {e}")

    print("--- Analyzed")
    
    if total_states == 0:
        print("No valid game states found.")
        return

    uniqueness_ratio = (len(unique_boards) / total_states) * 100
    
    print(f"Total Game States : {total_states:,}")
    print(f"Unique Game States: {len(unique_boards):,}")
    print(f"Uniqueness Ratio  : {uniqueness_ratio:.2f}%")
    
    if uniqueness_ratio < 10.0:
        print(">> WARNING: Low diversity! Dataset contains many duplicate positions.")
    elif uniqueness_ratio > 50.0:
        print(">> EXCELLENT: High diversity dataset.")
    else:
        print(">> GOOD: Moderate diversity.")

    print("\n--- Game Phase Distribution ---")
    for phase, count in sorted(game_phase_counts.items()):
        percentage = (count / total_states) * 100
        print(f"  {phase:<16}: {count:,} states ({percentage:.2f}%)")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_directory = sys.argv[1]
    else:
        target_directory = os.path.join(TRAINING_DATA_DIR, 'm2', 'tfrecords')
        print(f"No directory provided. Using default: {target_directory}")
    
    analyze_tfrecords(target_directory)
