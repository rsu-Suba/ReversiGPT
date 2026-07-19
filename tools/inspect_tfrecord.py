import os
import sys
import tensorflow as tf
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def analyze_dataset(name):
    tfrecord_dir = os.path.join("data", name, 'tfrecords')
    files = tf.io.gfile.glob(os.path.join(tfrecord_dir, "train", "*.tfrecord"))
    
    if not files:
        print(f"No TFRecords found for {name}.")
        return

    def _parse(proto):
        value_shape = [] if 'data_s' in name else [2]
        f = {'input_planes': tf.io.FixedLenFeature([], tf.string),
             'policy': tf.io.FixedLenFeature([], tf.string),
             'value': tf.io.FixedLenFeature(value_shape, tf.float32)}
        return tf.io.parse_single_example(proto, f)

    ds = tf.data.TFRecordDataset(files).map(_parse).take(5000)

    phase_stats = {
        'Opening (0-20)': {'normal': 0, 'reversed': 0},
        'Mid (21-50)':    {'normal': 0, 'reversed': 0},
        'End (51-64)':    {'normal': 0, 'reversed': 0}
    }

    for record in ds:
        val_np = record['value'].numpy()
        val = val_np[0] if len(val_np.shape) > 0 else float(val_np)
        planes = tf.io.parse_tensor(record['input_planes'], tf.float32).numpy()
        
        p_stones = np.sum(planes[:,:,0])
        o_stones = np.sum(planes[:,:,1])
        total_stones = p_stones + o_stones
        
        if abs(val) < 0.1 or p_stones == o_stones:
            continue
            
        is_p_winning = p_stones > o_stones
        is_val_positive = val > 0
        
        is_normal = (is_p_winning == is_val_positive)
        
        if total_stones <= 20:
            key = 'Opening (0-20)'
        elif total_stones <= 50:
            key = 'Mid (21-50)'
        else:
            key = 'End (51-64)'
            
        if is_normal:
            phase_stats[key]['normal'] += 1
        else:
            phase_stats[key]['reversed'] += 1

    print(f"\nDataset: {name}")
    print(f"{'Phase':<15} | {'Normal':<8} | {'Reversed':<8} | {'Correlation':<8}")
    
    total_norm = 0
    total_rev = 0
    
    for phase, stats in phase_stats.items():
        n = stats['normal']
        r = stats['reversed']
        total = n + r
        corr = (n / total * 100) if total > 0 else 0
        print(f"{phase:<15} | {n:<8} | {r:<8} | {corr:.1f}%")
        
        total_norm += n
        total_rev += r

    print(f"Total Normal: {total_norm}, Reversed: {total_rev}")
    if phase_stats['End (51-64)']['reversed'] == 0 and phase_stats['End (51-64)']['normal'] > 0:
         print(">> Endgame Logic: PERFECT (Label matches stone count)")
    elif phase_stats['End (51-64)']['reversed'] > 0:
         print(f">> Endgame Logic: SUSPICIOUS ({phase_stats['End (51-64)']['reversed']} mismatches in endgame)")

if __name__ == "__main__":
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "m6"
    analyze_dataset(dataset_name)