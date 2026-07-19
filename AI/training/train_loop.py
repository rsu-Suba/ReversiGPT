import sys
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import math
import glob
import json
import datetime
import multiprocessing
import tensorflow as tf
import numpy as np
import keras
from keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, TensorBoard
from keras import mixed_precision
from tqdm import tqdm
from AI.models.model_selector import try_load_model, create_model
from AI.config_loader import load_config
from AI.config import (TRAINING_DATA_DIR, CURRENT_GENERATION_DATA_SUBDIR, EPOCHS)
from AI.training.scheduler import WarmupCosineDecay

config = load_config()
if len(sys.argv) > 2:
    override_model = sys.argv[2]
    print(f"Overriding model config to: {override_model}")
    class Args:
        model = override_model
    config = load_config(Args())

print(f"Loaded config for model: {config['model_name']}")

TRAINED_MODEL_SAVE_PATH = config.get('model_save_path', './models/TF/model.h5')
BATCH_SIZE = config.get('batch_size',500)
learning_rate = config.get('learning_rate', 2.0e-5)
label_smoothing_value = config.get('label_smoothing', 1.0e-8)
weight_decay = config.get('weight_decay', 0.01)

mixed_precision.set_global_policy('mixed_float16')


def _parse_function(example_proto):
    feature_description = {
        'input_planes': tf.io.FixedLenFeature([], tf.string),
        'policy': tf.io.FixedLenFeature([], tf.string),
        'value': tf.io.VarLenFeature(tf.float32),
    }
    parsed_features = tf.io.parse_single_example(example_proto, feature_description)

    input_planes = tf.io.parse_tensor(parsed_features['input_planes'], out_type=tf.float32)
    policy = tf.io.parse_tensor(parsed_features['policy'], out_type=tf.float32)
    
    value_sparse = parsed_features['value']
    value_dense = tf.sparse.to_dense(value_sparse)
    value_dense = tf.pad(value_dense, [[0, tf.maximum(0, 2 - tf.shape(value_dense)[0])]])
    value_dense = tf.reshape(value_dense[:2], (2,))

    input_planes = tf.reshape(input_planes, (8, 8, 3))
    policy = tf.reshape(policy, (64, ))

    return input_planes, policy, value_dense


def _preprocess_and_augment(input_planes, policy, value):
    policy = tf.reshape(policy, (8, 8))
    policy_3d = policy[..., tf.newaxis]
    transform_idx = tf.random.uniform(shape=[], minval=0, maxval=8, dtype=tf.int32)

    def apply_transform(img, pol, idx):
        img, pol = tf.cond(
            idx >= 4, lambda: (tf.image.transpose(img), tf.image.transpose(pol)), lambda:
            (img, pol)
        )
        idx = idx % 4
        img, pol = tf.cond(
            tf.logical_or(tf.equal(idx, 2), tf.equal(idx, 3)), lambda:
            (tf.image.flip_up_down(img), tf.image.flip_up_down(pol)), lambda: (img, pol)
        )
        img, pol = tf.cond(
            tf.logical_or(tf.equal(idx, 1), tf.equal(idx, 3)), lambda:
            (tf.image.flip_left_right(img), tf.image.flip_left_right(pol)), lambda: (img, pol)
        )

        return img, pol

    img, transformed_pol_3d = apply_transform(input_planes, policy_3d, transform_idx)
    transformed_pol_2d = tf.squeeze(transformed_pol_3d, axis=-1)
    transformed_pol_flat = tf.reshape(transformed_pol_2d, (64, ))

    return img, transformed_pol_flat, value


def create_dataset(tfrecord_files_list, batch_size, is_training=True, weights=None, total_samples=None):
    if not tfrecord_files_list:
        raise ValueError("No TFRecord files provided.")

    datasets = []
    for files in tfrecord_files_list:
        if not files:
            continue
        ds = tf.data.Dataset.from_tensor_slices(files)
        if is_training:
            ds = ds.shuffle(len(files))
        
        ds = ds.interleave(
            lambda x: tf.data.TFRecordDataset(x, num_parallel_reads=tf.data.AUTOTUNE),
            cycle_length=tf.data.AUTOTUNE,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=not is_training
        )
        if is_training:
            ds = ds.repeat()
        datasets.append(ds)

    if len(datasets) == 1:
        dataset = datasets[0]
    else:
        if weights is None:
            weights = [1.0 / len(datasets)] * len(datasets)
        dataset = tf.data.Dataset.sample_from_datasets(datasets, weights=weights)

    if is_training:
        buffer_size = min(total_samples, 50000) if total_samples else 50000
        dataset = dataset.shuffle(buffer_size=buffer_size)
    elif not is_training and len(datasets) > 1:
        pass

    dataset = dataset.map(_parse_function, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(_preprocess_and_augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=True)

    if config.get('arch', '').lower() == 'moe_2':
        @tf.function
        def format_targets(x, p, v):
            return x, {
                'p': p,
                'v': v
            }
    else:
        @tf.function
        def format_targets(x, p, v):
            v_outcome = v[:, 0:1]
            return x, {
                'p': p,
                'v': v_outcome
            }

    dataset = dataset.map(format_targets, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    return dataset


def _count_single_file(file_path):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    try:
        return sum(1 for _ in tf.data.TFRecordDataset(file_path))
    except:
        return 0


def count_tfrecord_samples(file_paths):
    print(f"Counting samples in {len(file_paths)} files (Parallel CPU)...")
    num_workers = min(len(file_paths), os.cpu_count() or 1)
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(processes=num_workers) as pool:
        counts = list(
            tqdm(
                pool.imap_unordered(_count_single_file, file_paths),
                total=len(file_paths),
                desc="Counting samples"
            )
        )

    return int(sum(counts))


def get_cached_sample_count(file_paths, cache_dir):
    cache_file = os.path.join(cache_dir, 'sample_count_cache.json')
    current_file_count = len(file_paths)

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)

            if cache_data.get('file_count') == current_file_count:
                print(
                    f"Using cached sample count from {cache_file} (Samples: {cache_data.get('total_samples')})"
                )
                return cache_data.get('total_samples')
        except Exception as e:
            print(f"Failed to read cache file: {e}")

    total_samples = count_tfrecord_samples(file_paths)

    try:
        with open(cache_file, 'w') as f:
            json.dump({'file_count': current_file_count, 'total_samples': total_samples}, f)
        print(f"Updated sample count cache at {cache_file}")
    except Exception as e:
        print(f"Failed to write cache file: {e}")

    return total_samples


class ExpertUsageLogger(Callback):
    def __init__(self, dataset):
        super().__init__()
        self.sample_batch = next(iter(dataset.take(1))) if dataset is not None else None

    def on_epoch_end(self, epoch, logs=None):
        if self.sample_batch is None:
            return
        inputs, _ = self.sample_batch
        _ = self.model(inputs, training=False)

        print(f"\n--- Epoch {epoch+1} Expert Analysis ---")

        for layer in self.model.layers:
            self._check_recursive(layer, epoch)

    def _check_recursive(self, layer, epoch):
        if hasattr(layer, 'layers'):
            for sub in layer.layers:
                self._check_recursive(sub, epoch)

        if 'dynamic_assembly' in layer.name:
            if hasattr(layer, 'last_mha_probs'):
                probs = layer.last_mha_probs
                if isinstance(probs, list): probs = tf.reduce_mean(probs, axis=0)
                self._log_usage(probs.numpy(), "MHA (Vision)")
            if hasattr(layer, 'last_probs'):
                probs = layer.last_probs
                if isinstance(probs, list): probs = tf.reduce_mean(probs, axis=0)
                self._log_usage(probs.numpy(), "FFN (Knowledge)")
        elif hasattr(layer, 'last_probs') and layer.last_probs is not None:
            probs = layer.last_probs
            if isinstance(probs, list):
                probs = tf.reduce_mean(probs, axis=0)
            self._log_usage(probs.numpy(), f"Router: {layer.name}")

    def _log_usage(self, probs, title):
        if len(probs.shape) == 3:
            usage = np.mean(probs, axis=(0, 1))
        else:
            usage = np.mean(probs, axis=0)

        std = np.std(usage)
        print(f" [{title} Usage Distribution] StdDev: {std:.4f}")
        for i, u in enumerate(usage):
            bar = "█" * int(u * 20)
            print(f"  Exp {i}: {u:5.1%} {bar}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('data_subdirs', type=str)
    parser.add_argument('model_name', type=str)
    args = parser.parse_args()

    subdirs = args.data_subdirs.split(',')
    
    train_tfrecord_files_list = []
    for subdir in subdirs:
        data_dir = os.path.join(TRAINING_DATA_DIR, subdir.strip(), 'tfrecords')
        train_dir = os.path.join(data_dir, 'train')
        if os.path.exists(train_dir):
            files = glob.glob(os.path.join(train_dir, '*.tfrecord'))
            if files:
                train_tfrecord_files_list.append(files)
    
    val_tfrecord_files_list = []
    for subdir in subdirs:
        data_dir = os.path.join(TRAINING_DATA_DIR, subdir.strip(), 'tfrecords')
        val_dir = os.path.join(data_dir, 'val')
        if os.path.exists(val_dir):
            files = glob.glob(os.path.join(val_dir, '*.tfrecord'))
            if files:
                val_tfrecord_files_list.append(files)

    if not train_tfrecord_files_list:
        print(f"No TFRecord found in directories: {subdirs}")
        exit()

    print(f"Train TFRecord subdirs : {len(train_tfrecord_files_list)}, Val TFRecord subdirs : {len(val_tfrecord_files_list)}")

    total_train_samples = 0
    for subdir in subdirs:
        d = os.path.join(TRAINING_DATA_DIR, subdir.strip(), 'tfrecords', 'train')
        if os.path.exists(d):
            fs = glob.glob(os.path.join(d, '*.tfrecord'))
            total_train_samples += get_cached_sample_count(fs, d)
            
    train_dataset = create_dataset(
        train_tfrecord_files_list, BATCH_SIZE, is_training=True, total_samples=total_train_samples
    )

    val_dataset = None
    total_val_samples = 0
    if val_tfrecord_files_list:
        for subdir in subdirs:
            d = os.path.join(TRAINING_DATA_DIR, subdir.strip(), 'tfrecords', 'val')
            if os.path.exists(d):
                fs = glob.glob(os.path.join(d, '*.tfrecord'))
                total_val_samples += get_cached_sample_count(fs, d)
        val_dataset = create_dataset(val_tfrecord_files_list, BATCH_SIZE, is_training=False)

    model = None
    if os.path.exists(TRAINED_MODEL_SAVE_PATH):
        print(f"Resuming training from model: {TRAINED_MODEL_SAVE_PATH}")
        model = try_load_model(TRAINED_MODEL_SAVE_PATH, config=config)

    if model is None:
        print("No existing model found or failed to load. Creating a new model.")
        model = create_model(config)

    model.summary()

    total_epochs = EPOCHS
    steps_per_epoch = total_train_samples // BATCH_SIZE
    total_steps = total_epochs * steps_per_epoch

    lr_schedule = WarmupCosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=total_steps,
        warmup_steps=int(steps_per_epoch * 2.0),
        alpha=0.01
    )

    log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = TensorBoard(log_dir=log_dir, update_freq=50)
    # lr_schedule = 2.0e-4

    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule, clipnorm=1.0, weight_decay=0.01
    )

    model.compile(
        optimizer=optimizer,
        loss={
            'p': keras.losses.CategoricalCrossentropy(from_logits=False, label_smoothing=label_smoothing_value),
            'v': 'mean_squared_error'
        },
        loss_weights={
            'p': 1.0,
            'v': 1.1
        },
        metrics={
            'p': [
                keras.metrics.CategoricalAccuracy(name='acc')
            ],
            'v': 'mse'
        },
        jit_compile=True
    )

    early_stopping = EarlyStopping(
        monitor='val_loss', min_delta=1e-5, patience=10, restore_best_weights=True, verbose=1
    )

    model_checkpoint_callback = ModelCheckpoint(
        filepath=TRAINED_MODEL_SAVE_PATH,
        save_weights_only=False,
        save_best_only=True,
        save_freq='epoch',
        verbose=1
    )

    expert_logger = ExpertUsageLogger(val_dataset)

    print("\n--- Train start ---")
    
    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        steps_per_epoch=total_train_samples // BATCH_SIZE,
        validation_data=val_dataset,
        validation_steps=(total_val_samples // BATCH_SIZE) if val_dataset else None,
        callbacks=[
            early_stopping,
            model_checkpoint_callback,
            tensorboard_callback,
            expert_logger
        ]
    )

    print("\n--- Train finish -> Save new model ---")
    model.save(TRAINED_MODEL_SAVE_PATH)
    print(f"Best model saved -> {TRAINED_MODEL_SAVE_PATH}")
