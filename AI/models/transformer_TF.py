import os
import sys
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class PositionalEmbedding(layers.Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.row_emb = layers.Embedding(8, d_model, name="row_emb")
        self.col_emb = layers.Embedding(8, d_model, name="col_emb")
        self.row_idx = tf.constant([i // 8 for i in range(64)], dtype=tf.int32)
        self.col_idx = tf.constant([i % 8 for i in range(64)], dtype=tf.int32)

    def call(self, x):
        r_emb = self.row_emb(self.row_idx)
        c_emb = self.col_emb(self.col_idx)
        return x + r_emb + c_emb

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model})
        return config

def transformer_block(x, d_model, num_heads, rate=0.2):
    x_norm = layers.LayerNormalization(epsilon=1e-6)(x)
    attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)(x_norm, x_norm)
    x = layers.Add()([x, attn_output])
    x_norm = layers.LayerNormalization(epsilon=1e-6)(x)
    ffn_output = layers.Dense(d_model * 4, activation='gelu')(x_norm)
    ffn_output = layers.Dense(d_model)(ffn_output)
    x = layers.Add()([x, ffn_output])
    return x

def build_model(input_shape=(8, 8, 2), d_model=64, num_blocks=4, num_heads=4):
    inputs = layers.Input(shape=input_shape, dtype=tf.float32)
    x = layers.Reshape((64, 2))(inputs)
    x = layers.Dense(d_model)(x)
    x = PositionalEmbedding(d_model)(x)
    
    for i in range(num_blocks):
        x = transformer_block(x, d_model, num_heads, rate=0.2)

    # Policy Head
    policy_x = layers.Dense(d_model, activation='relu', name="policy_hidden")(x)
    policy_logits = layers.Dense(1, name="policy_logits_pre")(policy_x)
    policy_logits = layers.Reshape((64,))(policy_logits)
    policy_head = layers.Activation('softmax', name='policy', dtype='float32')(policy_logits)

    # Value Head
    value_x = layers.GlobalAveragePooling1D()(x)
    value_x = layers.Dense(d_model, activation='relu', name="value_hidden")(value_x)
    value_head = layers.Dense(1, activation='tanh', name='value', dtype='float32')(value_x)

    return models.Model(inputs=inputs, outputs=[policy_head, value_head])
