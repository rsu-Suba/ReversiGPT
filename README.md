> 🇺🇸 English | [🇯🇵 日本語](./README_ja.md)

## Transformer Reversi AI
This Reversi AI is a Transformer-based model that relies on Transformer and Mixture of Experts architectures for its decision-making, rather than using CNN.

## Design Philosophy

### Why Transformer instead of CNN?

CNN treats the board as a 2D image and captures **local patterns** through convolution — it is good at recognizing stone clusters in a fixed neighborhood.  
However, Othello strategy is inherently **non-local**: a stone placed in a corner can flip lines all the way across the board, and distant cells often constrain each other in ways that a sliding kernel cannot capture.

By treating each of the 64 cells as a **token**, the Transformer's self-attention can directly model any cell-to-cell relationship in a single layer — corner influence, long diagonal control, and global mobility can all be expressed without stacking many convolution layers.

> This parallels how LLMs model long-range dependencies in text that n-gram or RNN-style models struggle with.

### Why Mixture of Experts (MoE)?

A standard Transformer uses the **same** MHA and FFN weights at every position and every step.  
In Othello, the optimal computation is highly context-dependent:

- **Opening**: global positional strategy dominates → attention-heavy computation is more useful
- **Mid/End game**: local flip counting and legal-move evaluation dominate → feed-forward computation is more useful

MoE allows the model to **dynamically select** which expert module (MHA variant or FFN variant) to activate, conditioned on the current board state and iteration step.  
This gives the model the flexibility to apply different "thinking styles" without increasing the total parameter count proportionally.

### Alignment with Modern LLMs

Several design choices in this project deliberately mirror the architecture of state-of-the-art language models:

| This project | Modern LLMs (e.g. LLaMA, Mixtral, DeepSeek) |
|---|---|
| Token embedding per cell (row/col/time) | Positional / rotary embeddings per token |
| `DynamicAssembly` with step-conditioned routing | MoE routing (token-choice or expert-choice) |
| RMSNorm (MoE-2) | RMSNorm replacing LayerNorm |
| SwiGLU FFN — `gate * hidden → project` (MoE-2) | SwiGLU / GeGLU gated FFN |
| Auxiliary load-balancing loss (MoE-2) | Expert load balancing loss (Mixtral, DeepSeek-MoE) |
| Dual value head — win rate + score diff (MoE-2) | Multi-objective output heads |
| Zero-shot depth extrapolation via `steps` override | Inference-time compute scaling (chain-of-thought) |

## Commands

-  Study `python train.py` -> `python AI/data_processing/tfrecord_converter.py` -> `python AI/training/train_loop.py`
-  Review `python review.py` (AI vs Random Bot)
-  Review (Parallel) `python review_parallel.py` (AI vs Random Bot, multi-process)
-  Review `python tools/reviewHuman.py` (AI vs Human)

## Files used

-  train.py : Generating game records for training data
-  tfrecord_converter.py : Convert msgpacks to TFRecord
-  train_loop.py : Create new AI model from TFRecord
-  review.py : Review (vs Random bot)
-  review_parallel.py : Review in parallel (vs Random bot, multi-process)
-  reviewHuman.py : Review (vs Human input)
-  config.py : Config file for all programs
-  model.yaml : Parameters file for models

### Model Architecture

Two MoE-based Transformer architectures are currently available, selectable via `model.yaml`.

---

#### MoE-1 — Lightweight Dynamic Assembly
A compact architecture with a shared expert pool and soft routing.

- **Backbone**: Transformer with Pre-LN and Residual connections
- **Input**: `(8, 8, 2)` — own stones / opponent stones
- **Input Embedding**:
  - Spatial (Row / Col) + Temporal (Move count) Embeddings
- **Dynamic Blocks** (`DynamicAssembly`):
  - Per-step soft routing over a shared pool of MHA + FFN experts
  - Step Embedding to condition routing on iteration index
  - Iterative recurrent processing (`steps` iterations per block)
- **Policy Head**: Dense → Softmax (64 moves)
- **Value Head**: Conv1D → Flatten → Dense → Tanh (scalar win rate)
- **Source**: [`MoE_1.py`](./AI/models/MoE_1.py)

---

#### MoE-2 — Enhanced Dynamic Assembly
An upgraded architecture with stronger normalization, gated FFN, spatial attention bias, and dual value estimation.

- **Backbone**: Transformer with RMSNorm and Residual connections
- **Input**: `(8, 8, 3)` — own stones / opponent stones / legal moves
- **Input Embedding**:
  - Spatial (Row / Col) + Temporal (Move count) Embeddings
- **Dynamic Blocks** (`DynamicAssembly`):
  - Separate MHA router and FFN router (independent soft routing)
  - Optional **8-Direction Attention Mask** — restricts attention to cells sharing row, column, or diagonal (Othello-aware inductive bias)
  - **SwiGLU FFN** (`w1` / `w2` / `w3`, hidden dim = 8/3 × d_model)
  - Top-k sparse dispatch with auxiliary load-balancing loss
  - Step Embedding for iteration-conditioned routing
- **Policy Head**: RMSNorm → Dense → Softmax (64 moves)
- **Value Head**:
  - **Attention Pooling** (learned query cross-attention over sequence)
  - Shared Dense layer
  - **Win Head** (`win_out`): Dense → Tanh (win rate)
  - **Score Head** (`score_out`): Dense → Tanh (score difference)
  - Outputs concatenated as a 2-dim value vector `v`
- **Source**: [`MoE_2.py`](./AI/models/MoE_2.py)

---

### Model Variants (`model.yaml`)

| Key    | Architecture | embed_dim | blocks | heads | Notes                                    |
|--------|-------------|-----------|--------|-------|------------------------------------------|
| m1     | moe_1       | 128       | 4      | 4     | Baseline MoE-1                           |
| m1_2   | moe_1       | 128       | 4      | 4     | MoE-1 with dropout & lr tuned (default)  |
| m2     | moe_2       | 128       | 4      | 4     | MoE-2 with 8-dir mask                    |
| m2s    | moe_2       | 96        | 3      | 3     | Smaller MoE-2 variant                    |
| heavy  | transformer | 256       | 8      | 8     | Large pure Transformer                   |
| nano   | transformer | 32        | 3      | 4     | Tiny Transformer for testing             |

> Model hyperparameters (layers, heads, dimensions, steps) can be configured in `model.yaml`.
