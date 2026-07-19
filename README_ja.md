> [🇺🇸 English](./README.md) | 🇯🇵 日本語

## Transformer リバーシ AI

このリバーシ AI は、CNNではなく Transformer と Mixture of Experts アーキテクチャを意思決定の基盤とするモデルです。

## 設計思想

### なぜ CNN ではなく Transformer なのか？

CNN は盤面を2次元画像として扱い、畳み込みによって**局所パターン**を捉えます — 決まった近傍内の石の並びを認識するのは得意です。  
しかしオセロの戦略は本質的に**非局所**です：コーナーに置いた石が盤を横断してラインをひっくり返すこともあり、離れたマス同士が互いに強く制約し合う関係を、スライディングカーネルでは捉えきれません。

64マスそれぞれを **トークン** として扱うことで、Transformer の self-attention は任意の2マス間の関係を1層で直接モデル化できます — コーナーの影響力、長い対角線の制圧、グローバルな着手可能数まで、畳み込み層を何枚も重ねることなく表現できます。

> n-gram や RNN 系モデルが苦手とする長距離依存を LLM がモデル化する原理と、まったく同じ発想です。

### なぜ Mixture of Experts (MoE) なのか？

通常の Transformer は、すべての位置・すべてのステップで**同じ** MHA・FFN の重みを使います。  
しかしオセロでは、最適な計算処理が文脈に強く依存します：

- **序盤**：グローバルな位置戦略が支配的 → attention 重視の計算がより有効
- **中終盤**：ひっくり返し枚数の計算や合法手の評価が支配的 → feed-forward 重視の計算がより有効

MoE を使うことで、モデルは現在の盤面状態とイテレーションステップに応じて、どのエキスパートモジュール（MHA系・FFN系）を活性化するかを**動的に選択**できます。  
総パラメータ数を比例増加させることなく、異なる「思考スタイル」を使い分ける柔軟性を持たせています。

### 最新 LLM との対応

このプロジェクトのいくつかの設計上の選択は、最先端の言語モデルのアーキテクチャを意図的に参照しています：

| このプロジェクト                                 | 最新 LLM（例：LLaMA、Mixtral、DeepSeek）          |
| ------------------------------------------------ | ------------------------------------------------- |
| マスごとのトークン埋め込み（行/列/手数）         | トークンごとの位置埋め込み / RoPE                 |
| ステップ条件付きルーティングの `DynamicAssembly` | MoE ルーティング（token-choice / expert-choice）  |
| RMSNorm（MoE-2）                                 | LayerNorm に代わる RMSNorm                        |
| SwiGLU FFN — `gate * hidden → project`（MoE-2）  | SwiGLU / GeGLU ゲート付き FFN                     |
| 補助ロードバランシングロス（MoE-2）              | エキスパート負荷分散ロス（Mixtral、DeepSeek-MoE） |
| デュアル価値ヘッド — 勝率 + スコア差（MoE-2）    | 多目的出力ヘッド                                  |
| `steps` 上書きによるゼロショット深さ外挿         | 推論時計算スケーリング（Chain-of-Thought）        |

## コマンド

- 学習 `python train.py` -> `python AI/data_processing/tfrecord_converter.py` -> `python AI/training/train_loop.py`
- 対局確認 `python review.py`（AI vs ランダムボット）
- 対局確認（並列）`python review_parallel.py`（AI vs ランダムボット、マルチプロセス）
- 対局確認 `python tools/reviewHuman.py`（AI vs 人間入力）

## 使用ファイル

- train.py : 学習用棋譜の生成
- tfrecord_converter.py : msgpack を TFRecord に変換
- train_loop.py : TFRecord から AI モデルを新規作成
- review.py : 対局確認（vs ランダムボット）
- review_parallel.py : 並列対局確認（vs ランダムボット、マルチプロセス）
- reviewHuman.py : 対局確認（vs 人間入力）
- config.py : 全プログラム共通の設定ファイル
- model.yaml : モデルのパラメータ設定ファイル

### モデルアーキテクチャ

`model.yaml` で切り替え可能な、2種類の MoE ベース Transformer アーキテクチャを用意しています。

---

#### MoE-1 — 軽量 Dynamic Assembly

共有エキスパートプールとソフトルーティングによるコンパクトなアーキテクチャ。

- **バックボーン**：Pre-LN + 残差接続の Transformer
- **入力**：`(8, 8, 2)` — 自石 / 相手石
- **入力埋め込み**：
  - 空間埋め込み（行 / 列）+ 時間埋め込み（手数）
- **Dynamic Blocks**（`DynamicAssembly`）：
  - MHA + FFN エキスパートの共有プールに対するステップごとのソフトルーティング
  - ルーティングをイテレーションインデックスで条件付けるステップ埋め込み
  - ブロック内での反復的な再帰的処理（`steps` 回）
- **Policy Head**：Dense → Softmax（64手）
- **Value Head**：Conv1D → Flatten → Dense → Tanh（スカラー勝率）
- **ソース**：[`MoE_1.py`](./AI/models/MoE_1.py)

---

#### MoE-2 — 強化版 Dynamic Assembly

正規化の強化、ゲート付き FFN、空間的 Attention バイアス、デュアル価値推定を備えた改良版アーキテクチャ。

- **バックボーン**：RMSNorm + 残差接続の Transformer
- **入力**：`(8, 8, 3)` — 自石 / 相手石 / 合法手
- **入力埋め込み**：
  - 空間埋め込み（行 / 列）+ 時間埋め込み（手数）
- **Dynamic Blocks**（`DynamicAssembly`）：
  - MHA ルーターと FFN ルーターを分離（独立したソフトルーティング）
  - オプションの **8方向 Attention Mask** — 同行・同列・同斜めのマスのみに Attention を制限（オセロ固有の帰納バイアス）
  - **SwiGLU FFN**（`w1` / `w2` / `w3`、隠れ次元 = 8/3 × d_model）
  - Top-k スパースディスパッチ + 補助ロードバランシングロス
  - イテレーション条件付きルーティングのためのステップ埋め込み
- **Policy Head**：RMSNorm → Dense → Softmax（64手）
- **Value Head**：
  - **Attention Pooling**（学習済みクエリによるシーケンスへのクロスアテンション）
  - 共有 Dense 層
  - **Win Head**（`win_out`）：Dense → Tanh（勝率）
  - **Score Head**（`score_out`）：Dense → Tanh（スコア差）
  - 2次元価値ベクトル `v` として出力を結合
- **ソース**：[`MoE_2.py`](./AI/models/MoE_2.py)

---

### モデルバリアント（`model.yaml`）

| キー  | アーキテクチャ | embed_dim | blocks | heads | 備考                                      |
| ----- | -------------- | --------- | ------ | ----- | ----------------------------------------- |
| m1    | moe_1          | 128       | 4      | 4     | MoE-1 ベースライン                        |
| m1_2  | moe_1          | 128       | 4      | 4     | MoE-1（dropout・lr 調整済み・デフォルト） |
| m2    | moe_2          | 128       | 4      | 4     | MoE-2（8方向マスク付き）                  |
| m2s   | moe_2          | 96        | 3      | 3     | MoE-2 小型バリアント                      |
| heavy | transformer    | 256       | 8      | 8     | 大型純粋 Transformer                      |
| nano  | transformer    | 32        | 3      | 4     | テスト用超小型 Transformer                |

> モデルのハイパーパラメータ（層数・ヘッド数・次元数・ステップ数）は `model.yaml` で設定できます。
