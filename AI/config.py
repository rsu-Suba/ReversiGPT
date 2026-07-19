TRAINING_DATA_DIR = './data'
MODELS_DIR = './models'

# Train
CURRENT_GENERATION_DATA_SUBDIR = 'm2s'
SELF_PLAY_MODEL_PATH = f'{MODELS_DIR}/TF/M2s.keras'
TRAINED_MODEL_SAVE_PATH = f'{MODELS_DIR}/TF/M1-2.keras'
TRANSFORMER_MODEL_PATH = f'{MODELS_DIR}/TF/0G.h5'

NUM_PARALLEL_GAMES = 28
SIMS_N = 256
C_PUCT = 2.5
TOTAL_GAMES = 30000
TRAINING_HOURS = 0
SAVE_DATA_EVERY_N_GAMES = 2000
VS_RANDOM = False
MCTS_PREDICT_BATCH_SIZE = 8
# Model2_Path = f'{MODELS_DIR}/TF/MoE-2.keras'

# trainModel
EPOCHS = 50
BATCH_SIZE = 512

# Inspect
INSPECT_GENERATION_SUBDIR = 'micro_test'
NUMS_TO_SHOW = 5

# Review
# Model_Path = f'{MODELS_DIR}/RN/19G.h5'
Model_Path = f'{MODELS_DIR}/TF/MoE-5.keras'
R_SIMS_N = 5
Play_Games_Num = 10

# compare_models
NUM_GAMES_COMPARE = 10
COMPARE_SIMS_N = 5
Model1_Path = f'{MODELS_DIR}/TF/MoE-1.h5'
Model2_Path = f'{MODELS_DIR}/TF/MoE-3.keras'
Model1_Name = "M1"
Model2_Name = "M3"



# optimizer: AdamW
# learning_rate: 6.018790701331087e-05
# label_smoothing: 0.04165291567423903