"""Configuration for the GCN node classification teaching demo."""

RANDOM_SEED = 42

# Synthetic graph settings
NUM_NODES = 120
NUM_CLASSES = 3
FEATURE_DIM = 8
INTRA_CLASS_EDGE_PROB = 0.18
INTER_CLASS_EDGE_PROB = 0.025

# Data split settings
TRAIN_RATIO = 0.20
VAL_RATIO = 0.20

# Model settings
HIDDEN_DIM = 16
DROPOUT = 0.35

# Training settings
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
EPOCHS = 120
LOG_INTERVAL = 10

# Perturbation demo settings
EDGE_DROP_RATIO = 0.20
NOISE_EDGE_RATIO = 0.20
