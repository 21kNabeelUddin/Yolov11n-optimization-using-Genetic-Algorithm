import torch

# GA Hyperparameters
POPULATION_SIZE = 12
GENERATIONS = 10
TOURNAMENT_SIZE = 4
CROSSOVER_PROB = 0.75
MUTATION_PROB = 0.35
ELITISM_COUNT = 2
EARLY_STOP_PATIENCE = 6

# Fitness Weights
LAMBDA_FLOPS = 0.35

# Proxy Training Hyperparameters
PROXY_EPOCHS = 3
IMG_SIZE = 640  # Default but can be evolved
BATCH_SIZE = 16

# Baseline Configuration
BASELINE_MODEL = "yolo11n.pt"
DATA_CONFIG = "face_data.yaml"
BASELINE_FLOPS = 6.4406
BASELINE_MAP50 = 0.8797  # Actual benchmark from 20-epoch training
NC = 1


# GENE Ranges
GENE_RANGES = {
    'depth_mult': (0.1, 1.0),
    'width_mult': (0.1, 1.0),
    'prune_stage2': (0.0, 0.8),
    'prune_stage3': (0.0, 0.8),
    'prune_stage4': (0.0, 0.8),
    'c2f_scale': (0.25, 1.0),
    'head_width': (0.25, 1.0),
    'sppf_flag': [0, 1], # Discrete
    'input_resolution': [320, 416, 512, 640] # Discrete
}

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
