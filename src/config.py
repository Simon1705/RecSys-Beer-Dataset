"""
Configuration file for Funk-SVD hyperparameters and system constants
"""

# Hyperparameter defaults
DEFAULT_N_FACTORS = 50
DEFAULT_LEARNING_RATE = 0.005
DEFAULT_REG_PARAM = 0.02
DEFAULT_N_EPOCHS = 20

# Data split configuration
DEFAULT_TEST_RATIO = 0.2
DEFAULT_RANDOM_STATE = 42

# Rating constraints
MIN_RATING = 1.0
MAX_RATING = 5.0

# Recommendation defaults
DEFAULT_N_RECOMMENDATIONS = 10

# Model persistence
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
DATA_DIR = "data"

# Training configuration
VERBOSE_TRAINING = True
MIN_REQUIRED_RATINGS = 1000

# Hyperparameter ranges for tuning
HYPERPARAMETER_RANGES = {
    "n_factors": [10, 20, 50, 100, 200],
    "learning_rate": [0.001, 0.005, 0.01],
    "reg_param": [0.01, 0.02, 0.05],
    "n_epochs": [10, 20, 50]
}

# Column names for dataset
COLUMN_USER = "review_profilename"
COLUMN_ITEM = "beer_name"
COLUMN_RATING = "review_overall"
