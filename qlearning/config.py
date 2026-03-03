"""
Shared Q-learning configuration.

Keep training and inference parameters in one place to avoid silent mismatch.
"""

# State discretization
GRID_SIZE_X = 20
GRID_SIZE_Y = 15

# Learning hyperparameters
LEARNING_RATE = 0.15
DISCOUNT_FACTOR = 0.90
EPSILON_START = 1.00
EPSILON_MIN = 0.05

# Decayed once per episode (not per step)
EPSILON_DECAY_PER_EPISODE = 0.997

# Environment defaults
DEFAULT_MAX_STEPS = 1800

