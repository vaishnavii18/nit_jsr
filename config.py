# config.py
import os

# Training Configuration
NUM_CLIENTS = 5
NUM_ROUNDS = 20
LOCAL_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.01
TRUST_THRESHOLD = 0.3

# Paths
RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'

# Create directories
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Device will be set in main.py (after torch is imported)
DEVICE = None