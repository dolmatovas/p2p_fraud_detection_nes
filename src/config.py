"""
Конфигурация пайплайна.
"""

# ─── Data ───
N_ACCOUNTS = 10_000
N_TRANSACTIONS = 100_000
FRAUD_RATE = 0.02
N_FRAUD_CLUSTERS = 50
DAYS_HISTORY = 90
RANDOM_SEED = 42

# ─── Graph ───
GRAPH_LOOKBACK_DAYS = 30

# ─── Features ───
USE_GRAPH_FEATURES = True

# ─── Model ───
TEST_SIZE = 0.2
VAL_SIZE = 0.1
LGBM_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'max_depth': 8,
    'num_leaves': 64,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'scale_pos_weight': 15,  # ~ inverse of fraud rate (2%) * imbalance adjustment
    'metric': 'auc',
    'first_metric_only': True,
    'random_state': RANDOM_SEED,
    'verbose': -1,
    'n_jobs': -1,
}

# ─── Paths ───
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, 'data')
MODELS_DIR = os.path.join(ROOT, 'models')
ASSETS_DIR = os.path.join(ROOT, 'assets')
