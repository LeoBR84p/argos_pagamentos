import os
import sys
import dash_bootstrap_components as dbc
from pathlib import Path

# Add project root to path to import from other modules if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import get_ensemble_config, get_benford_config

# Get configs for paths
ensemble_cfg = get_ensemble_config()
benford_cfg = get_benford_config()

# Paths (Reusing from configs)
DATA_PATH = ensemble_cfg.ensemble_csv
AUTOENCODER_PATH = ensemble_cfg.autoencoder_results
TCN_PATH = ensemble_cfg.tcn_autoencoder_results
ISO_FOREST_PATH = ensemble_cfg.iso_forest_results
DIST_QUARTIL_PATH = ensemble_cfg.dist_quartil_results
BENFORD_PATH = benford_cfg.output_csv

# Load SARIMA path
from src.config import get_sarima_config
sarima_cfg = get_sarima_config()
SARIMA_PATH = sarima_cfg.output_score_csv

# Visual Settings
THEME = dbc.themes.FLATLY  # Light theme
# Custom Palette - Vibrant and Professional (Light Mode)
COLORS = {
    'background': '#FFFFFF',
    'text': '#2C3E50',          # Dark Blue-Grey
    'primary': '#00A8E8',       # Cyan/Blue
    'secondary': '#F25F5C',     # Coral/Orange
    'success': '#00CC66',       # Emerald Green
    'warning': '#FFD166',       # Yellow
    'danger': '#EF476F',        # Red/Pink
    'info': '#118AB2',          # Blue
    'light': '#F8F9FA',         # Light Grey
    'dark': '#343A40',          # Dark Grey
    'anomalia': '#FF0055',      # Distinct color for anomalies
    'normal': '#00CC99',        # Distinct color for normal
    'grid': '#E0E0E0'
}

# Plotly Template
PLOTLY_TEMPLATE = "plotly_white"

# Data Settings
DATE_COL = 'data_lancto'
VALUE_COL = 'mont_mi'
LOG_VALUE_COL = 'log_mont_mi'
SCORE_COL = 'ensemble_score'
ANOMALY_LABEL_COL = 'anomaly_label'

# Models
MODELS = {
    'Autoencoder': 'autoencoder',
    'TCN': 'tcn',
    'Isolation Forest': 'iso_forest',
    'SARIMA': 'sarima',
    'IQR': 'iqr',
    'Ensemble': 'ensemble'
}

# Statistical Settings
CONFIDENCE_LEVEL = 0.99
ALPHA = 1 - CONFIDENCE_LEVEL
