import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from src.dashboard import config

# Import centralized configs from src.config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.config import (
    get_autoencoder_config, 
    get_iso_forest_config,
    get_tcn_config,
    get_dist_quartil_config,
    get_benford_config,
)

ae_config = get_autoencoder_config()
iso_config = get_iso_forest_config()
tcn_config = get_tcn_config()
dq_config = get_dist_quartil_config()
benford_config = get_benford_config()

# Global cache for data
_DATA_CACHE = None
_BASE_DATA_CACHE = None
_BENFORD_CACHE = None

def parse_date(date_str):
    try:
        return datetime.strptime(date_str, '%d/%m/%Y')
    except (ValueError, TypeError, AttributeError) as e:
        print(f"Warning: Could not parse date '{date_str}': {e}")
        return None

def get_dynamic_date_range():
    """
    Calculates the global start and end dates based on model configurations.
    Start: Min of (SCORE_START_DATEs and DATE_START)
    End: Max of (SCORE_END_DATEs and DATE_END)
    """
    start_dates = []
    end_dates = []

    # Autoencoder
    if ae_config:
        start_dates.append(parse_date(ae_config.score_start_date))
        end_dates.append(parse_date(ae_config.score_end_date))
    
    # Isolation Forest
    if iso_config:
        start_dates.append(parse_date(iso_config.score_start_date))
        end_dates.append(parse_date(iso_config.score_end_date))

    # TCN
    if tcn_config:
        start_dates.append(parse_date(tcn_config.score_start_date))
        end_dates.append(parse_date(tcn_config.score_end_date))

    # Dist Quartil
    if dq_config:
        start_dates.append(parse_date(dq_config.score_start_date))
        end_dates.append(parse_date(dq_config.score_end_date))

    # Filter Nones
    start_dates = [d for d in start_dates if d is not None]
    end_dates = [d for d in end_dates if d is not None]

    # Defaults if nothing found
    final_start = min(start_dates) if start_dates else datetime(2025, 1, 1)
    final_end = max(end_dates) if end_dates else datetime(2025, 12, 31)

    return final_start, final_end

def load_data(force_reload=False):
    """
    Loads the ensemble data from CSV.
    """
    global _DATA_CACHE
    
    if _DATA_CACHE is not None and not force_reload:
        return _DATA_CACHE
    
    if not os.path.exists(config.DATA_PATH):
        print(f"Error: Data file not found at {config.DATA_PATH}")
        return pd.DataFrame() 
        
    try:
        df = pd.read_csv(config.DATA_PATH, sep=';', decimal=',')
        if len(df.columns) < 2:
             df = pd.read_csv(config.DATA_PATH)

        if config.DATE_COL in df.columns:
            df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], dayfirst=True, errors='coerce')
        
        if config.VALUE_COL in df.columns:
            if df[config.VALUE_COL].dtype == 'object':
                 df[config.VALUE_COL] = df[config.VALUE_COL].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)

            # Log Scale
            df[config.LOG_VALUE_COL] = np.log10(df[config.VALUE_COL].replace(0, np.nan)).fillna(0)
        
        _DATA_CACHE = df
        return df
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()


def load_benford_data(force_reload: bool = False) -> pd.DataFrame:
    """Carrega o output da análise Benford."""
    global _BENFORD_CACHE

    if _BENFORD_CACHE is not None and not force_reload:
        return _BENFORD_CACHE

    path = config.BENFORD_PATH
    if not path or not os.path.exists(path):
        print(f"Error: Benford data file not found at {path}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
        _BENFORD_CACHE = df
        return df
    except Exception as e:
        print(f"Error loading Benford data: {e}")
        return pd.DataFrame()

def load_base_data(force_reload=False):
    """
    Loads the base payments data for total records calculation.
    Filters:
    - Date Range: Dynamic based on model configs
    - Estorno: Empty/Null
    """
    global _BASE_DATA_CACHE
    
    if _BASE_DATA_CACHE is not None and not force_reload:
        return _BASE_DATA_CACHE

    base_path = os.path.join(os.path.dirname(config.DATA_PATH), '..', 'input', 'basepagamentos.csv')
    
    if not os.path.exists(base_path):
        print(f"Error: Base data file not found at {base_path}")
        return pd.DataFrame()

    try:
        # Load only necessary columns to save memory
        cols = ['data_lancto', 'estorno', 'mont_mi']
        df = pd.read_csv(base_path, sep=';', decimal=',', usecols=lambda c: c in cols)
        
        if len(df.columns) < 2:
             df = pd.read_csv(base_path, usecols=lambda c: c in cols)

        # Date Filter
        df['data_lancto'] = pd.to_datetime(df['data_lancto'], dayfirst=True, errors='coerce')
        
        start_date, end_date = get_dynamic_date_range()
        
        df = df[(df['data_lancto'] >= start_date) & (df['data_lancto'] <= end_date)]

        # Estorno Filter (Keep where estorno is null or empty)
        if 'estorno' in df.columns:
            df = df[df['estorno'].isna() | (df['estorno'].astype(str).str.strip() == '')]

        # Value conversion
        if 'mont_mi' in df.columns:
             if df['mont_mi'].dtype == 'object':
                 df['mont_mi'] = df['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)

    except Exception as e:
        print(f"Error loading base data: {e}")
        return pd.DataFrame()

    _BASE_DATA_CACHE = df
    return df

def get_model_data(model_name):
    """
    Load specific model data.
    """
    path = None
    if model_name == 'Autoencoder':
        path = config.AUTOENCODER_PATH
    elif model_name == 'TCN':
        path = config.TCN_PATH
    elif model_name == 'Isolation Forest':
        path = config.ISO_FOREST_PATH
    elif model_name == 'SARIMA':
        path = config.SARIMA_PATH
    elif model_name == 'IQR':
        path = config.DIST_QUARTIL_PATH
    elif model_name == 'Ensemble':
        path = config.DATA_PATH
        
    if path and os.path.exists(path):
        try:
             # Tenta ler com separator ';' primeiro
             df = pd.read_csv(path, sep=';', decimal=',', on_bad_lines='skip')
             if len(df.columns) < 2:
                 # Se falhar, tenta sem delimitadores específicos
                 df = pd.read_csv(path, on_bad_lines='skip')
            
             # For SARIMA, filter for anomalies only
             if model_name == 'SARIMA' and 'nivel_anomalia' in df.columns:
                 df = df[df['nivel_anomalia'] == 'anomalia']
                 
             # Ensure log column exists
             if config.VALUE_COL in df.columns:
                if df[config.VALUE_COL].dtype == 'object':
                     df[config.VALUE_COL] = df[config.VALUE_COL].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
                df[config.LOG_VALUE_COL] = np.log10(df[config.VALUE_COL].replace(0, np.nan)).fillna(0)
                
             print(f"Carregados {len(df)} registros de {model_name}")
             return df
        except Exception as e:
            print(f"Erro ao carregar {model_name}: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    else:
        print(f"Arquivo não encontrado: {path}")
    return pd.DataFrame()

def get_feature_columns(df):
    """
    Returns a list of numeric feature columns, excluding metadata, targets, and SHAP values.
    """
    exclude_cols = ['id', 'emp', 'doc_tipo', 'data_lancto', 'no_doc', 'user', 'destino', 'nome_lotacao', 
                    'ensemble_score', 'anomaly_label', 'detected_by', 'log_mont_mi', 'is_anomaly', 
                    'anomaly_score', 'reconstruction_error', 'mean_reconstruction_error', 'score']
    
    # Exclude SHAP columns
    feature_cols = [c for c in df.columns if c not in exclude_cols 
                    and not c.lower().startswith('shap') 
                    and not 'shap_' in c.lower()
                    and pd.api.types.is_numeric_dtype(df[c])]
    
    return feature_cols

def load_drift_data():
    """
    Loads basepagamentos.csv for Drift analysis, covering Train, Val, and Score periods.
    """
    base_path = os.path.join(os.path.dirname(config.DATA_PATH), '..', 'input', 'basepagamentos.csv')
    
    if not os.path.exists(base_path):
        print(f"Error: Base data file not found at {base_path}")
        return pd.DataFrame()

    try:
        # Determine full date range from Autoencoder config
        start_date = datetime(2025, 1, 1)
        end_date = datetime(2025, 12, 31)
        
        if ae_config:
            if hasattr(ae_config, 'TRAIN_START_DATE'):
                start_date = parse_date(ae_config.TRAIN_START_DATE)
            if hasattr(ae_config, 'SCORE_END_DATE'):
                end_date = parse_date(ae_config.SCORE_END_DATE)
        
        # Load data
        cols = ['data_lancto', 'mont_mi']
        df = pd.read_csv(
            base_path,
            sep=';',
            decimal=',',
            usecols=lambda c: c in cols,
            low_memory=False,
            dtype={
                'data_lancto': 'string',
                'mont_mi': 'string'
            }
        )
        if len(df.columns) < 2:
             df = pd.read_csv(
                 base_path,
                 usecols=lambda c: c in cols,
                 low_memory=False,
                 dtype={
                     'data_lancto': 'string',
                     'mont_mi': 'string'
                 }
             )

        # Date Filter
        df['data_lancto'] = pd.to_datetime(df['data_lancto'], dayfirst=True, errors='coerce')
        df = df[(df['data_lancto'] >= start_date) & (df['data_lancto'] <= end_date)]

        # Value conversion and Log (robust to string dtype)
        if 'mont_mi' in df.columns:
            # Normalize numeric values from locale-formatted strings
            s = df['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
            df['mont_mi'] = pd.to_numeric(s, errors='coerce')

            # Create log_mont_mi: only positive amounts get log10, others set to 0
            df['log_mont_mi'] = np.where(df['mont_mi'] > 0, np.log10(df['mont_mi']), 0.0)

        return df

    except Exception as e:
        print(f"Error loading drift data: {e}")
        return pd.DataFrame()
