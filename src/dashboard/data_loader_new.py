"""
Data Loader para Dashboard com Cache, Logger e Type Hints.

Carrega dados de forma eficiente com cache e logging centralizado.
"""

from typing import Optional, Dict, Tuple
from datetime import datetime
from pathlib import Path
import os
import sys

import pandas as pd
import numpy as np

from src.utils.logger import setup_logger
from src.utils.cache import cache_dataframe
from src.config import DASHBOARD_CFG

# Logger
logger = setup_logger(__name__)

# Cache global
_DATA_CACHE: Optional[pd.DataFrame] = None
_BASE_DATA_CACHE: Optional[pd.DataFrame] = None


def parse_date(date_str: str) -> Optional[datetime]:
    """
    Fazer parse de data no formato DD/MM/YYYY.
    
    Args:
        date_str: String de data
    
    Returns:
        datetime ou None se falhar
    """
    try:
        return datetime.strptime(date_str, '%d/%m/%Y')
    except (ValueError, TypeError, AttributeError) as e:
        logger.warning(f"Erro ao fazer parse de data '{date_str}': {e}")
        return None


def get_dynamic_date_range() -> Tuple[datetime, datetime]:
    """
    Calcular intervalo de datas baseado em configurações dos modelos.
    
    Início: Mínimo dos SCORE_START_DATEs
    Fim: Máximo dos SCORE_END_DATEs
    
    Returns:
        Tupla (data_inicio, data_fim)
    """
    from src.config import (
        AUTOENCODER_CFG, ISO_FOREST_CFG, TCN_CFG, DIST_QUARTIL_CFG
    )
    
    start_dates: list[Optional[datetime]] = []
    end_dates: list[Optional[datetime]] = []
    
    # Autoencoder
    start_dates.append(parse_date(AUTOENCODER_CFG.score_start_date))
    end_dates.append(parse_date(AUTOENCODER_CFG.score_end_date))
    
    # Isolation Forest
    start_dates.append(parse_date(ISO_FOREST_CFG.score_start_date))
    end_dates.append(parse_date(ISO_FOREST_CFG.score_end_date))
    
    # TCN
    start_dates.append(parse_date(TCN_CFG.score_start_date))
    end_dates.append(parse_date(TCN_CFG.score_end_date))
    
    # Distribution Quartil
    start_dates.append(parse_date(DIST_QUARTIL_CFG.date_start))
    end_dates.append(parse_date(DIST_QUARTIL_CFG.date_end))
    
    # Filtrar None
    valid_starts = [d for d in start_dates if d is not None]
    valid_ends = [d for d in end_dates if d is not None]
    
    # Defaults
    final_start = min(valid_starts) if valid_starts else datetime(2025, 1, 1)
    final_end = max(valid_ends) if valid_ends else datetime(2025, 12, 31)
    
    logger.info(f"Intervalo de datas dinâmico: {final_start.date()} a {final_end.date()}")
    return final_start, final_end


@cache_dataframe(ttl_seconds=600)  # Cache de 10 minutos
def load_data(force_reload: bool = False) -> pd.DataFrame:
    """
    Carregar dados do ensemble do CSV.
    
    Com cache automático (10 min TTL).
    
    Args:
        force_reload: Forçar recarga sem usar cache
    
    Returns:
        DataFrame com dados do ensemble
    """
    global _DATA_CACHE
    
    # Usar cache se disponível
    if _DATA_CACHE is not None and not force_reload:
        logger.debug("Usando dados em cache")
        return _DATA_CACHE
    
    data_path = DASHBOARD_CFG.ensemble_csv
    if data_path is None:
        logger.error("Caminho de dados não configurado")
        return pd.DataFrame()
    
    if not data_path.exists():
        logger.error(f"Arquivo de dados não encontrado: {data_path}")
        return pd.DataFrame()
    
    try:
        logger.info(f"Carregando dados: {data_path}")
        
        # Tentar CSV com separador e decimal customizados
        df = pd.read_csv(str(data_path), sep=';', decimal=',')
        
        # Se falhar, tentar padrão
        if len(df.columns) < 2:
            df = pd.read_csv(str(data_path))
        
        # Converter coluna de data
        date_col = DASHBOARD_CFG.date_col
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(
                df[date_col],
                dayfirst=True,
                errors='coerce'
            )
            logger.debug(f"Coluna '{date_col}' convertida para datetime")
        
        # Converter coluna de valor
        value_col = DASHBOARD_CFG.value_col
        if value_col in df.columns:
            # Se objeto, converter string com decimal brasileiro
            if df[value_col].dtype == 'object':
                df[value_col] = (
                    df[value_col]
                    .astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                    .astype(float)
                )
            
            # Escala logarítmica
            log_col = DASHBOARD_CFG.log_value_col
            df[log_col] = np.log10(df[value_col].replace(0, np.nan)).fillna(0)
            logger.debug(f"Coluna logarítmica '{log_col}' criada")
        
        _DATA_CACHE = df
        logger.info(f"Dados carregados: {len(df)} linhas, {len(df.columns)} colunas")
        return df
        
    except Exception as e:
        logger.error(f"Erro ao carregar dados: {e}", exc_info=True)
        return pd.DataFrame()


@cache_dataframe(ttl_seconds=600)
def load_base_data(force_reload: bool = False) -> pd.DataFrame:
    """
    Carregar dados base de pagamentos para cálculo de total de registros.
    
    Filtros:
    - Intervalo de datas: Dinâmico baseado em configs
    - Estorno: Vazio/Nulo
    
    Args:
        force_reload: Forçar recarga sem usar cache
    
    Returns:
        DataFrame com dados base
    """
    global _BASE_DATA_CACHE
    
    if _BASE_DATA_CACHE is not None and not force_reload:
        logger.debug("Usando dados base em cache")
        return _BASE_DATA_CACHE
    
    base_path = Path(os.getcwd()) / 'input' / 'basepagamentos.csv'
    
    if not base_path.exists():
        logger.error(f"Arquivo de dados base não encontrado: {base_path}")
        return pd.DataFrame()
    
    try:
        logger.info(f"Carregando dados base: {base_path}")
        
        # Carregar apenas colunas necessárias
        cols = ['data_lancto', 'estorno', 'mont_mi']
        df = pd.read_csv(
            str(base_path),
            sep=';',
            decimal=',',
            usecols=lambda c: c in cols
        )
        
        # Fallback se parsing com separador customizado falhar
        if len(df.columns) < 2:
            df = pd.read_csv(str(base_path), usecols=lambda c: c in cols)
        
        # Converter data
        df['data_lancto'] = pd.to_datetime(
            df['data_lancto'],
            dayfirst=True,
            errors='coerce'
        )
        
        # Filtrar por intervalo de datas dinâmico
        start_date, end_date = get_dynamic_date_range()
        df = df[
            (df['data_lancto'] >= start_date) & 
            (df['data_lancto'] <= end_date)
        ]
        
        # Filtrar estorno (manter onde estorno é nulo ou vazio)
        if 'estorno' in df.columns:
            df = df[
                df['estorno'].isna() | 
                (df['estorno'].astype(str).str.strip() == '')
            ]
        
        # Converter valor
        if 'mont_mi' in df.columns:
            if df['mont_mi'].dtype == 'object':
                df['mont_mi'] = (
                    df['mont_mi']
                    .astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                    .astype(float)
                )
        
        _BASE_DATA_CACHE = df
        logger.info(f"Dados base carregados: {len(df)} linhas")
        return df
        
    except Exception as e:
        logger.error(f"Erro ao carregar dados base: {e}", exc_info=True)
        return pd.DataFrame()


def get_summary_stats(df: pd.DataFrame) -> Dict[str, any]:
    """
    Obter estatísticas resumidas dos dados.
    
    Args:
        df: DataFrame com dados
    
    Returns:
        Dicionário com estatísticas
    """
    logger.debug("Calculando estatísticas")
    
    value_col = DASHBOARD_CFG.value_col
    score_col = DASHBOARD_CFG.score_col
    
    stats: Dict[str, any] = {
        'total_records': len(df),
        'date_range': None,
        'total_value': 0.0,
        'anomalies': 0,
        'anomaly_rate': 0.0,
    }
    
    if not df.empty:
        date_col = DASHBOARD_CFG.date_col
        if date_col in df.columns:
            stats['date_range'] = (
                df[date_col].min(),
                df[date_col].max()
            )
        
        if value_col in df.columns:
            stats['total_value'] = float(df[value_col].sum())
        
        if score_col in df.columns and 'anomaly' in df.columns:
            anomalies = (df['anomaly'] == 1).sum()
            stats['anomalies'] = int(anomalies)
            stats['anomaly_rate'] = float(
                anomalies / len(df) * 100 if len(df) > 0 else 0
            )
    
    logger.debug(f"Estatísticas calculadas: {stats}")
    return stats


def clear_cache() -> None:
    """Limpar cache de dados."""
    global _DATA_CACHE, _BASE_DATA_CACHE
    _DATA_CACHE = None
    _BASE_DATA_CACHE = None
    logger.info("Cache de dados limpo")
