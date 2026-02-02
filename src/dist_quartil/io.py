"""
Módulo consolidado para Dist Quartil - Detecção de Anomalias por IQR.

Classes:
    - DataProcessor: Carrega e processa dados
    - QuartilAnalyzer: Analisa grupos usando método IQR
    - ResultsExporter: Exporta resultados padronizados

Estrutura consolidada:
    - Sem geração de plots/visualizações
    - Configurações de config.py
    - Output padronizado via AnomalyOutputStandardizer
"""

import pandas as pd
import numpy as np
import duckdb
import os
from typing import Tuple, List, Dict, Any

from src.utils.logger import setup_logger
from src.config import get_dist_quartil_config
from src.utils.output_standardizer import AnomalyOutputStandardizer

logger = setup_logger(__name__)


# ============================================================================
# DATA PROCESSOR
# ============================================================================

class DataProcessor:
    """Processa e filtra dados de pagamentos para análise de quartis."""
    
    def __init__(self) -> None:
        self.cfg = get_dist_quartil_config()
        logger.info("DataProcessor inicializado")
    
    def load_and_process_data(self) -> pd.DataFrame:
        """
        Carrega dados do CSV e aplica filtros.
        
        Returns:
            DataFrame processado e filtrado
        """
        logger.info(f"Carregando dados de {self.cfg.input_file}")
        
        # Read CSV with semicolon separator
        df = pd.read_csv(self.cfg.input_file, sep=';', dtype=str)
        
        # Drop 'Unnamed' columns
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        logger.info(f"{len(df)} registros carregados")
        
        # 1. Clean Amount (Brazilian format: 1.000,00 -> 1000.00)
        df[self.cfg.col_amount] = (
            df[self.cfg.col_amount]
            .astype(str)
            .str.replace('.', '', regex=False)
            .str.replace(',', '.', regex=False)
        )
        df[self.cfg.col_amount] = pd.to_numeric(df[self.cfg.col_amount], errors='coerce')
        
        # 2. Parse Dates
        df[self.cfg.col_date] = pd.to_datetime(
            df[self.cfg.col_date].astype(str).str.slice(0, 10),
            format='%d/%m/%Y',
            errors='coerce'
        )
        
        # 3. Transform Group (Truncate at second /)
        df[self.cfg.col_group] = df[self.cfg.col_group].fillna('AUTO')
        df[self.cfg.col_group] = df[self.cfg.col_group].apply(self._transform_group)
        
        # 4. Apply Filters
        df_filtered = self._apply_filters(df)
        
        logger.info(f"Após filtragem: {len(df_filtered)} registros")
        return df_filtered
    
    def _transform_group(self, x: str) -> str:
        """
        Transforma grupo truncando no segundo '/'.
        
        Args:
            x: Nome do grupo original
            
        Returns:
            Grupo transformado
        """
        x = str(x)
        parts = x.split('/')
        if len(parts) > 2:
            return '/'.join(parts[:2])
        return x
    
    def _apply_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica filtros de negócio aos dados.
        
        Args:
            df: DataFrame original
            
        Returns:
            DataFrame filtrado
        """
        # Estorno must be empty/null
        mask_estorno = df[self.cfg.col_estorno].isna() | (df[self.cfg.col_estorno] == '')
        
        # Group must not be 'AUTO' or in excluded list
        mask_group = (
            (df[self.cfg.col_group] != 'AUTO') & 
            (~df[self.cfg.col_group].isin(self.cfg.excluded_groups))
        )
        
        # Amount must be valid
        mask_amount = df[self.cfg.col_amount].notna()
        
        # Company must be target
        mask_company = df[self.cfg.col_emp] == self.cfg.target_company
        
        # Doc Type must be in manual list
        mask_doc = df[self.cfg.col_doc_tipo].isin(self.cfg.manual_doc_types)
        
        # Date Range
        date_start = pd.to_datetime(self.cfg.date_start, format='%d/%m/%Y')
        date_end = pd.to_datetime(self.cfg.date_end, format='%d/%m/%Y')
        mask_date = (df[self.cfg.col_date] >= date_start) & (df[self.cfg.col_date] <= date_end)
        
        # Combine all masks
        combined_mask = (
            mask_estorno & mask_group & mask_amount & 
            mask_company & mask_doc & mask_date
        )
        
        return df[combined_mask].copy()


# ============================================================================
# QUARTIL ANALYZER
# ============================================================================

class QuartilAnalyzer:
    """Analisa grupos de pagamentos usando método IQR para detectar anomalias."""
    
    def __init__(self) -> None:
        self.cfg = get_dist_quartil_config()
        logger.info("QuartilAnalyzer inicializado")
    
    def analyze_groups(self, df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        """
        Analisa cada grupo usando IQR para detectar anomalias.
        
        Args:
            df: DataFrame com dados de pagamentos
            
        Returns:
            Tupla (resultados, anomalias_df)
            - resultados: Lista de dicts com estatísticas por grupo
            - anomalias_df: DataFrame com todas as anomalias detectadas
        """
        results = []
        anomalies = []
        
        grouped = df.groupby(self.cfg.col_group)
        logger.info(f"Analisando {len(grouped)} grupos")
        
        for name, group in grouped:
            if len(group) <= self.cfg.min_records_per_group:
                logger.debug(f"Grupo {name} ignorado (apenas {len(group)} registros)")
                continue
            
            # Calculate IQR statistics
            values = group[self.cfg.col_amount].to_numpy()  # type: ignore
            q1 = np.percentile(values, 25)  # type: ignore
            q3 = np.percentile(values, 75)  # type: ignore
            iqr = q3 - q1
            
            lower_bound = q1 - (self.cfg.iqr_multiplier_lower * iqr)
            upper_bound = q3 + (self.cfg.iqr_multiplier_upper * iqr)
            
            # Identify anomalies
            group_anomalies = group[
                (group[self.cfg.col_amount] < lower_bound) | 
                (group[self.cfg.col_amount] > upper_bound)
            ].copy()
            
            if not group_anomalies.empty:
                # Add IQR metadata to anomalies
                group_anomalies['iqr'] = iqr
                group_anomalies['q1'] = q1
                group_anomalies['q3'] = q3
                group_anomalies['lower_bound'] = lower_bound
                group_anomalies['upper_bound'] = upper_bound
                anomalies.append(group_anomalies)
            
            # Store group statistics
            results.append({
                'group': name,
                'count': len(group),
                'q1': q1,
                'q3': q3,
                'iqr': iqr,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'anomalies_count': len(group_anomalies),
            })
        
        # Concatenate all anomalies
        if anomalies:
            all_anomalies = pd.concat(anomalies, ignore_index=True)
        else:
            all_anomalies = pd.DataFrame()
        
        logger.info(
            f"Análise completa: {len(all_anomalies)} anomalias em "
            f"{len(results)} grupos válidos"
        )
        return results, all_anomalies


# ============================================================================
# RESULTS EXPORTER
# ============================================================================

class ResultsExporter:
    """Exporta resultados de anomalias em formato padronizado."""
    
    def __init__(self) -> None:
        self.cfg = get_dist_quartil_config()
        logger.info("ResultsExporter inicializado")
    
    def export_results(self, anomalies_df: pd.DataFrame) -> None:
        """
        Exporta anomalias para CSV e DuckDB.
        
        Args:
            anomalies_df: DataFrame com anomalias detectadas
        """
        if anomalies_df.empty:
            logger.warning("Nenhuma anomalia para exportar")
            return
        
        # Create output directory
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        
        csv_path = self.cfg.output_dir / 'dq_pagamentos_anomalias.csv'
        duckdb_path = self.cfg.output_dir / 'dq_pagamentos_anomalias.duckdb'
        
        logger.info(f"Exportando {len(anomalies_df)} anomalias")
        
        # Apply exceptional cases filter
        export_df = self._apply_exceptions(anomalies_df)
        
        # Standardize output format
        export_df = AnomalyOutputStandardizer.standardize_output(export_df, 'dist_quartil')
        
        # Export to CSV
        AnomalyOutputStandardizer.export_standardized(export_df, str(csv_path), format='csv')
        logger.info(f"CSV exportado: {csv_path}")
        
        # Export to DuckDB
        self._export_to_duckdb(export_df, duckdb_path)
        logger.info(f"DuckDB exportado: {duckdb_path}")
        
        logger.info("Exportação concluída")
    
    def _apply_exceptions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove casos excepcionais da saída.
        
        Args:
            df: DataFrame com anomalias
            
        Returns:
            DataFrame filtrado
        """
        if not self.cfg.exceptional_cases:
            return df
        
        logger.info(f"Aplicando {len(self.cfg.exceptional_cases)} regras de exceção")
        
        export_df = df.copy()
        
        # Convert dates to string format for comparison
        if pd.api.types.is_datetime64_any_dtype(export_df['data_lancto']):
            temp_date_col: pd.Series = export_df['data_lancto'].dt.strftime('%d/%m/%Y') # type: ignore
        else:
            date_series = pd.to_datetime(
                export_df['data_lancto'], 
                dayfirst=True, 
                errors='coerce'
            )
            temp_date_col = date_series.dt.strftime('%d/%m/%Y')
        
        # Apply each exception rule
        for lotacao, data in self.cfg.exceptional_cases:
            mask = (export_df['nome_lotacao'] == lotacao) & (temp_date_col == data)
            n_removed = mask.sum()
            if n_removed > 0:
                logger.info(f"Removidos {n_removed} registros: {lotacao} em {data}")
                export_df = export_df[~mask]
                temp_date_col = temp_date_col[~mask]  # type: ignore
        
        return export_df
    
    def _export_to_duckdb(self, df: pd.DataFrame, duckdb_path: Any) -> None:
        """
        Exporta DataFrame para DuckDB.
        
        Args:
            df: DataFrame para exportar
            duckdb_path: Caminho do arquivo DuckDB
        """
        # Remove existing file
        if os.path.exists(duckdb_path):
            os.remove(duckdb_path)
        
        con = duckdb.connect(str(duckdb_path))
        try:
            con.execute("CREATE TABLE anomalies AS SELECT * FROM df")
        except Exception as e:
            logger.error(f"Erro ao exportar para DuckDB: {e}")
            raise
        finally:
            con.close()
