"""
Módulo consolidado para Ensemble - Agregação de Anomalias.

Classes:
    - AnomalyAggregator: Carrega e agrega resultados dos modelos
    - ResultsExporter: Exporta resultados padronizados

Estrutura consolidada:
    - Agregação ponderada de anomalias dos 4 modelos
    - Configurações de config.py
    - Output padronizado via AnomalyOutputStandardizer
"""

import pandas as pd
import duckdb
import os
from typing import Dict, List, Any, Set

from src.utils.logger import setup_logger
from src.config import get_ensemble_config
from src.utils.output_standardizer import AnomalyOutputStandardizer

logger = setup_logger(__name__)


# ============================================================================
# ANOMALY AGGREGATOR
# ============================================================================

class AnomalyAggregator:
    """Carrega e agrega resultados de anomalias dos modelos individuais."""
    
    def __init__(self) -> None:
        """Inicializar agregador com configurações."""
        self.cfg = get_ensemble_config()
        self.df_ae: pd.DataFrame = pd.DataFrame()
        self.df_tcn: pd.DataFrame = pd.DataFrame()
        self.df_dq: pd.DataFrame = pd.DataFrame()
        self.df_iso: pd.DataFrame = pd.DataFrame()
        self.df_sarima: pd.DataFrame = pd.DataFrame()
        logger.info("AnomalyAggregator inicializado")
    
    def load_data(self) -> None:
        """Carrega resultados de anomalias de todos os modelos."""
        logger.info("Carregando resultados dos modelos individuais...")
        
        # Load Autoencoder results
        ae_path = self.cfg.autoencoder_results
        if os.path.exists(ae_path):
            self.df_ae = pd.read_csv(ae_path, sep=';', decimal=',')
            logger.info(f"✓ Autoencoder: {len(self.df_ae)} registros")
        else:
            logger.warning(f"✗ Autoencoder não encontrado: {ae_path}")
            self.df_ae = pd.DataFrame(columns=['id'])
        
        # Load Dist Quartil results
        dq_path = self.cfg.dist_quartil_results
        if os.path.exists(dq_path):
            self.df_dq = pd.read_csv(dq_path, sep=';', decimal=',')
            logger.info(f"✓ Dist Quartil: {len(self.df_dq)} registros")
        else:
            logger.warning(f"✗ Dist Quartil não encontrado: {dq_path}")
            self.df_dq = pd.DataFrame(columns=['id'])
        
        # Load Iso Forest results
        iso_path = self.cfg.iso_forest_results
        if os.path.exists(iso_path):
            self.df_iso = pd.read_csv(iso_path, sep=';', decimal=',')
            logger.info(f"✓ Iso Forest: {len(self.df_iso)} registros")
        else:
            logger.warning(f"✗ Iso Forest não encontrado: {iso_path}")
            self.df_iso = pd.DataFrame(columns=['id'])
        
        # Load TCN Autoencoder results
        tcn_path = self.cfg.tcn_autoencoder_results
        if os.path.exists(tcn_path):
            self.df_tcn = pd.read_csv(tcn_path, sep=';', decimal=',')
            # Filter for anomalies only (since we now export all for dashboard)
            if 'anomaly_label' in self.df_tcn.columns:
                self.df_tcn = self.df_tcn[self.df_tcn['anomaly_label'] == 1]
            logger.info(f"✓ TCN Autoencoder: {len(self.df_tcn)} registros (Anomalias)")
        else:
            logger.warning(f"✗ TCN Autoencoder não encontrado: {tcn_path}")
            self.df_tcn = pd.DataFrame(columns=['id'])
        
        # Load SARIMA results
        from src.config import get_sarima_config
        sarima_cfg = get_sarima_config()
        sarima_path = sarima_cfg.output_score_csv
        if os.path.exists(sarima_path):
            self.df_sarima = pd.read_csv(sarima_path, sep=';', decimal=',')
            # Filter for anomalies only (nivel_anomalia == 'anomalia')
            if 'nivel_anomalia' in self.df_sarima.columns:
                self.df_sarima = self.df_sarima[self.df_sarima['nivel_anomalia'] == 'anomalia']
            logger.info(f"✓ SARIMA Forecast: {len(self.df_sarima)} registros (Anomalias)")
        else:
            logger.warning(f"✗ SARIMA Forecast não encontrado: {sarima_path}")
            self.df_sarima = pd.DataFrame(columns=['id'])
    
    def aggregate(self) -> pd.DataFrame:
        """
        Agrega anomalias de todos os modelos usando pesos.
        
        Returns:
            DataFrame com anomalias agregadas
        """
        logger.info("Agregando anomalias com pesos ponderados...")
        
        # Get all unique IDs
        all_ids: Set[Any] = set()
        for df in [self.df_ae, self.df_dq, self.df_iso, self.df_tcn, self.df_sarima]:
            if not df.empty and 'id' in df.columns:
                # Convert id to int to avoid float duplicates
                all_ids.update(df['id'].dropna().astype(int).unique())
        
        logger.info(f"Total de IDs únicos: {len(all_ids)}")
        
        results: List[Dict[str, Any]] = []
        weights = self.cfg.get_weights()
        
        for uid in all_ids:
            score: float = 0.0
            detected_by: List[str] = []
            base_record: Dict[str, Any] = {}
            
            # Convert uid to int for comparison
            uid_int = int(uid) if isinstance(uid, float) else uid
            
            # Check Autoencoder (prefer AE as it has most data)
            if not self.df_ae.empty:
                ae_records = self.df_ae[self.df_ae['id'].astype(int) == uid_int]
                if len(ae_records) > 0:
                    score += weights['ae']
                    detected_by.append('Autoencoder')
                    base_record = ae_records.iloc[0].to_dict()
            
            # Check TCN Autoencoder (use ONLY for scores/anomaly detection, not data merge)
            if not self.df_tcn.empty:
                tcn_records = self.df_tcn[self.df_tcn['id'].astype(int) == uid_int]
                if len(tcn_records) > 0:
                    score += weights['tcn']
                    detected_by.append('TCN_Autoencoder')
                    if not base_record:
                        base_record = tcn_records.iloc[0].to_dict()
                    else:
                        # ONLY merge anomaly detection scores, NOT mont_mi or other monetary values
                        tcn_data = tcn_records.iloc[0].to_dict()
                        score_cols = [col for col in tcn_data.keys() if 'score' in col.lower() or 'error' in col.lower()]
                        for col in score_cols:
                            if col not in base_record and not pd.isna(tcn_data.get(col)):
                                base_record[col] = tcn_data[col]
            
            # Check Dist Quartil (use ONLY for scores/anomaly detection, not data merge)
            if not self.df_dq.empty:
                dq_records = self.df_dq[self.df_dq['id'].astype(int) == uid_int]
                if len(dq_records) > 0:
                    score += weights['dq']
                    detected_by.append('DistQuartil')
                    if not base_record:
                        base_record = dq_records.iloc[0].to_dict()
                    else:
                        # ONLY merge anomaly detection scores, NOT mont_mi or other monetary values
                        dq_data = dq_records.iloc[0].to_dict()
                        score_cols = [col for col in dq_data.keys() if 'score' in col.lower() or 'bound' in col.lower() or 'quartil' in col.lower()]
                        for col in score_cols:
                            if col not in base_record and not pd.isna(dq_data.get(col)):
                                base_record[col] = dq_data[col]
            
            # Check Iso Forest (use ONLY for scores/anomaly detection, not data merge)
            if not self.df_iso.empty:
                iso_records = self.df_iso[self.df_iso['id'].astype(int) == uid_int]
                if len(iso_records) > 0:
                    score += weights['iso']
                    detected_by.append('IsoForest')
                    if not base_record:
                        base_record = iso_records.iloc[0].to_dict()
                    else:
                        # ONLY merge anomaly detection scores, NOT mont_mi or other monetary values
                        iso_data = iso_records.iloc[0].to_dict()
                        score_cols = [col for col in iso_data.keys() if 'score' in col.lower()]
                        for col in score_cols:
                            if col not in base_record and not pd.isna(iso_data.get(col)):
                                base_record[col] = iso_data[col]
            
            # Check SARIMA (use ONLY for scores/anomaly detection, not data merge)
            if not self.df_sarima.empty:
                sarima_records = self.df_sarima[self.df_sarima['id'].astype(int) == uid_int]
                if len(sarima_records) > 0:
                    score += weights['sarima']
                    detected_by.append('SARIMA')
                    if not base_record:
                        base_record = sarima_records.iloc[0].to_dict()
                    else:
                        # ONLY merge anomaly detection scores, NOT mont_mi or other monetary values
                        sarima_data = sarima_records.iloc[0].to_dict()
                        score_cols = [col for col in sarima_data.keys() if 'score' in col.lower() or 'anomalia' in col.lower() or 'nivel' in col.lower()]
                        for col in score_cols:
                            if col not in base_record and not pd.isna(sarima_data.get(col)):
                                base_record[col] = sarima_data[col]
            
            # Create result record
            if base_record:
                record = base_record.copy()
            else:
                record = {'id': uid_int}
            
            # Ensure id is int
            record['id'] = uid_int
            
            record['ensemble_score'] = score
            record['detected_by'] = ", ".join(detected_by)
            record['model_count'] = len(detected_by)
            
            results.append(record)
        
        ensemble_df = pd.DataFrame(results)
        logger.info(f"Ensemble DataFrame criado: {len(ensemble_df)} anomalias")
        
        return ensemble_df


# ============================================================================
# RESULTS EXPORTER
# ============================================================================

class ResultsExporter:
    """Exporta resultados de anomalias em formato padronizado."""
    
    def __init__(self) -> None:
        """Inicializar exportador."""
        self.cfg = get_ensemble_config()
        logger.info("ResultsExporter inicializado")
    
    def export_results(self, df: pd.DataFrame) -> None:
        """
        Exporta anomalias para CSV e DuckDB.
        
        Args:
            df: DataFrame com anomalias agregadas
        """
        if df.empty:
            logger.warning("DataFrame vazio! Nenhuma anomalia para exportar.")
            return
        
        logger.info(f"Exportando {len(df)} anomalias do ensemble...")
        
        # Standardize output format
        export_df = AnomalyOutputStandardizer.standardize_output(df, 'ensemble')
        
        # Export to CSV
        csv_path = self.cfg.ensemble_csv
        AnomalyOutputStandardizer.export_standardized(export_df, csv_path, format='csv')
        logger.info(f"✓ CSV exportado: {csv_path}")
        
        # Export to DuckDB
        duckdb_path = self.cfg.ensemble_db
        self._export_to_duckdb(export_df, duckdb_path)
        logger.info(f"✓ DuckDB exportado: {duckdb_path}")
        
        logger.info("Exportação concluída")
    
    def _export_to_duckdb(self, df: pd.DataFrame, duckdb_path: str) -> None:
        """
        Exporta DataFrame para DuckDB.
        
        Args:
            df: DataFrame para exportar
            duckdb_path: Caminho do arquivo DuckDB
        """
        # Remove existing file
        if os.path.exists(duckdb_path):
            os.remove(duckdb_path)
        
        con = duckdb.connect(duckdb_path)
        try:
            con.register('df', df)
            con.execute("CREATE TABLE ensemble_anomalies AS SELECT * FROM df")
            logger.debug(f"Exportado para DuckDB: {duckdb_path}")
        except Exception as e:
            logger.error(f"Erro ao exportar para DuckDB: {e}", exc_info=True)
            raise
        finally:
            con.close()
