"""
Módulo consolidado para Isolation Forest - Detecção de Anomalias.

Classes:
    - DataProcessor: Carrega, processa dados e gera features
    - AnomalyDetector: Treina e executa modelo Isolation Forest
    - ResultsExporter: Exporta resultados padronizados

Estrutura consolidada:
    - Sem geração de plots/visualizações
    - Configurações de config.py
    - Output padronizado via AnomalyOutputStandardizer
"""

from typing import Tuple, List, Optional, Any
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.utils.logger import setup_logger
from src.utils.cache import cache_dataframe
from src.config import get_iso_forest_config
from src.utils.output_standardizer import AnomalyOutputStandardizer

logger = setup_logger(__name__)


# ============================================================================
# DATA PROCESSOR
# ============================================================================

class DataProcessor:
    """Processa dados de pagamentos e gera features para Isolation Forest."""
    
    def __init__(self) -> None:
        """Inicializar processador de dados."""
        self.cfg = get_iso_forest_config()
        self.conn = duckdb.connect(':memory:')
        logger.info("DataProcessor inicializado")

    @cache_dataframe(ttl_seconds=600)
    def load_and_process(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Carregar e processar dados do CSV.
        
        Args:
            start_date: Data inicial (formato: DD/MM/YYYY)
            end_date: Data final (formato: DD/MM/YYYY)
            
        Returns:
            DataFrame processado com features
        """
        logger.info(f"Carregando dados: {start_date} a {end_date}")
        
        # 1. Load CSV into DuckDB
        self.conn.execute(f"""
            CREATE OR REPLACE TABLE raw_data AS 
            SELECT * FROM read_csv(
                '{str(self.cfg.input_file)}',
                sep=';',
                all_varchar=true,
                auto_detect=true
            );
        """)

        # 2. Clean and Filter
        query = f"""
            CREATE OR REPLACE TABLE processed_data AS 
            SELECT 
                id,
                no_doc,
                CASE 
                    WHEN nome_lotacao IS NULL OR nome_lotacao = '' THEN 'AUTO'
                    WHEN len(string_split(nome_lotacao, '/')) > 2 THEN 
                        list_extract(string_split(nome_lotacao, '/'), 1) || '/' || list_extract(string_split(nome_lotacao, '/'), 2)
                    ELSE nome_lotacao 
                END as nome_lotacao,
                "user",
                destino,
                COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE as data_lancto,
                emp,
                CAST(REPLACE(REPLACE(mont_mi, '.', ''), ',', '.') AS DECIMAL(18,2)) as mont_mi,
                doc_tipo
            FROM raw_data
            WHERE (estorno IS NULL OR estorno = '')
              AND emp = '{self.cfg.target_company}'
              AND COALESCE(try_strptime(data_lancto, '%d/%m/%Y %H:%M'), try_strptime(data_lancto, '%d/%m/%Y'))::DATE BETWEEN strptime('{start_date}', '%d/%m/%Y')::DATE AND strptime('{end_date}', '%d/%m/%Y')::DATE;
        """
        self.conn.execute(query)
        
        # Apply Exceptions
        if self.cfg.exceptional_cases:
            logger.info(f"Aplicando {len(self.cfg.exceptional_cases)} regras de exceção")
            for lotacao, data in self.cfg.exceptional_cases:
                self.conn.execute(f"""
                    DELETE FROM processed_data 
                    WHERE nome_lotacao = '{lotacao}' 
                      AND data_lancto = strptime('{data}', '%d/%m/%Y')::DATE
                """)
        
        count = self.conn.execute("SELECT COUNT(*) FROM processed_data").fetchone()[0]
        logger.info(f"Dados processados: {count} registros")
        
        return self.generate_features()

    def generate_features(self) -> pd.DataFrame:
        """
        Gerar features de engenharia para o modelo.
        
        Returns:
            DataFrame com features calculadas
        """
        logger.info("Gerando features...")
        
        query = """
            CREATE OR REPLACE TABLE features AS
            WITH ordered_payments AS (
                SELECT 
                    *,
                    DAY(data_lancto) as day_of_month,
                    LAG(data_lancto, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_date,
                    LAG(data_lancto, 2) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as penultimate_date,
                    LAG(mont_mi, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_amount,
                    ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as payment_rank
                FROM processed_data
            ),
            calculated_diffs AS (
                SELECT 
                    *,
                    (data_lancto - last_date) as days_since_last,
                    (data_lancto - penultimate_date) as days_since_penultimate,
                    AVG(mont_mi) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as rolling_avg_amount,
                    STDDEV(mont_mi) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as rolling_std_amount,
                    AVG(day_of_month) OVER (PARTITION BY nome_lotacao, destino) as avg_day_of_month
                FROM ordered_payments
            )
            SELECT
                id, no_doc, nome_lotacao, "user", destino, data_lancto, mont_mi, doc_tipo, emp,
                COALESCE(days_since_last, -1) as days_since_last_payment,
                COALESCE(days_since_penultimate, -1) as days_since_penultimate_payment,
                ABS(day_of_month - avg_day_of_month) as day_of_month_regularity,
                ABS(COALESCE(days_since_last, 30) - 30) as deviation_from_monthly,
                ABS(COALESCE(days_since_last, 7) - 7) as deviation_from_weekly,
                CASE 
                    WHEN rolling_std_amount IS NULL OR rolling_std_amount = 0 THEN 0 
                    ELSE (mont_mi - rolling_avg_amount) / rolling_std_amount 
                END as amount_z_score,
                CASE 
                    WHEN last_amount IS NULL OR last_amount = 0 THEN 1.0 
                    ELSE mont_mi / last_amount 
                END as ratio_to_last_amount,
                CASE 
                    WHEN rolling_avg_amount IS NULL OR rolling_avg_amount = 0 THEN 0
                    ELSE rolling_std_amount / rolling_avg_amount 
                END as coefficient_of_variation_amount,
                CASE WHEN payment_rank = 1 THEN 1 ELSE 0 END as is_new_destination,
                payment_rank as total_payments_to_dest_so_far,
                CASE 
                    WHEN mont_mi > 0 THEN LN(mont_mi) 
                    ELSE 0 
                END as log_mont_mi
            FROM calculated_diffs;
        """
        self.conn.execute(query)
        
        # Convert to Pandas
        df = self.conn.execute("SELECT * FROM features").fetchdf()
        logger.info(f"Features geradas: {df.shape[0]} linhas, {df.shape[1]} colunas")
        
        # Handle NaNs
        num_cols = df.select_dtypes(include=['number']).columns
        df[num_cols] = df[num_cols].fillna(0)
        
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        df[cat_cols] = df[cat_cols].fillna('MISSING')
        
        return df

    def get_training_data(self) -> pd.DataFrame:
        """Obter dados de treino."""
        logger.info(f"Carregando dados de treino: {self.cfg.train_start_date} a {self.cfg.train_end_date}")
        return self.load_and_process(self.cfg.train_start_date, self.cfg.train_end_date)

    def get_scoring_data(self) -> pd.DataFrame:
        """
        Obter dados de score com histórico completo para features.
        
        Returns:
            DataFrame filtrado para período de score
        """
        logger.info(f"Carregando dados de score: {self.cfg.score_start_date} a {self.cfg.score_end_date}")
        logger.info("Carregando histórico completo para engenharia de features...")
        
        # Load full history for proper feature calculation
        df_full = self.load_and_process(self.cfg.train_start_date, self.cfg.score_end_date)
        
        # Filter for scoring period
        start_dt = pd.to_datetime(self.cfg.score_start_date, format='%d/%m/%Y')
        end_dt = pd.to_datetime(self.cfg.score_end_date, format='%d/%m/%Y')
        
        df_score = df_full[(df_full['data_lancto'] >= start_dt) & (df_full['data_lancto'] <= end_dt)].copy()
        logger.info(f"Filtrados {len(df_score)} registros para período de score")
        
        return df_score


# ============================================================================
# ANOMALY DETECTOR
# ============================================================================

class AnomalyDetector:
    """Detector de anomalias usando Isolation Forest."""
    
    def __init__(self) -> None:
        """Inicializar detector de anomalias."""
        self.cfg = get_iso_forest_config()
        self.model: Optional[Pipeline] = None
        self.pipeline: Optional[Pipeline] = None
        self.model_path = Path('src') / 'iso_forest' / 'model' / 'iso_forest_model.pkl'
        logger.info(f"AnomalyDetector inicializado")

    def _build_pipeline(self, categorical_features: List[str], numerical_features: List[str]) -> Pipeline:
        """
        Construir pipeline de pré-processamento e modelo.
        
        Args:
            categorical_features: Lista de features categóricas
            numerical_features: Lista de features numéricas
            
        Returns:
            Pipeline completo
        """
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])

        return Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', IsolationForest(**self.cfg.get_model_params()))
        ])

    def train(self, df: pd.DataFrame) -> None:
        """
        Treinar modelo Isolation Forest.
        
        Args:
            df: DataFrame com dados de treino
        """
        logger.info(f"Treinando Isolation Forest com {len(df)} registros")
        
        # Define features
        exclude_cols = ['id', 'no_doc', 'user', 'destino', 'data_lancto', 'emp', 'mont_mi']
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        numerical_features = df[feature_cols].select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = df[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
        
        logger.info(f"Features numéricas: {len(numerical_features)}, categóricas: {len(categorical_features)}")
        
        self.pipeline = self._build_pipeline(categorical_features, numerical_features)
        self.pipeline.fit(df)
        
        # Save model
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, str(self.model_path))
        logger.info(f"Modelo salvo em {self.model_path}")

    def predict(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Predizer anomalias em novos dados.
        
        Args:
            df: DataFrame com dados para predição
            
        Returns:
            Tupla (anomalias, todos_resultados)
        """
        logger.info(f"Predizendo anomalias em {len(df)} registros")
        
        if self.pipeline is None:
            if self.model_path.exists():
                logger.info(f"Carregando modelo de {self.model_path}")
                self.pipeline = joblib.load(str(self.model_path))
            else:
                raise Exception("Modelo não treinado ou não encontrado")
        
        # Predict: -1 for outliers, 1 for inliers
        predictions = self.pipeline.predict(df)
        
        # Anomaly score: lower is more anomalous
        scores = self.pipeline.decision_function(df)
        
        # Add results to DataFrame
        results = df.copy()
        results['anomaly_label'] = predictions
        results['anomaly_score'] = scores
        
        # Filter anomalies
        anomalies = results[results['anomaly_label'] == -1].copy()
        anomalies.sort_values(by='anomaly_score', ascending=True, inplace=True)
        
        logger.info(f"Detectadas {len(anomalies)} anomalias ({len(anomalies)/len(df)*100:.2f}%)")
        return anomalies, results


# ============================================================================
# RESULTS EXPORTER
# ============================================================================

class ResultsExporter:
    """Exporta resultados de anomalias em formato padronizado."""
    
    def __init__(self) -> None:
        """Inicializar exportador."""
        self.cfg = get_iso_forest_config()
        logger.info("ResultsExporter inicializado")
    
    def export_results(self, anomalies_df: pd.DataFrame) -> None:
        """
        Exportar anomalias para CSV e DuckDB.
        
        Args:
            anomalies_df: DataFrame com anomalias detectadas
        """
        if anomalies_df.empty:
            logger.warning("Nenhuma anomalia para exportar")
            return
        
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        
        csv_path = self.cfg.output_csv
        duckdb_path = self.cfg.output_duckdb
        
        logger.info(f"Exportando {len(anomalies_df)} anomalias")
        
        # Standardize output
        export_df = AnomalyOutputStandardizer.standardize_output(anomalies_df, 'iso_forest')
        
        # Export to CSV
        AnomalyOutputStandardizer.export_standardized(export_df, csv_path, format='csv')
        logger.info(f"CSV exportado: {csv_path}")
        
        # Export to DuckDB
        self._export_to_duckdb(export_df, duckdb_path)
        logger.info(f"DuckDB exportado: {duckdb_path}")
        
        logger.info("Exportação concluída")
    
    def _export_to_duckdb(self, df: pd.DataFrame, duckdb_path: Path) -> None:
        """
        Exportar DataFrame para DuckDB.
        
        Args:
            df: DataFrame para exportar
            duckdb_path: Caminho do arquivo DuckDB
        """
        if duckdb_path.exists():
            os.remove(duckdb_path)
        
        con = duckdb.connect(str(duckdb_path))
        try:
            con.execute("CREATE TABLE anomalies AS SELECT * FROM df")
        except Exception as e:
            logger.error(f"Erro ao exportar para DuckDB: {e}")
            raise
        finally:
            con.close()
