"""
Módulo de I/O para SARIMA Forecast - Carga, agregação e saídas.
"""

from typing import Tuple, Dict, List, Any, Optional
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb
import pickle
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

from src.config import SarimaConfig
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class SarimaDataProcessor:
    """Processador de dados para SARIMA."""
    
    def __init__(self, config: SarimaConfig) -> None:
        """Inicializar processador."""
        self.cfg = config
        self.df_train = None
        self.df_score = None
        self.series_list = None
        
    def load_and_filter(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Carregar CSV, filtrar e particionar treino/score.
        
        Returns:
            Tupla (df_treino, df_score)
        """
        logger.info(f"Carregando {self.cfg.input_file}...")
        
        # Ler CSV
        df = pd.read_csv(self.cfg.input_file, sep=';')
        logger.info(f"Registros originais: {len(df)}")
        
        # Garantir que nome_lotacao e destino sejam sempre string
        if self.cfg.col_group in df.columns:
            df[self.cfg.col_group] = df[self.cfg.col_group].fillna('').astype(str).str.strip()
        if self.cfg.col_destino in df.columns:
            df[self.cfg.col_destino] = df[self.cfg.col_destino].astype(str).str.strip()
        
        # Converter data
        df['data_lancto'] = pd.to_datetime(df['data_lancto'], format='%d/%m/%Y %H:%M', errors='coerce')
        df['data_lancto'] = df['data_lancto'].fillna(
            pd.to_datetime(df['data_lancto'], format='%d/%m/%Y', errors='coerce')
        )
        
        # Filtros
        df = df[df[self.cfg.col_emp] == self.cfg.target_company]
        df = df[df[self.cfg.col_estorno].isna() | (df[self.cfg.col_estorno] == '')]
        
        logger.info(f"Após filtros: {len(df)} registros")
        
        # Normalizar nome_lotacao vazio para 'AUTO' ANTES de particionar
        if self.cfg.col_group in df.columns:
            df[self.cfg.col_group] = (
                df[self.cfg.col_group]
                .fillna('')
                .astype(str)
                .str.strip()
            )
            df.loc[df[self.cfg.col_group] == '', self.cfg.col_group] = 'AUTO'
            logger.info(f"Normalizado: {(df[self.cfg.col_group] == 'AUTO').sum()} registros com nome_lotacao='AUTO'")
        
        # Converter datas de config
        train_start = pd.to_datetime(self.cfg.train_start_date_sarima, format='%d/%m/%Y')
        train_end = pd.to_datetime(self.cfg.train_end_date, format='%d/%m/%Y')
        score_start = pd.to_datetime(self.cfg.score_start_date, format='%d/%m/%Y')
        score_end = pd.to_datetime(self.cfg.score_end_date, format='%d/%m/%Y')
        
        logger.info(f"Período de treino: {train_start.date()} a {train_end.date()}")
        logger.info(f"Período de score: {score_start.date()} a {score_end.date()}")
        
        # Verificar intervalo de datas nos dados
        if len(df) > 0 and pd.notna(df['data_lancto']).any():
            data_min = df['data_lancto'].min()
            data_max = df['data_lancto'].max()
            logger.info(f"Intervalo de datas nos dados: {data_min.date() if pd.notna(data_min) else 'NaT'} a {data_max.date() if pd.notna(data_max) else 'NaT'}")
        
        # Particionar
        df_train = df[(df['data_lancto'] >= train_start) & (df['data_lancto'] <= train_end)]
        df_score = df[(df['data_lancto'] >= score_start) & (df['data_lancto'] <= score_end)]
        
        logger.info(f"Treino: {len(df_train)}, Score: {len(df_score)}")
        
        self.df_train = df_train
        self.df_score = df_score
        
        return df_train, df_score
    
    def aggregate_monthly(self, df: pd.DataFrame, fill_zeros: bool = True) -> pd.DataFrame:
        """
        Agregar dados mensalmente por série.
        
        Args:
            df: DataFrame com registros
            fill_zeros: Se True, preencher meses faltantes com y=0
            
        Returns:
            DataFrame agregado (mes, nome_lotacao, destino, y_real)
        """
        # Verificar se DataFrame está vazio
        if df.empty:
            logger.warning("DataFrame vazio, retornando DataFrame vazio")
            return pd.DataFrame(columns=['mes', 'nome_lotacao', 'destino', 'y_real'])
        
        # Converter mont_mi para float (pode estar como string com decimal brasileiro)
        df = df.copy()

        # Normalizar nome_lotacao vazio para permitir treinamento
        group_col = self.cfg.col_group
        if group_col in df.columns:
            df[group_col] = (
                df[group_col]
                .fillna('')
                .astype(str)
                .str.strip()
            )
            df.loc[df[group_col] == '', group_col] = 'AUTO'
        if df[self.cfg.col_amount].dtype == 'object':
            # String: remover ponto de milhar, substituir vírgula por ponto
            df[self.cfg.col_amount] = (
                df[self.cfg.col_amount]
                .astype(str)
                .str.replace('.', '', regex=False)  # Remove pontos (milhares)
                .str.replace(',', '.', regex=False)  # Troca vírgula por ponto
                .astype(float)
            )
        else:
            # Já é numérico, garantir float
            df[self.cfg.col_amount] = df[self.cfg.col_amount].astype(float)
        
        # Truncar para mês (primeiro dia)
        df['mes'] = df['data_lancto'].dt.to_period('M')
        
        # Agregar
        agg = df.groupby(['mes', self.cfg.col_group, self.cfg.col_destino])[self.cfg.col_amount].sum().reset_index()
        agg.columns = ['mes', 'nome_lotacao', 'destino', 'y_real']
        agg['mes'] = agg['mes'].astype(str)  # Converter para string YYYY-MM
        
        # Garantir tipos corretos
        agg['y_real'] = agg['y_real'].astype(float)
        agg['nome_lotacao'] = agg['nome_lotacao'].astype(str)
        agg['destino'] = agg['destino'].astype(str)
        
        if fill_zeros and not agg.empty:
            # Preencher meses faltantes com 0
            try:
                meses = pd.period_range(
                    agg['mes'].min(), 
                    agg['mes'].max(), 
                    freq='M'
                )
            except ValueError as e:
                logger.error(f"Erro ao criar period_range: {e}. agg['mes'].min()={agg['mes'].min()}, agg['mes'].max()={agg['mes'].max()}")
                return agg
            
            agg_filled = []
            for (nome_lotacao, destino), group in agg.groupby(['nome_lotacao', 'destino']):
                # Criar grid completo de meses
                full_grid = pd.DataFrame({
                    'mes': [str(m) for m in meses],
                    'nome_lotacao': nome_lotacao,
                    'destino': destino
                })
                
                # Merge com dados reais
                merged = full_grid.merge(
                    group[['mes', 'y_real']],
                    on='mes',
                    how='left'
                )
                merged['y_real'] = merged['y_real'].fillna(0)
                agg_filled.append(merged)
            
            agg = pd.concat(agg_filled, ignore_index=True)
            
            # Garantir tipos após concatenação
            agg['nome_lotacao'] = agg['nome_lotacao'].astype(str)
            agg['destino'] = agg['destino'].astype(str)
        
        return agg
    
    def get_series_list(self, df: pd.DataFrame) -> List[Tuple[str, str]]:
        """Obter lista de séries (nome_lotacao, destino)."""
        return df[['nome_lotacao', 'destino']].drop_duplicates().values.tolist()
    
    def get_series_data(self, df: pd.DataFrame, nome_lotacao: str, destino: str) -> np.ndarray:
        """
        Obter série de valores y para (nome_lotacao, destino).
        
        Args:
            df: DataFrame agregado
            nome_lotacao: Unidade
            destino: Fornecedor
            
        Returns:
            Array de valores (ordenado por mes)
        """
        # Garantir tipos como string para lookup
        nome_lotacao = str(nome_lotacao)
        destino = str(destino)
        
        mask = (df['nome_lotacao'] == nome_lotacao) & (df['destino'] == destino)
        subset = df[mask].sort_values('mes')
        return subset['y_real'].values



class SarimaScorer:
    """Calculador de scores e classificações."""
    
    def __init__(self, config: SarimaConfig) -> None:
        """Inicializar scorer."""
        self.cfg = config
        self.train_stats = {}  # mean e std do err_rel por série
        
    def calculate_error_metrics(self, y_real: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calcular err_rel e outras métricas.
        
        Args:
            y_real: Valores reais (teste/score)
            y_pred: Valores previstos (teste/score)
            
        Returns:
            Dict com err_rel, abs_error, etc.
        """
        # Erro relativo simétrico
        denominator = np.maximum((np.abs(y_real) + np.abs(y_pred)) / 2, self.cfg.eps)
        err_rel = (y_real - y_pred) / denominator
        
        # Regra: se ambos são 0, err_rel = 0
        err_rel = np.where((y_real == 0) & (y_pred == 0), 0, err_rel)
        
        return {
            'err_rel': err_rel,
            'abs_error': np.abs(y_real - y_pred),
            'pct_error': np.abs((y_real - y_pred) / (np.abs(y_real) + self.cfg.eps)) * 100
        }
    
    def fit_train_stats(self, train_scores_dict: Dict[str, np.ndarray]) -> None:
        """
        Calcular média e desvio padrão do err_rel no período de treino.
        
        Args:
            train_scores_dict: Dict com série -> array de err_rel
        """
        for series, err_rel in train_scores_dict.items():
            # Garantir que err_rel é um array
            if not isinstance(err_rel, np.ndarray):
                err_rel = np.array([err_rel])
            
            # Remover NaN e infinitos
            err_rel_clean = err_rel[np.isfinite(err_rel)]
            
            if len(err_rel_clean) == 0:
                logger.warning(f"{series}: Nenhum erro válido, usando defaults")
                mean_err = 0.0
                std_err = 1.0
            else:
                mean_err = np.mean(err_rel_clean)
                std_err = np.std(err_rel_clean)
                
                # Garantir std mínimo para evitar divisão por zero
                if std_err < 1e-6:
                    logger.debug(f"{series}: std muito baixo ({std_err}), usando 1.0")
                    std_err = 1.0
            
            self.train_stats[series] = {
                'mean': mean_err,
                'std': std_err
            }
            
            logger.debug(f"{series}: mean_err={mean_err:.6f}, std_err={std_err:.6f}, n_samples={len(err_rel_clean)}")
    
    def calculate_z_score(self, err_rel: np.ndarray, series: str) -> np.ndarray:
        """
        Calcular z-score do erro.
        
        Args:
            err_rel: Array de erros relativos
            series: Identificador da série
            
        Returns:
            Array de z-scores
        """
        if series not in self.train_stats:
            logger.warning(f"{series}: Série não encontrada em train_stats, retornando 0")
            return np.zeros_like(err_rel)
        
        mean = self.train_stats[series]['mean']
        std = self.train_stats[series]['std']
        
        # Garantir valores finitos
        if not np.isfinite(mean):
            mean = 0.0
        if not np.isfinite(std) or std < 1e-6:
            logger.debug(f"{series}: std inválido ou muito pequeno ({std}), usando 1.0")
            std = 1.0
        
        z_score = (err_rel - mean) / std
        
        # Garantir que z_scores são finitos
        z_score = np.where(np.isfinite(z_score), z_score, 0.0)
        
        return z_score
    
    def classify_anomaly(self, z_score: float) -> str:
        """
        Classificar nível de anomalia.
        
        Args:
            z_score: Z-score do erro
            
        Returns:
            'normal', 'atenção' ou 'anomalia'
        """
        abs_z = np.abs(z_score)
        
        if abs_z < self.cfg.z_score_normal_threshold:
            return 'normal'
        elif abs_z < self.cfg.z_score_atencao_threshold:
            return 'atenção'
        else:
            return 'anomalia'
    
    def classify_binary(self, z_score: float) -> int:
        """
        Classificar como binária (0=normal, 1=anomalia).
        
        Args:
            z_score: Z-score do erro
            
        Returns:
            1 se anomalia (|z| >= 2), 0 caso contrário
        """
        return 1 if np.abs(z_score) >= self.cfg.z_score_atencao_threshold else 0


class SarimaOutputWriter:
    """Escritor de arquivos de saída."""
    
    def __init__(self, config: SarimaConfig) -> None:
        """Inicializar escritor."""
        self.cfg = config
    
    def _format_currency_br(self, value: float) -> str:
        """
        Formatar valor em formato monetário brasileiro.
        Ex: 4214.96 -> 4.214,96
        
        Args:
            value: Valor numerário
            
        Returns:
            String formatada no padrão brasileiro
        """
        if pd.isna(value):
            return ""
        return f"{value:,.2f}".replace(",", "|").replace(".", ",").replace("|", ".")
    
    def write_forecast_csv(self, df: pd.DataFrame) -> None:
        """Salvar forecast mensal (bottom)."""
        logger.info(f"Salvando forecast em {self.cfg.output_forecast_csv}")
        
        # Cópia para não modificar o DataFrame original
        df_output = df.copy()
        
        # Garantir tipos corretos para strings
        if 'nome_lotacao' in df_output.columns:
            df_output['nome_lotacao'] = df_output['nome_lotacao'].astype(str)
        if 'destino' in df_output.columns:
            df_output['destino'] = df_output['destino'].astype(str)
        
        # Converter valores monetários para formato brasileiro antes de salvar
        monetary_cols = ['y_prev', 'ci_lower', 'ci_upper']
        for col in monetary_cols:
            if col in df_output.columns:
                df_output[col] = df_output[col].apply(lambda x: self._format_currency_br(x) if pd.notna(x) else '')
        
        # Salvar CSV (valores monetários já estão como string em formato BR)
        df_output.to_csv(self.cfg.output_forecast_csv, index=False, sep=';')
    
    def write_forecast_duckdb(self, df: pd.DataFrame) -> None:
        """Salvar forecast em DuckDB."""
        logger.info(f"Salvando forecast em {self.cfg.output_forecast_duckdb}")
        conn = duckdb.connect(str(self.cfg.output_forecast_duckdb))
        conn.register('forecast_table', df)
        conn.execute(f"CREATE OR REPLACE TABLE forecast AS SELECT * FROM forecast_table")
        conn.close()
    
    def write_aggregated_csv(self, df: pd.DataFrame) -> None:
        """Salvar agregados (reconciliação bottom-up)."""
        logger.info(f"Salvando agregados em {self.cfg.output_aggregated_csv}")
        
        # Cópia para não modificar o DataFrame original
        df_output = df.copy()
        
        # Garantir tipos corretos para strings
        if 'nome_lotacao' in df_output.columns:
            df_output['nome_lotacao'] = df_output['nome_lotacao'].astype(str)
        if 'destino' in df_output.columns:
            df_output['destino'] = df_output['destino'].astype(str)
        
        # Converter valores monetários para formato brasileiro antes de salvar
        monetary_cols = ['y_prev', 'ci_lower', 'ci_upper']
        for col in monetary_cols:
            if col in df_output.columns:
                df_output[col] = df_output[col].apply(lambda x: self._format_currency_br(x) if pd.notna(x) else '')
        
        # Salvar CSV (valores monetários já estão como string em formato BR)
        df_output.to_csv(self.cfg.output_aggregated_csv, index=False, sep=';')
    
    def write_aggregated_duckdb(self, df: pd.DataFrame) -> None:
        """Salvar agregados em DuckDB."""
        logger.info(f"Salvando agregados em {self.cfg.output_aggregated_duckdb}")
        conn = duckdb.connect(str(self.cfg.output_aggregated_duckdb))
        conn.register('agg_table', df)
        conn.execute(f"CREATE OR REPLACE TABLE aggregated AS SELECT * FROM agg_table")
        conn.close()
    
    def write_score_csv(self, df: pd.DataFrame) -> None:
        """Salvar score final (todas as transações + scores)."""
        logger.info(f"Salvando score em {self.cfg.output_score_csv}")
        
        # Cópia para não modificar o DataFrame original
        df_output = df.copy()
        
        # Garantir tipos corretos para strings
        if 'nome_lotacao' in df_output.columns:
            df_output['nome_lotacao'] = df_output['nome_lotacao'].astype(str)
        if 'destino' in df_output.columns:
            df_output['destino'] = df_output['destino'].astype(str)
        
        # Converter valores monetários para formato brasileiro antes de salvar
        monetary_cols = ['y_real', 'y_prev', 'ci_lower', 'ci_upper', 'err_rel', 'z_score']
        for col in monetary_cols:
            if col in df_output.columns:
                df_output[col] = df_output[col].apply(lambda x: self._format_currency_br(x) if pd.notna(x) else '')
        
        # Salvar CSV (valores monetários já estão como string em formato BR)
        df_output.to_csv(self.cfg.output_score_csv, index=False, sep=';')
    
    def write_score_duckdb(self, df: pd.DataFrame) -> None:
        """Salvar score em DuckDB."""
        logger.info(f"Salvando score em {self.cfg.output_score_duckdb}")
        conn = duckdb.connect(str(self.cfg.output_score_duckdb))
        conn.register('score_table', df)
        conn.execute(f"CREATE OR REPLACE TABLE scores AS SELECT * FROM score_table")
        conn.close()


class SarimaArtifactManager:
    """Gerenciador de artefatos (modelos, scalers)."""
    
    def __init__(self, config: SarimaConfig) -> None:
        """Inicializar gerenciador."""
        self.cfg = config
        self.cfg.models_dir.mkdir(parents=True, exist_ok=True)
    
    def save_model(self, series_name: str, model_obj: Any) -> None:
        """
        Salvar modelo em pickle.
        
        Args:
            series_name: Identificador da série
            model_obj: Objeto do modelo
        """
        filename = self.cfg.models_dir / f"{series_name.replace('/', '_')}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(model_obj, f)
        logger.debug(f"Modelo salvo: {filename}")
    
    def load_model(self, series_name: str) -> Optional[Any]:
        """
        Carregar modelo do pickle.
        
        Args:
            series_name: Identificador da série
            
        Returns:
            Objeto do modelo ou None
        """
        filename = self.cfg.models_dir / f"{series_name.replace('/', '_')}.pkl"
        if filename.exists():
            with open(filename, 'rb') as f:
                return pickle.load(f)
        return None
