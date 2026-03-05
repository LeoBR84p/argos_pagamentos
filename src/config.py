"""
Configurações unificadas e centralizadas para todo o projeto.
Este arquivo consolida todas as configurações que estavam espalhadas em múltiplos config.py

Uso:
    from src.config import AutoencoderConfig, IsoForestConfig, etc.
    
    ae_cfg = AutoencoderConfig()
    iso_cfg = IsoForestConfig()
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import os


# ============================================================================
# BASE CONFIGURATION
# ============================================================================

@dataclass
class BasePathsConfig:
    """Configuração base de caminhos."""
    
    base_dir: Path = field(default_factory=lambda: Path.cwd())
    input_dir: Path = field(default_factory=lambda: Path.cwd() / "input")
    output_dir: Path = field(default_factory=lambda: Path.cwd() / "output")
    logs_dir: Path = field(default_factory=lambda: Path.cwd() / "logs")
    models_dir: Path = field(default_factory=lambda: Path.cwd() / "src" / "models")
    
    # Data files
    input_file: Path = field(default_factory=lambda: Path.cwd() / "input" / "basepagamentos.csv")
    
    def __post_init__(self) -> None:
        """Criar diretórios se não existirem."""
        for path in [self.input_dir, self.output_dir, self.logs_dir, self.models_dir]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class BaseDateConfig:
    """Configuração base de datas."""
    
    train_start_date: str = "01/01/2025"
    train_end_date: str = "31/12/2025"
    train_start_date_sarima: str = "01/01/2024"  # Período de treino específico do SARIMA
    score_start_date: str = "01/01/2026"
    score_end_date: str = "28/02/2026"
    val_split_ratio: float = 0.2


@dataclass
class BaseDataConfig:
    """Configuração base de filtros de dados."""
    
    target_company: str = "BNDE"
    
    # Colunas
    col_id: str = "id"
    col_amount: str = "mont_mi"
    col_group: str = "nome_lotacao"
    col_date: str = "data_lancto"
    col_estorno: str = "estorno"
    col_emp: str = "emp"
    col_doc_tipo: str = "doc_tipo"
    col_destino: str = "destino"
    col_user: str = "user"


# ============================================================================
# AUTOENCODER CONFIG
# ============================================================================

@dataclass
class AutoencoderConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para Autoencoder."""
    
    # Data
    manual_doc_types: List[str] = field(default_factory=lambda: [
        'CE', 'CR', 'FB', 'FL', 'GC', 'LF', 'LX', 'N1', 'N3', 'NA', 'NB', 'NC', 'ND',
        'NM', 'NN', 'NP', 'NQ', 'NR', 'NS', 'NU', 'NV', 'NW', 'NY', 'NZ', 'SD'
    ])
    
    # Training
    batch_size: int = 32
    noise_std: float = 0.05
    dropout_rate: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    scheduler_factor: float = 0.05
    scheduler_patience: int = 7
    early_stopping_patience: int = 10
    epochs: int = 100
    
    # Architecture: 32 → 16 → 8 → 4 ← 8 ← 16 ← 32
    layer_dims: List[int] = field(default_factory=lambda: [32, 16, 8])
    bottleneck_dim: int = 4
    
    # Output
    anomaly_significance_level: float = 0.005
    output_csv: Optional[Path] = None
    output_duckdb: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos de saída."""
        super().__post_init__()
        if self.output_csv is None:
            # Prefer new naming; fallback to old if needed
            new_csv = self.output_dir / "ae_pagamentos_anomalias.csv"
            old_csv = self.output_dir / "ae_pag_anomalias.csv"
            self.output_csv = new_csv if new_csv.exists() or not old_csv.exists() else old_csv
        if self.output_duckdb is None:
            new_db = self.output_dir / "ae_pagamentos_anomalias.duckdb"
            old_db = self.output_dir / "ae_pag_anomalias.duckdb"
            self.output_duckdb = new_db if new_db.exists() or not old_db.exists() else old_db


# ============================================================================
# ISOLATION FOREST CONFIG
# ============================================================================

@dataclass
class IsoForestConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para Isolation Forest."""
    
    # Exceptions
    exceptional_cases: List[tuple] = field(default_factory=lambda: [
        ("AJI/JUCAD", "08/08/2025")
    ])
    
    # Model Parameters
    n_estimators: int = 200
    contamination: float = 0.0025
    max_samples: float = 0.5
    bootstrap: bool = True
    random_state: int = 42
    n_jobs: int = -1
    
    # Output
    output_csv: Optional[Path] = None
    output_duckdb: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos de saída."""
        super().__post_init__()
        if self.output_csv is None:
            new_csv = self.output_dir / "iso_pagamentos_anomalias.csv"
            old_csv = self.output_dir / "iso_pag_anomalias.csv"
            self.output_csv = new_csv if new_csv.exists() or not old_csv.exists() else old_csv
        if self.output_duckdb is None:
            new_db = self.output_dir / "iso_pagamentos_anomalias.duckdb"
            old_db = self.output_dir / "iso_pag_anomalias.duckdb"
            self.output_duckdb = new_db if new_db.exists() or not old_db.exists() else old_db
    
    def get_model_params(self) -> Dict[str, Any]:
        """Obter parâmetros do modelo."""
        return {
            'n_estimators': self.n_estimators,
            'contamination': self.contamination,
            'max_samples': self.max_samples,
            'bootstrap': self.bootstrap,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
        }


# ============================================================================
# TCN AUTOENCODER CONFIG
# ============================================================================

@dataclass
class TcnAutoencoderConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para TCN Autoencoder."""
    
    model_dir: Path = field(default_factory=lambda: Path.cwd() / "src" / "models" / "tcn")
    model_path: Path = field(default_factory=lambda: Path.cwd() / "src" / "models" / "tcn" / "model.pth")
    
    # Exceptions
    exceptions: List[tuple] = field(default_factory=lambda: [
        ("AJI/JUCAD", "08/08/2025")
    ])
    
    # TCN Parameters (v2 Otimizado)
    sequence_length: int = 30
    bottleneck_channels: int = 16  # Canais latentes
    bottleneck_time: int = 5  # Timesteps latentes (30 → 10 → 5)
    dropout: float = 0.10  # Reduzido para melhor estabilidade
    kernel_size: int = 3  # Tamanho fixo dos kernels
    
    # Training
    batch_size: int = 32
    epochs: int = 150
    learning_rate: float = 5e-4  # Ajustado para v2 (mais estável)
    patience: int = 15
    weight_decay: float = 0  # Mantém 0 para estabilidade
    gradient_clip: float = 0.0  # Desabilitado (v2 é nativo estável)
    
    # Output
    output_csv: Optional[Path] = None
    output_duckdb: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos."""
        super().__post_init__()
        if self.output_csv is None:
            new_csv = self.output_dir / "tcn_pagamentos_anomalias.csv"
            old_csv = self.output_dir / "tcn_pag_anomalias.csv"
            self.output_csv = new_csv if new_csv.exists() or not old_csv.exists() else old_csv
        if self.output_duckdb is None:
            new_db = self.output_dir / "tcn_pagamentos_anomalias.duckdb"
            old_db = self.output_dir / "tcn_pag_anomalias.duckdb"
            self.output_duckdb = new_db if new_db.exists() or not old_db.exists() else old_db


# ============================================================================
# BENFORD CONFIG
# ============================================================================

@dataclass
class BenfordConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para análise da Lei de Benford."""

    # Período padrão para análise Benford
    start_date: str = "01/01/2025"  #train_start_date
    end_date: str = "28/02/2026"    #score_end_date

    # Output
    output_csv: Optional[Path] = None

    def __post_init__(self) -> None:
        """Inicializar caminhos da análise Benford."""
        super().__post_init__()
        if self.output_csv is None:
            new_csv = self.output_dir / "ben_pagamentos_anomalias.csv"
            old_csv = self.output_dir / "ben_pag_anomalias.csv"
            self.output_csv = new_csv if new_csv.exists() or not old_csv.exists() else old_csv


# ============================================================================
# DISTRIBUTION QUARTIL CONFIG
# ============================================================================

@dataclass
class DistQuartilConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para Distribution Quartil."""
    
    # Parameters
    iqr_multiplier_upper: float = 3.0
    iqr_multiplier_lower: float = 3.0
    min_records_per_group: int = 30
    
    # Data - Date Selection
    date_start: str = "01/01/2026"      #score_start_date
    date_end: str = "28/02/2026"        #score_end_date
    
    # Filters
    excluded_groups: List[str] = field(default_factory=lambda: [
        'AF/DEFIN',
        'ASN/DECAT'
    ])
    
    manual_doc_types: List[str] = field(default_factory=lambda: [
        'CE', 'CR', 'FB', 'FL', 'GC', 'LF', 'LX', 'N1', 'N3', 'NA', 'NB', 'NC', 'ND',
        'NM', 'NN', 'NP', 'NQ', 'NR', 'NS', 'NU', 'NV', 'NW', 'NY', 'NZ', 'SD'
    ])
    
    exceptional_cases: List[tuple] = field(default_factory=lambda: [
        ("AJI/JUCAD", "08/08/2025")
    ])
    
    # Visualization
    distributions_to_test: List[str] = field(default_factory=lambda: [
        'norm', 'lognorm', 'expon', 'gamma', 'weibull_min'
    ])
    
    # Output
    output_csv: Optional[Path] = None
    output_duckdb: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos."""
        super().__post_init__()
        if self.output_csv is None:
            new_csv = self.output_dir / "dq_pagamentos_anomalias.csv"
            old_csv = self.output_dir / "dq_pag_anomalias.csv"
            self.output_csv = new_csv if new_csv.exists() or not old_csv.exists() else old_csv
        if self.output_duckdb is None:
            new_db = self.output_dir / "dq_pagamentos_anomalias.duckdb"
            old_db = self.output_dir / "dq_pag_anomalias.duckdb"
            self.output_duckdb = new_db if new_db.exists() or not old_db.exists() else old_db


# ============================================================================
# ENSEMBLE CONFIG
# ============================================================================

@dataclass
class EnsembleConfig(BasePathsConfig):
    """Configuração para Ensemble."""
    
    # Input Files (Results from models)
    autoencoder_results: Optional[Path] = None
    dist_quartil_results: Optional[Path] = None
    iso_forest_results: Optional[Path] = None
    tcn_autoencoder_results: Optional[Path] = None
    
    # Output
    ensemble_csv: Optional[Path] = None
    ensemble_db: Optional[Path] = None
    
    # Weights
    weight_autoencoder: float = 0.30
    weight_tcn_autoencoder: float = 0.30
    weight_iso_forest: float = 0.15
    weight_sarima: float = 0.10
    weight_dist_quartil: float = 0.15
    
    # Control
    retrain: bool = False
    
    # Columns
    col_id: str = "id"
    col_score: str = "ensemble_score"
    
    def __post_init__(self) -> None:
        """Inicializar caminhos de saída."""
        super().__post_init__()
        if self.autoencoder_results is None:
            ae_new = self.output_dir / "ae_pagamentos_anomalias.csv"
            ae_old = self.output_dir / "ae_pag_anomalias.csv"
            self.autoencoder_results = ae_new if ae_new.exists() or not ae_old.exists() else ae_old
        if self.dist_quartil_results is None:
            dq_new = self.output_dir / "dq_pagamentos_anomalias.csv"
            dq_old = self.output_dir / "dq_pag_anomalias.csv"
            self.dist_quartil_results = dq_new if dq_new.exists() or not dq_old.exists() else dq_old
        if self.iso_forest_results is None:
            iso_new = self.output_dir / "iso_pagamentos_anomalias.csv"
            iso_old = self.output_dir / "iso_pag_anomalias.csv"
            self.iso_forest_results = iso_new if iso_new.exists() or not iso_old.exists() else iso_old
        if self.tcn_autoencoder_results is None:
            tcn_new = self.output_dir / "tcn_pagamentos_anomalias.csv"
            tcn_old = self.output_dir / "tcn_pag_anomalias.csv"
            self.tcn_autoencoder_results = tcn_new if tcn_new.exists() or not tcn_old.exists() else tcn_old
        if self.ensemble_csv is None:
            ens_new = self.output_dir / "ensemble_pagamentos_anomalias.csv"
            ens_old = self.output_dir / "ensemble_pag_anomalias.csv"
            self.ensemble_csv = ens_new if ens_new.exists() or not ens_old.exists() else ens_old
        if self.ensemble_db is None:
            ens_db_new = self.output_dir / "ensemble_pagamentos_anomalias.duckdb"
            ens_db_old = self.output_dir / "ensemble_pag_anomalias.duckdb"
            self.ensemble_db = ens_db_new if ens_db_new.exists() or not ens_db_old.exists() else ens_db_old
    
    def get_weights(self) -> Dict[str, float]:
        """Obter pesos normalizados."""
        weights = {
            'ae': self.weight_autoencoder,
            'tcn': self.weight_tcn_autoencoder,
            'iso': self.weight_iso_forest,
            'sarima': self.weight_sarima,
            'dq': self.weight_dist_quartil,
        }
        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()}


# ============================================================================
# ORCHESTRATOR CONFIG
# ============================================================================

@dataclass
class OrchestratorConfig(BasePathsConfig):
    """Configuração para Orquestrador."""
    
    # Models to execute (order)
    models: List[str] = field(default_factory=lambda: [
        'autoencoder',
        'dist_quartil',
        'iso_forest',
        'tcn_autoencoder',
        'ensemble'
    ])
    
    # Model descriptions
    model_descriptions: Dict[str, str] = field(default_factory=lambda: {
        'autoencoder': 'Autoencoder (Rede Neural Profunda)',
        'dist_quartil': 'Distribuição Quartil (Método Estatístico)',
        'iso_forest': 'Isolation Forest (Algoritmo Baseado em Árvore)',
        'tcn_autoencoder': 'TCN Autoencoder (Padrões Temporais)',
        'ensemble': 'Ensemble (Agregador de Modelos)'
    })
    
    # Logging
    log_level: str = "INFO"
    
    # Timeouts (segundos)
    autoencoder_timeout: int = 3600  # 1 hora
    dist_quartil_timeout: int = 300   # 5 minutos
    iso_forest_timeout: int = 600     # 10 minutos
    tcn_timeout: int = 3600           # 1 hora
    ensemble_timeout: int = 300       # 5 minutos
    
    def get_timeouts(self) -> Dict[str, int]:
        """Obter timeouts por modelo."""
        return {
            'autoencoder': self.autoencoder_timeout,
            'dist_quartil': self.dist_quartil_timeout,
            'iso_forest': self.iso_forest_timeout,
            'tcn_autoencoder': self.tcn_timeout,
            'ensemble': self.ensemble_timeout,
        }


# ============================================================================
# SARIMA FORECAST CONFIG
# ============================================================================

@dataclass
class SarimaConfig(BasePathsConfig, BaseDateConfig, BaseDataConfig):
    """Configuração para SARIMA Forecast."""
    
    # Model Parameters
    sarima_min_months: int = 18  # Mínimo de meses para usar SARIMA sazonal
    arima_short_threshold: int = 6  # Mínimo de meses para ARIMA simples
    
    # ARIMA/SARIMA Search Parameters
    p_range: List[int] = field(default_factory=lambda: [0, 1, 2])
    d_range: List[int] = field(default_factory=lambda: [0, 1])
    q_range: List[int] = field(default_factory=lambda: [0, 1, 2])
    P_range: List[int] = field(default_factory=lambda: [0, 1])
    D_range: List[int] = field(default_factory=lambda: [0, 1])
    Q_range: List[int] = field(default_factory=lambda: [0, 1])
    seasonal_period: int = 12  # Período sazonal (mensal)
    
    # Fallback orders
    fallback_arima: tuple = (0, 1, 1)
    fallback_sarima: tuple = ((0, 1, 1), (0, 1, 1, 12))
    
    # Scoring Parameters
    eps: float = 1e-6  # Mínimo para denominador no err_rel
    
    # Thresholds para classificação
    z_score_normal_threshold: float = 1.0  # |z| < 1: normal
    z_score_atencao_threshold: float = 2.0  # 1 <= |z| < 2: atenção
    # |z| >= 2: anomalia
    
    # === OTIMIZAÇÕES E VALIDAÇÕES ===
    # Validação de dados
    min_months_required: int = 2  # Mínimo de meses com dados
    zero_threshold_pct: float = 0.80  # Se % zeros > 80%, usar mediana
    last_n_months_check: int = 6  # Verificar últimos 6 meses
    
    # Estratégia de fitting
    use_simple_fallback_first: bool = True  # Tentar (0,1,1) e (0,1,1)(1,1,1,12) primeiro
    fallback_aic_threshold: float = 10.0  # AIC fixo deve ser no máx 10 pts pior que baseline
    max_fitting_time: float = 30.0  # Timeout em segundos para fitting
    
    # Detecção de problemas em resíduos
    residual_variance_threshold: float = 2.0  # Variância excessiva
    residual_mean_threshold: float = 0.1  # Média não nula
    residual_acf_lag1_threshold: float = 0.7  # Autocorrelação lag1 forte
    
    # TSB (Temporal Simple Baseline) para séries intermitentes
    tsb_alpha: float = 0.2  # Taxa de aprendizado para probabilidade
    tsb_beta: float = 0.2  # Taxa de aprendizado para valor
    tsb_min_nonzero: int = 6  # Mínimo de meses não-zero para não usar TSB
    tsb_max_gap: int = 4  # Gap máximo permitido sem usar TSB
    tsb_min_ratio: float = 0.5  # Razão mínima de não-zeros para não usar TSB
    
    # Paralelização
    n_jobs: int = 4  # Número de workers
    chunk_size: int = 500  # Séries por chunk
    
    # Cache/Serialização
    use_aggregated_cache: bool = True  # Usar cache Parquet
    aggregated_cache_file: Optional[Path] = None  # Arquivo de cache
    
    # Artifacts
    models_dir: Path = field(default_factory=lambda: Path.cwd() / "src" / "models" / "sarima")
    
    # Output Files
    output_forecast_csv: Optional[Path] = None
    output_forecast_duckdb: Optional[Path] = None
    output_aggregated_csv: Optional[Path] = None
    output_aggregated_duckdb: Optional[Path] = None
    output_score_csv: Optional[Path] = None
    output_score_duckdb: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos."""
        super().__post_init__()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        if self.output_forecast_csv is None:
            self.output_forecast_csv = self.output_dir / "sarima_pagamentos_anomalias_forecast.csv"
        if self.output_forecast_duckdb is None:
            self.output_forecast_duckdb = self.output_dir / "sarima_pagamentos_anomalias_forecast.duckdb"
        if self.output_aggregated_csv is None:
            self.output_aggregated_csv = self.output_dir / "sarima_pagamentos_anomalias_agregados.csv"
        if self.output_aggregated_duckdb is None:
            self.output_aggregated_duckdb = self.output_dir / "sarima_pagamentos_anomalias_agregados.duckdb"
        if self.output_score_csv is None:
            self.output_score_csv = self.output_dir / "sarima_pagamentos_anomalias.csv"
        if self.output_score_duckdb is None:
            self.output_score_duckdb = self.output_dir / "sarima_pagamentos_anomalias.duckdb"
        if self.aggregated_cache_file is None:
            self.aggregated_cache_file = self.output_dir / "sarima_aggregated_cache.parquet"


# ============================================================================
# DASHBOARD CONFIG
# ============================================================================

@dataclass
class DashboardConfig(BasePathsConfig):
    """Configuração para Dashboard."""
    
    # Theme
    theme: str = "FLATLY"
    
    # Colors
    colors: Dict[str, str] = field(default_factory=lambda: {
        'background': '#FFFFFF',
        'text': '#2C3E50',
        'primary': '#00A8E8',
        'secondary': '#F25F5C',
        'success': '#00CC66',
        'warning': '#FFD166',
        'danger': '#EF476F',
        'info': '#118AB2',
        'light': '#F8F9FA',
        'dark': '#343A40',
        'anomalia': '#FF0055',
        'normal': '#00CC99',
        'grid': '#E0E0E0'
    })
    
    # Plotly
    plotly_template: str = "plotly_white"
    
    # Data
    date_col: str = "data_lancto"
    value_col: str = "mont_mi"
    log_value_col: str = "log_mont_mi"
    score_col: str = "ensemble_score"
    anomaly_label_col: str = "anomaly_label"
    
    # Data paths
    ensemble_csv: Optional[Path] = None
    autoencoder_path: Optional[Path] = None
    tcn_path: Optional[Path] = None
    iso_forest_path: Optional[Path] = None
    dist_quartil_path: Optional[Path] = None
    
    def __post_init__(self) -> None:
        """Inicializar caminhos de dados."""
        super().__post_init__()
        ensemble = EnsembleConfig()
        if self.ensemble_csv is None:
            self.ensemble_csv = ensemble.ensemble_csv
        if self.autoencoder_path is None:
            self.autoencoder_path = ensemble.autoencoder_results
        if self.tcn_path is None:
            self.tcn_path = ensemble.tcn_autoencoder_results
        if self.iso_forest_path is None:
            self.iso_forest_path = ensemble.iso_forest_results
        if self.dist_quartil_path is None:
            self.dist_quartil_path = ensemble.dist_quartil_results


# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

def get_autoencoder_config() -> AutoencoderConfig:
    """Obter configuração do Autoencoder."""
    return AutoencoderConfig()


def get_iso_forest_config() -> IsoForestConfig:
    """Obter configuração do Isolation Forest."""
    return IsoForestConfig()


def get_tcn_config() -> TcnAutoencoderConfig:
    """Obter configuração do TCN Autoencoder."""
    return TcnAutoencoderConfig()


def get_benford_config() -> BenfordConfig:
    """Obter configuração da análise Benford."""
    return BenfordConfig()


def get_dist_quartil_config() -> DistQuartilConfig:
    """Obter configuração do Distribution Quartil."""
    return DistQuartilConfig()


def get_ensemble_config() -> EnsembleConfig:
    """Obter configuração do Ensemble."""
    return EnsembleConfig()


def get_sarima_config() -> SarimaConfig:
    """Obter configuração do SARIMA Forecast."""
    return SarimaConfig()


def get_orchestrator_config() -> OrchestratorConfig:
    """Obter configuração do Orquestrador."""
    return OrchestratorConfig()


def get_dashboard_config() -> DashboardConfig:
    """Obter configuração do Dashboard."""
    return DashboardConfig()


# ============================================================================
# GLOBAL INSTANCES
# ============================================================================

# Instâncias globais para acesso rápido
AUTOENCODER_CFG = AutoencoderConfig()
ISO_FOREST_CFG = IsoForestConfig()
TCN_CFG = TcnAutoencoderConfig()
DIST_QUARTIL_CFG = DistQuartilConfig()
ENSEMBLE_CFG = EnsembleConfig()
SARIMA_CFG = SarimaConfig()
ORCHESTRATOR_CFG = OrchestratorConfig()
DASHBOARD_CFG = DashboardConfig()
BENFORD_CFG = BenfordConfig()
