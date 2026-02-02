"""
Dist Quartil - Detecção de Anomalias por IQR.

Pipeline:
    1. Carrega e processa dados (DataProcessor)
    2. Analisa grupos usando IQR (QuartilAnalyzer)
    3. Exporta resultados padronizados (ResultsExporter)

Execução:
    python -m src.dist_quartil
"""

import sys
import os

# Ensure project root is in path
sys.path.append(os.getcwd())

from src.utils.logger import setup_logger
from src.config import get_dist_quartil_config
from src.dist_quartil.io import DataProcessor, QuartilAnalyzer, ResultsExporter

logger = setup_logger(__name__)


def main() -> None:
    """Pipeline principal do Dist Quartil."""
    cfg = get_dist_quartil_config()
    logger.info("=== Iniciando Dist Quartil Anomaly Detection ===")
    logger.info(f"Configuração: IQR multiplier={cfg.iqr_multiplier_upper}")
    
    # 1. Load and Process Data
    logger.info("Etapa 1: Carregando e processando dados")
    processor = DataProcessor()
    df = processor.load_and_process_data()
    
    if df.empty:
        logger.warning("Nenhum dado encontrado após filtragem")
        return
    
    logger.info(f"Dados processados: {len(df)} registros")
    
    # 2. Analyze Groups
    logger.info("Etapa 2: Analisando grupos (IQR)")
    analyzer = QuartilAnalyzer()
    results, anomalies = analyzer.analyze_groups(df)
    logger.info(f"Detectadas {len(anomalies)} anomalias")
    
    # 3. Export Results
    logger.info("Etapa 3: Exportando resultados")
    exporter = ResultsExporter()
    exporter.export_results(anomalies)
    
    logger.info("=== Pipeline Concluído ===")


if __name__ == "__main__":
    main()
