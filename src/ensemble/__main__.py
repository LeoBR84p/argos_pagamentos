from typing import Optional

from src.utils.logger import setup_logger
from src.config import get_ensemble_config
from .io import AnomalyAggregator, ResultsExporter

logger = setup_logger(__name__)

def main() -> int:
    """Pipeline principal do Ensemble."""
    cfg = get_ensemble_config()
    logger.info("=== Iniciando Ensemble Anomaly Detection Pipeline ===")
    
    weights = cfg.get_weights()
    logger.info(
        f"Pesos: AE={weights['ae']}, ISO={weights['iso']}, "
        f"TCN={weights['tcn']}, DQ={weights['dq']}"
    )
    
    try:
        # 1. Load and Aggregate Results from Individual Models
        logger.info("Etapa 1: Carregando resultados dos modelos individuais...")
        aggregator = AnomalyAggregator()
        aggregator.load_data()
        
        logger.info("Etapa 2: Agregando resultados...")
        ensemble_df = aggregator.aggregate()
        
        if ensemble_df.empty:
            logger.warning("Ensemble DataFrame vazio! Verifique se os modelos foram executados.")
            logger.info("Continuando com exportação vazia...")
        
        # 2. Export Results
        logger.info("Etapa 3: Exportando resultados do ensemble...")
        exporter = ResultsExporter()
        exporter.export_results(ensemble_df)
        
        logger.info("=== Ensemble Pipeline Concluído com Sucesso ===")
        return 0
    
    except Exception as e:
        logger.error(f"Erro ao executar ensemble: {str(e)}", exc_info=True)
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
