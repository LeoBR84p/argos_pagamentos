"""
Isolation Forest - Detecção de Anomalias.

Pipeline:
    1. Carrega e processa dados com features (DataProcessor)
    2. Treina modelo Isolation Forest (AnomalyDetector)
    3. Detecta anomalias e exporta resultados (ResultsExporter)

Execução:
    python -m src.iso_forest
"""

import sys
from src.utils.logger import setup_logger
from src.config import get_iso_forest_config
from src.iso_forest.io import DataProcessor, AnomalyDetector, ResultsExporter

logger = setup_logger(__name__)


def main() -> None:
    """Pipeline principal do Isolation Forest."""
    cfg = get_iso_forest_config()
    logger.info("=== Iniciando Isolation Forest Anomaly Detection ===")
    logger.info(f"Configuração: {cfg.n_estimators} estimators, contamination={cfg.contamination}")
    
    try:
        # 1. Data Processing
        logger.info("Etapa 1: Processamento de dados")
        processor = DataProcessor()
        
        train_df = processor.get_training_data()
        logger.info(f"Dados de treino: {len(train_df)} registros")
        
        score_df = processor.get_scoring_data()
        logger.info(f"Dados de score: {len(score_df)} registros")
        
        if len(train_df) == 0:
            logger.error("Nenhum dado de treino encontrado")
            return
            
        if len(score_df) == 0:
            logger.error("Nenhum dado de score encontrado")
            return

        # 2. Model Training
        logger.info("Etapa 2: Treinamento do modelo")
        detector = AnomalyDetector()
        detector.train(train_df)
        
        # 3. Prediction
        logger.info("Etapa 3: Detecção de anomalias")
        anomalies, all_results = detector.predict(score_df)
        
        if len(anomalies) == 0:
            logger.warning("Nenhuma anomalia detectada")
            return
        
        logger.info(f"Detectadas {len(anomalies)} anomalias")
        
        # 4. Export
        logger.info("Etapa 4: Exportando resultados")
        exporter = ResultsExporter()
        exporter.export_results(anomalies)
            
    except Exception as e:
        logger.error(f"Pipeline falhou: {e}", exc_info=True)
        sys.exit(1)
        
    logger.info("=== Pipeline Concluído com Sucesso ===")


if __name__ == "__main__":
    main()
