"""
TCN Autoencoder v2 - Detecção de Anomalias Temporais.

Pipeline:
    1. Carrega e processa dados em sequências (TCNDataProcessor)
    2. Treina modelo TCN Autoencoder v2 (TCNTrainer)
    3. Detecta anomalias por reconstruction error (TCNScorer)
    4. Calcula SHAP values para explicabilidade
    5. Exporta resultados padronizados (ResultsExporter)

Execução:
    python -m src.tcn_autoencoder
    python -m src.tcn_autoencoder --no-train  # Pula treinamento
"""

import sys
import torch
import pandas as pd

from src.utils.logger import setup_logger
from src.config import get_tcn_config
from src.tcn_autoencoder.io import (
    TCNDataProcessor, TCNTrainer, 
    TCNScorer, ResultsExporter
)

logger = setup_logger(__name__)


def main() -> None:
    """Pipeline principal do TCN Autoencoder v2."""
    cfg = get_tcn_config()
    logger.info("=== Iniciando TCN Autoencoder v2 Pipeline ===")
    logger.info(f"Configuração: seq_length={cfg.sequence_length}, batch_size={cfg.batch_size}")
    
    try:
        # 1. Data Processing
        logger.info("Etapa 1: Processamento de dados")
        processor = TCNDataProcessor()
        train_loader, val_loader, train_df = processor.get_train_loader()
        
        input_dim = len(processor.feature_cols)
        logger.info(f"Dimensão de entrada: {input_dim}")
        
        # 2. Model Initialization
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Device: {device}")
        
        # 3. Training
        should_train = "--no-train" not in sys.argv
        
        if cfg.model_path.exists():
            try:
                logger.info(f"Carregando modelo existente: {cfg.model_path}")
                # Create model and load state dict
                trainer = TCNTrainer(input_dim=input_dim, device=str(device))
                trainer.model.load_state_dict(torch.load(cfg.model_path, map_location=device))
                
                if should_train:
                    logger.info("Retreinando modelo")
                    trainer.train(train_loader, val_loader)
                    # Salvar parâmetros do scaler após treino
                    trainer.save_model(processor.scaler.mean_, processor.scaler.scale_)
            except (RuntimeError, KeyError) as e:
                logger.warning(f"Modelo incompatível (arquitetura mudou): {str(e)[:100]}")
                logger.info("Deletando modelo antigo e treinando novo")
                import os
                os.remove(cfg.model_path)
                if should_train:
                    trainer = TCNTrainer(input_dim=input_dim, device=str(device))
                    trainer.train(train_loader, val_loader)
                    # Salvar parâmetros do scaler após treino
                    trainer.save_model(processor.scaler.mean_, processor.scaler.scale_)
                else:
                    logger.error("Não é possível usar --no-train com modelo incompatível")
                    return
        else:
            if should_train:
                logger.info("Treinando novo modelo")
                trainer = TCNTrainer(input_dim=input_dim, device=str(device))
                trainer.train(train_loader, val_loader)
                # Salvar parâmetros do scaler após treino
                trainer.save_model(processor.scaler.mean_, processor.scaler.scale_)
            else:
                logger.warning("Modelo não encontrado e treinamento pulado")
                return
        
        trainer.model.to(device)
        trainer.model.eval()
        
        # 4. Scoring
        logger.info("Etapa 2: Scoring de anomalias")
        
        # Carregar parâmetros do scaler para scoring
        if not processor.load_scaler():
            logger.warning("Parâmetros do scaler não encontrados. Usando scaler de treino.")
        
        sequences, score_df, feature_cols = processor.get_score_data()
        
        # Filter for scoring period
        start_dt = pd.to_datetime(cfg.score_start_date, format='%d/%m/%Y')
        end_dt = pd.to_datetime(cfg.score_end_date, format='%d/%m/%Y')
        mask = (score_df['data_lancto'] >= start_dt) & (score_df['data_lancto'] <= end_dt)
        score_df_filtered = score_df[mask].copy()
        sequences_filtered = sequences[mask]
        
        logger.info(f"Período de score: {len(score_df_filtered)} registros")
        
        # Score anomalies with v2 model
        scorer = TCNScorer(trainer.model, feature_cols)
        anomalies = scorer.score(sequences_filtered, score_df_filtered)
        
        if len(anomalies) == 0:
            logger.warning("Nenhuma anomalia detectada")
            return
        
        logger.info(f"Detectadas {len(anomalies)} anomalias")
        
        # 5. Export
        logger.info("Etapa 3: Exportando resultados")
        exporter = ResultsExporter()
        exporter.export(anomalies)
        
    except Exception as e:
        logger.error(f"Pipeline falhou: {e}", exc_info=True)
        sys.exit(1)
    
    logger.info("=== Pipeline Concluído com Sucesso ===")


if __name__ == "__main__":
    main()
