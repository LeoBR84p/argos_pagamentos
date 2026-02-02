"""
Pipeline principal do Autoencoder.
Estrutura consolidada usando io.py
"""

import argparse
import sys
import os
from typing import Optional

# Add the project root to the python path to ensure imports work correctly
sys.path.append(os.getcwd())

from src.utils.logger import setup_logger
from src.config import get_autoencoder_config
from src.autoencoder.io import DataPipeline, ModelTrainer, ModelScorer

logger = setup_logger(__name__)

def main() -> None:
    """Pipeline principal do Autoencoder."""
    cfg = get_autoencoder_config()
    
    parser = argparse.ArgumentParser(description="Autoencoder Pipeline Orchestrator")
    parser.add_argument(
        '--step', 
        choices=['data', 'train', 'score', 'all'], 
        default='all', 
        help="Step to execute: 'data', 'train', 'score', or 'all'"
    )
    parser.add_argument(
        '--no-train',
        action='store_true',
        help="Skip training step if set"
    )
    
    args = parser.parse_args()
    
    logger.info(f"=== Iniciando Autoencoder Pipeline ===")
    logger.info(f"Etapa: {args.step}")
    logger.info(f"Configuração: {cfg.epochs} epochs, batch_size={cfg.batch_size}")
    
    if args.step in ['data', 'all']:
        logger.info("\n=== Executando Data Pipeline ===")
        pipeline = DataPipeline()
        pipeline.run()
        
    if args.step in ['train', 'all']:
        if args.no_train:
            logger.info("\n=== Pulando Model Training (--no-train definido) ===")
        else:
            logger.info("\n=== Executando Model Training ===")
            trainer = ModelTrainer()
            trainer.train()
        
    if args.step in ['score', 'all']:
        logger.info("\n=== Executando Scoring Pipeline ===")
        # 1. Process Scoring Data
        pipeline = DataPipeline()
        pipeline.process_scoring_data()
        
        # 2. Score Model
        scorer = ModelScorer()
        scorer.score()
        
    logger.info("\n=== Pipeline Concluído com Sucesso ===")

if __name__ == "__main__":
    main()
