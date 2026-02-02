"""
Processador paralelo para SARIMA - processa séries em chunks com controle de memória.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
import os

from src.utils.logger import setup_logger
from src.sarima.model import SarimaModel

logger = setup_logger(__name__)


def _process_chunk(args: Tuple) -> Dict[str, Any]:
    """
    Processar um chunk de séries em um worker.
    
    Args:
        args: (chunk_data, config, forecast_steps, series_metadata)
        onde chunk_data é um dicionário {series_id -> y_values}
    
    Returns:
        Dicionário com resultados do chunk
    """
    chunk_data, config, forecast_steps, series_metadata = args
    results = {}
    
    for series_id, y in chunk_data.items():
        try:
            if series_id not in series_metadata:
                continue
            
            meta = series_metadata[series_id]
            n_months = len(y)
            
            # Criar e ajustar modelo
            model = SarimaModel(series_id, config)
            model.fit(y, n_months)
            
            # Gerar previsões
            pred, lower, upper = model.forecast(forecast_steps)
            
            # Armazenar resultados
            results[series_id] = {
                'pred': pred.tolist(),
                'lower': lower.tolist(),
                'upper': upper.tolist(),
                'model_info': model.get_model_info(),
                'fitted': model.fitted,
                'serie_key': meta['serie_key'],  # (nome_lotacao, destino)
            }
            
        except Exception as e:
            logger.error(f"Worker falhou para {series_id}: {e}")
            results[series_id] = {
                'error': str(e),
                'serie_key': series_metadata.get(series_id, {}).get('serie_key'),
            }
    
    return results


class ParallelSarimaFitter:
    """Processador paralelo com controle de memória."""
    
    def __init__(self, config: Any, n_jobs: Optional[int] = None, chunk_size: int = 500) -> None:
        """
        Inicializar.
        
        Args:
            config: Objeto de configuração com params SARIMA
            n_jobs: Número de workers (default: CPU count)
            chunk_size: Séries por chunk/worker
        """
        self.config = config
        self.n_jobs = n_jobs or min(4, cpu_count())
        self.chunk_size = chunk_size
        logger.info(f"ParallelSarimaFitter: {self.n_jobs} jobs, {self.chunk_size} series/chunk")
    
    def process_all_series(
        self,
        aggregated_df: pd.DataFrame,
        forecast_steps: int = 12,
        verbose: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """
        Processar todas as séries em paralelo.
        
        Args:
            aggregated_df: DataFrame com colunas (serie_key, date, y_real)
            forecast_steps: Meses a prever
            verbose: Log progresso
        
        Returns:
            {series_id -> {pred, lower, upper, model_info}}
        """
        
        # 1. Preparar dados por série
        series_dict = {}
        series_metadata = {}
        
        # Agrupar por (nome_lotacao, destino)
        grouped = aggregated_df.groupby(['nome_lotacao', 'destino'])
        
        for (nome_lotacao, destino), group in grouped:
            # Ordenar por data (coluna 'mes' ou 'date')
            date_col = 'mes' if 'mes' in group.columns else 'date'
            subset = group.sort_values(date_col)
            y = subset['y_real'].values.astype(float)
            
            series_id = f"{nome_lotacao}|{destino}"
            series_dict[series_id] = y
            series_metadata[series_id] = {'serie_key': (nome_lotacao, destino)}
        
        n_series = len(series_dict)
        logger.info(f"Total de séries: {n_series}")
        
        # 2. Dividir em chunks
        series_ids = list(series_dict.keys())
        chunks = [
            series_ids[i:i+self.chunk_size]
            for i in range(0, len(series_ids), self.chunk_size)
        ]
        
        n_chunks = len(chunks)
        logger.info(f"Chunks: {n_chunks}")
        
        # 3. Preparar argumentos para workers
        worker_args = []
        for chunk_ids in chunks:
            chunk_data = {sid: series_dict[sid] for sid in chunk_ids}
            worker_args.append((chunk_data, self.config, forecast_steps, series_metadata))
        
        # 4. Processar em paralelo
        all_results = {}
        with Pool(processes=self.n_jobs) as pool:
            chunk_idx = 0
            for chunk_results in pool.imap_unordered(_process_chunk, worker_args):
                chunk_idx += 1
                all_results.update(chunk_results)
                
                if verbose and chunk_idx % max(1, n_chunks // 10) == 0:
                    logger.info(f"Progresso: {chunk_idx}/{n_chunks} chunks, "
                               f"{len(all_results)}/{n_series} séries")
        
        logger.info(f"Paralelo completo: {len(all_results)}/{n_series} séries")
        return all_results
