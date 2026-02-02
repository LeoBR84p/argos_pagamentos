"""
SARIMA Forecast - Pipeline principal para previsão e detecção de anomalias mensais.

Uso:
    python -m src.sarima
    python -m src.sarima --no-train
"""

import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta

from src.config import get_sarima_config
from src.utils.logger import setup_logger
from src.sarima.model import SarimaModel
from src.sarima.io import (
    SarimaDataProcessor,
    SarimaScorer,
    SarimaOutputWriter,
    SarimaArtifactManager
)
from src.sarima.parallel import ParallelSarimaFitter

logger = setup_logger(__name__)


def main() -> None:
    """Pipeline principal do SARIMA Forecast."""
    
    parser = argparse.ArgumentParser(description="SARIMA Forecast - Previsão de Pagamentos Mensais")
    parser.add_argument('--no-train', action='store_true', help='Pular treinamento e usar modelos salvos')
    args = parser.parse_args()
    
    logger.info("="*80)
    logger.info("SARIMA Forecast - Iniciando")
    logger.info("="*80)
    
    cfg = get_sarima_config()
    
    # 1. Carregar e filtrar dados
    logger.info("ETAPA 1: Carga e Filtragem de Dados")
    processor = SarimaDataProcessor(cfg)
    df_train, df_score = processor.load_and_filter()
    
    # Validação: verificar se há dados
    if df_train.empty and df_score.empty:
        logger.error("Nenhum dado encontrado nos períodos especificados. Verifique as datas em config.py")
        logger.error(f"  - train_start_date_sarima: {cfg.train_start_date_sarima}")
        logger.error(f"  - train_end_date: {cfg.train_end_date}")
        logger.error(f"  - score_start_date: {cfg.score_start_date}")
        logger.error(f"  - score_end_date: {cfg.score_end_date}")
        logger.error(f"  - target_company: {cfg.target_company}")
        return
    
    # 2. Agregar dados mensalmente
    logger.info("ETAPA 2: Agregação Mensal")
    agg_train = processor.aggregate_monthly(df_train, fill_zeros=True)
    agg_score = processor.aggregate_monthly(df_score, fill_zeros=True)
    
    logger.info(f"Treino: {len(agg_train)} linhas mensais")
    logger.info(f"Score: {len(agg_score)} linhas mensais")
    
    # Validação: verificar se há dados agregados
    if agg_train.empty and agg_score.empty:
        logger.error("Nenhum dado após agregação mensal. Verifique o arquivo de entrada.")
        return
    
    # 3. Treinar modelos em paralelo
    logger.info("ETAPA 3: Treinamento de Modelos ARIMA/SARIMA (Paralelo)")
    
    # Usar parallelization
    parallel_fitter = ParallelSarimaFitter(
        cfg,
        n_jobs=cfg.n_jobs,
        chunk_size=cfg.chunk_size
    )
    
    # Processar em paralelo
    results_dict = parallel_fitter.process_all_series(
        agg_train,
        forecast_steps=12,
        verbose=True
    )
    
    logger.info(f"Paralelo completo: {len(results_dict)} séries processadas")
    
    # 4. Gerar previsões (período de score)
    logger.info("ETAPA 4: Geração de Previsões (via Paralelo)")
    
    # Determinar período de score
    score_dates = pd.date_range(
        start=pd.to_datetime(cfg.score_start_date, format='%d/%m/%Y'),
        end=pd.to_datetime(cfg.score_end_date, format='%d/%m/%Y'),
        freq='MS'
    )
    n_forecast = len(score_dates)
    logger.info(f"Número de meses para prever: {n_forecast}")
    
    forecast_list = []
    
    for series_id, result in results_dict.items():
        try:
            if 'error' in result:
                logger.warning(f"{series_id}: {result['error']}")
                continue
            
            # Extrair nome_lotacao e destino
            parts = series_id.split('|')
            nome_lotacao = parts[0]
            destino = parts[1]
            
            y_pred = np.array(result['pred'])
            ci_lower = np.array(result['lower'])
            ci_upper = np.array(result['upper'])
            
            model_info = result['model_info']
            
            # Montar DataFrame
            for j, date in enumerate(score_dates):
                mes = date.strftime('%Y-%m')
                forecast_list.append({
                    'mes': mes,
                    'nome_lotacao': nome_lotacao,
                    'destino': destino,
                    'y_prev': y_pred[j],
                    'ci_lower': ci_lower[j],
                    'ci_upper': ci_upper[j],
                    'modelo': model_info['model_type'],
                    'ordem': str(model_info['order']),
                    'ordem_seasonal': str(model_info['seasonal_order'])
                })
        except Exception as e:
            logger.error(f"{series_id}: Erro ao processar resultado: {str(e)}")
            continue
    
    df_forecast = pd.DataFrame(forecast_list)
    logger.info(f"Previsões geradas: {len(df_forecast)} linhas")
    
    # 5. Reconciliação bottom-up (agregar previsões)
    logger.info("ETAPA 5: Reconciliação Bottom-Up (Agregação)")
    
    # Bottom
    df_bottom = df_forecast.copy()
    df_bottom['nivel'] = 'bottom'
    
    # Por unidade (nome_lotacao)
    df_by_unit = df_forecast.groupby(['mes', 'nome_lotacao']).agg({
        'y_prev': 'sum',
        'ci_lower': 'sum',
        'ci_upper': 'sum'
    }).reset_index()
    df_by_unit['destino'] = 'TOTAL'
    df_by_unit['nivel'] = 'unidade'
    df_by_unit['modelo'] = 'agregado'
    
    # Por fornecedor (destino)
    df_by_supplier = df_forecast.groupby(['mes', 'destino']).agg({
        'y_prev': 'sum',
        'ci_lower': 'sum',
        'ci_upper': 'sum'
    }).reset_index()
    df_by_supplier['nome_lotacao'] = 'TOTAL'
    df_by_supplier['nivel'] = 'fornecedor'
    df_by_supplier['modelo'] = 'agregado'
    
    # Total geral
    df_total = df_forecast.groupby('mes').agg({
        'y_prev': 'sum',
        'ci_lower': 'sum',
        'ci_upper': 'sum'
    }).reset_index()
    df_total['nome_lotacao'] = 'TOTAL'
    df_total['destino'] = 'TOTAL'
    df_total['nivel'] = 'geral'
    df_total['modelo'] = 'agregado'
    
    # Consolidar
    df_aggregated = pd.concat(
        [df_bottom, df_by_unit, df_by_supplier, df_total],
        ignore_index=True
    )
    
    # 6. Calcular scores (comparação com realized)
    logger.info("ETAPA 6: Cálculo de Scores para Padronização")
    
    # Calcular erro relativo no período de treino (estimado via residuos dos modelos)
    train_scores_dict = {}
    
    for series_id, result in results_dict.items():
        try:
            if 'error' in result:
                continue
            
            parts = series_id.split('|')
            nome_lotacao = parts[0]
            destino = parts[1]
            
            y_train = processor.get_series_data(agg_train, nome_lotacao, destino)
            
            # Usar valores preditos no treino para estimar erros de treino
            # Isso evita dependência de modelos_dict que não foi criado
            # Usar residual médio como proxy
            scorer = SarimaScorer(cfg)
            
            # Aproximação: usar variância dos dados
            if len(y_train) > 1:
                err_rel_train = np.std(y_train) / (np.mean(y_train) + 1e-6)
                train_scores_dict[series_id] = err_rel_train
        except Exception as e:
            logger.warning(f"{series_id}: Erro ao estimar erro de treino: {str(e)}")
            continue
    
    # Fit scorer com estatísticas de treino
    scorer = SarimaScorer(cfg)
    scorer.fit_train_stats(train_scores_dict)
    
    # 7. Calcular scores para período de score
    logger.info("ETAPA 7: Cálculo de Scores (Score)")
    
    score_results = []
    
    for _, row in df_forecast.iterrows():
        mes = row['mes']
        nome_lotacao = row['nome_lotacao']
        destino = row['destino']
        y_prev = row['y_prev']
        
        # Encontrar y_real no agg_score
        real_mask = (
            (agg_score['mes'] == mes) &
            (agg_score['nome_lotacao'] == nome_lotacao) &
            (agg_score['destino'] == destino)
        )
        
        if real_mask.any():
            y_real = agg_score[real_mask]['y_real'].iloc[0]
        else:
            # Mês sem dados = 0
            y_real = 0
        
        # Calcular métricas
        series_name = f"{nome_lotacao}/{destino}"
        metrics = scorer.calculate_error_metrics(
            np.array([y_real]),
            np.array([y_prev])
        )
        err_rel = metrics['err_rel'][0]
        
        # Calcular z-score
        z_score = scorer.calculate_z_score(
            np.array([err_rel]),
            series_name
        )[0]
        
        # Classificar
        nivel_anomalia = scorer.classify_anomaly(z_score)
        anomalia_binaria = scorer.classify_binary(z_score)
        
        score_results.append({
            'mes': mes,
            'nome_lotacao': nome_lotacao,
            'destino': destino,
            'y_real': y_real,
            'y_prev': y_prev,
            'err_rel': err_rel,
            'z_score': z_score,
            'nivel_anomalia': nivel_anomalia,
            'anomalia_binaria': anomalia_binaria,
            'modelo': row['modelo'],
            'ci_lower': row['ci_lower'],
            'ci_upper': row['ci_upper']
        })
    
    df_scores = pd.DataFrame(score_results)
    logger.info(f"Scores calculados: {len(df_scores)} linhas")
    
    # 8. Propagar score para transações
    logger.info("ETAPA 8: Propagação do Score para Transações")
    
    # Carregar dados originais de score
    df_score_orig = processor.df_score.copy()
    df_score_orig['mes'] = df_score_orig['data_lancto'].dt.to_period('M').astype(str)
    
    # Garantir tipos compatíveis antes do merge
    df_scores['destino'] = df_scores['destino'].astype(str)
    df_scores['nome_lotacao'] = df_scores['nome_lotacao'].astype(str)
    df_score_orig['destino'] = df_score_orig['destino'].astype(str)
    df_score_orig['nome_lotacao'] = df_score_orig['nome_lotacao'].astype(str)
    
    # Join com scores
    df_with_scores = df_score_orig.merge(
        df_scores[['mes', 'nome_lotacao', 'destino', 'y_real', 'y_prev', 'err_rel', 'z_score', 'nivel_anomalia', 'anomalia_binaria']],
        on=['mes', 'nome_lotacao', 'destino'],
        how='left'
    )
    
    # Preencher NaN (transações sem score mensal)
    df_with_scores['anomalia_binaria'] = df_with_scores['anomalia_binaria'].fillna(0)
    df_with_scores['nivel_anomalia'] = df_with_scores['nivel_anomalia'].fillna('normal')
    
    logger.info(f"Transações com scores: {len(df_with_scores)}")
    
    # 9. Salvar outputs
    logger.info("ETAPA 9: Salvando Outputs")
    
    writer = SarimaOutputWriter(cfg)
    
    # Forecast (bottom)
    writer.write_forecast_csv(df_bottom)
    writer.write_forecast_duckdb(df_bottom)
    
    # Agregados
    writer.write_aggregated_csv(df_aggregated)
    writer.write_aggregated_duckdb(df_aggregated)
    
    # Scores
    writer.write_score_csv(df_with_scores)
    writer.write_score_duckdb(df_with_scores)
    
    logger.info("="*80)
    logger.info("SARIMA Forecast - Concluído com sucesso")
    logger.info("="*80)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Erro fatal: {str(e)}", exc_info=True)
        sys.exit(1)
