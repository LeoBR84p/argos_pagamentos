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
                    'ordem_seasonal': str(model_info['seasonal_order']),
                    'regra_fallback': model_info.get('fallback_reason', '')
                })
        except Exception as e:
            logger.error(f"{series_id}: Erro ao processar resultado: {str(e)}")
            continue
    
    df_forecast = pd.DataFrame(forecast_list)
    
    # Garantir tipos corretos para merge e lookup
    if not df_forecast.empty:
        df_forecast['nome_lotacao'] = df_forecast['nome_lotacao'].astype(str)
        df_forecast['destino'] = df_forecast['destino'].astype(str)
        # Garantir que valores monetários sejam float
        for col in ['y_prev', 'ci_lower', 'ci_upper']:
            if col in df_forecast.columns:
                df_forecast[col] = df_forecast[col].astype(float)
    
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
    # Garantir tipos
    df_by_unit['nome_lotacao'] = df_by_unit['nome_lotacao'].astype(str)
    df_by_unit['destino'] = df_by_unit['destino'].astype(str)
    
    # Por fornecedor (destino)
    df_by_supplier = df_forecast.groupby(['mes', 'destino']).agg({
        'y_prev': 'sum',
        'ci_lower': 'sum',
        'ci_upper': 'sum'
    }).reset_index()
    df_by_supplier['nome_lotacao'] = 'TOTAL'
    df_by_supplier['nivel'] = 'fornecedor'
    df_by_supplier['modelo'] = 'agregado'
    # Garantir tipos
    df_by_supplier['nome_lotacao'] = df_by_supplier['nome_lotacao'].astype(str)
    df_by_supplier['destino'] = df_by_supplier['destino'].astype(str)
    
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
    # Garantir tipos
    df_total['nome_lotacao'] = df_total['nome_lotacao'].astype(str)
    df_total['destino'] = df_total['destino'].astype(str)
    
    # Consolidar
    df_aggregated = pd.concat(
        [df_bottom, df_by_unit, df_by_supplier, df_total],
        ignore_index=True
    )
    
    # 6. Calcular scores (comparação com realized)
    logger.info("ETAPA 6: Cálculo de Scores para Padronização")
    
    # Calcular estatísticas de erro no período de treino
    # Como não temos valores fitted salvos, usamos aproximação com média móvel
    train_scores_dict = {}
    
    for series_id, result in results_dict.items():
        try:
            if 'error' in result:
                continue
            
            parts = series_id.split('|')
            nome_lotacao = parts[0]
            destino = parts[1]
            
            # Obter dados reais de treino
            y_train = processor.get_series_data(agg_train, nome_lotacao, destino)
            
            if len(y_train) < 3:
                continue
            
            # Simular previsões usando média móvel como proxy (naive forecast)
            # Usar 3 meses de janela ou metade do histórico
            window = min(3, max(2, len(y_train) // 3))
            
            # Criar arrays de valores reais vs previstos
            y_real_list = []
            y_pred_list = []
            
            for i in range(window, len(y_train)):
                # Real
                y_real_list.append(y_train[i])
                # Previsão = média dos últimos N meses
                y_pred_list.append(np.mean(y_train[i-window:i]))
            
            y_real_arr = np.array(y_real_list)
            y_pred_arr = np.array(y_pred_list)
            
            # Calcular erros relativos no treino
            scorer_temp = SarimaScorer(cfg)
            metrics = scorer_temp.calculate_error_metrics(y_real_arr, y_pred_arr)
            err_rel_train = metrics['err_rel']
            
            # Armazenar array de erros (não apenas um valor)
            if len(err_rel_train) > 0:
                train_scores_dict[series_id] = err_rel_train
            
        except Exception as e:
            logger.warning(f"{series_id}: Erro ao estimar erro de treino: {str(e)}")
            continue
    
    logger.info(f"Estatísticas de treino calculadas para {len(train_scores_dict)} séries")
    
    # Fit scorer com estatísticas de treino
    scorer = SarimaScorer(cfg)
    scorer.fit_train_stats(train_scores_dict)
    
    # 7. Calcular scores para período de score
    logger.info("ETAPA 7: Cálculo de Scores (Score)")
    
    # Garantir que agg_score tenha tipos corretos ANTES do loop
    agg_score['nome_lotacao'] = agg_score['nome_lotacao'].astype(str)
    agg_score['destino'] = agg_score['destino'].astype(str)
    
    score_results = []
    
    for _, row in df_forecast.iterrows():
        mes = row['mes']
        nome_lotacao = str(row['nome_lotacao'])  # Garantir string
        destino = str(row['destino'])  # Garantir string
        y_prev = float(row['y_prev'])  # Garantir float
        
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
        series_name = f"{nome_lotacao}|{destino}"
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
    
    # Garantir que mont_mi está como float para agregação
    col_amount = cfg.col_amount
    if col_amount in df_score_orig.columns:
        if df_score_orig[col_amount].dtype == 'object':
            # Converter formato brasileiro para float
            df_score_orig[col_amount] = (
                df_score_orig[col_amount]
                .astype(str)
                .str.replace('.', '', regex=False)
                .str.replace(',', '.', regex=False)
                .astype(float)
            )
        else:
            df_score_orig[col_amount] = df_score_orig[col_amount].astype(float)
    
    # Garantir tipos compatíveis e normalização antes do merge
    df_scores['destino'] = df_scores['destino'].astype(str)
    df_scores['nome_lotacao'] = df_scores['nome_lotacao'].astype(str)
    df_score_orig['destino'] = df_score_orig['destino'].astype(str)
    df_score_orig['nome_lotacao'] = df_score_orig['nome_lotacao'].fillna('').astype(str).str.strip()
    # Normalizar vazios para AUTO (mesmo que já feito no load_and_filter, garantir)
    df_score_orig.loc[df_score_orig['nome_lotacao'] == '', 'nome_lotacao'] = 'AUTO'
    
    # Join com scores
    df_with_scores = df_score_orig.merge(
        df_scores[['mes', 'nome_lotacao', 'destino', 'y_real', 'y_prev', 'err_rel', 'z_score', 'nivel_anomalia', 'anomalia_binaria']],
        on=['mes', 'nome_lotacao', 'destino'],
        how='left'
    )
    
    # Identificar transações sem modelo (séries não modeladas)
    sem_modelo = df_with_scores['y_prev'].isna()
    logger.info(f"Transações sem modelo (séries não treinadas): {sem_modelo.sum()}")
    
    # Para séries sem modelo, calcular y_real agregado e preencher com valores indicativos
    if sem_modelo.any():
        # Calcular y_real agregado para séries sem modelo
        col_amount = cfg.col_amount
        df_sem_modelo = df_with_scores[sem_modelo].copy()
        agg_sem_modelo = df_sem_modelo.groupby(['mes', 'nome_lotacao', 'destino'])[col_amount].sum().reset_index()
        agg_sem_modelo.columns = ['mes', 'nome_lotacao', 'destino', 'y_real_calc']
        
        # Merge de volta
        df_with_scores = df_with_scores.merge(
            agg_sem_modelo, 
            on=['mes', 'nome_lotacao', 'destino'],
            how='left'
        )
        
        # Preencher valores para séries sem modelo
        df_with_scores.loc[sem_modelo, 'y_real'] = df_with_scores.loc[sem_modelo, 'y_real_calc']
        df_with_scores.loc[sem_modelo, 'y_prev'] = 0.0  # Sem previsão
        df_with_scores.loc[sem_modelo, 'err_rel'] = 0.0
        df_with_scores.loc[sem_modelo, 'z_score'] = 0.0
        df_with_scores.loc[sem_modelo, 'nivel_anomalia'] = 'não verificado'
        df_with_scores.loc[sem_modelo, 'anomalia_binaria'] = 0.0
        
        # Remover coluna temporária
        df_with_scores = df_with_scores.drop(columns=['y_real_calc'], errors='ignore')
    
    # Preencher NaN restantes (caso existam)
    df_with_scores['anomalia_binaria'] = df_with_scores['anomalia_binaria'].fillna(0)
    df_with_scores['nivel_anomalia'] = df_with_scores['nivel_anomalia'].fillna('normal')
    df_with_scores['y_real'] = df_with_scores['y_real'].fillna(0)
    df_with_scores['y_prev'] = df_with_scores['y_prev'].fillna(0)
    df_with_scores['err_rel'] = df_with_scores['err_rel'].fillna(0)
    df_with_scores['z_score'] = df_with_scores['z_score'].fillna(0)
    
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
