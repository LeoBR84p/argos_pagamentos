"""
Script para análise detalhada de anomalias detectadas por múltiplos modelos.
VERSÃO 2 - Melhorada com análise SHAP mais robusta

Funcionalidades:
1. Filtra registros com anomaly_count > 3 (apontados por 4 ou mais modelos)
2. Identifica os motivos usando análise SHAP de AE e TCN
3. Calcula média de pagamentos por período (unidade_lotacao, destino, mês) no treino
4. Calcula frequência de pagamentos nos últimos 12 meses
5. Gera relatório detalhado com explicações
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

INPUT_DIR = Path('input')
OUTPUT_DIR = Path('output')
BASE_DATA_FILE = INPUT_DIR / 'basepagamentos.csv'
ANOMALIES_FILE = OUTPUT_DIR / 'foco_atual_anomalias.csv'
OUTPUT_REPORT = OUTPUT_DIR / 'anomalias_detalhadas_com_motivos.csv'

# Períodos
TRAIN_START = pd.to_datetime('2025-01-01')
TRAIN_END = pd.to_datetime('2025-12-31')
LOOKBACK_MONTHS = 12

# Colunas de features para análise (sem SHAP)
FEATURE_COLS_AE = [
    'days_since_last_payment_ae',
    'days_since_penultimate_payment_ae',
    'day_of_month_regularity_ae',
    'deviation_from_monthly_ae',
    'deviation_from_weekly_ae',
    'amount_z_score_ae',
    'ratio_to_last_amount_ae',
    'coefficient_of_variation_amount_ae',
    'is_new_destination_ae',
    'total_payments_to_dest_so_far_ae',
    'doc_manual_ae',
    'doc_auto_ae'
]

FEATURE_COLS_TCN = [
    'shap_days_since_last_payment_tcn',
    'shap_days_since_penultimate_payment_tcn',
    'shap_day_of_month_regularity_tcn',
    'shap_deviation_from_monthly_tcn',
    'shap_deviation_from_weekly_tcn',
    'shap_amount_z_score_tcn',
    'shap_ratio_to_last_amount_tcn',
    'shap_coefficient_of_variation_amount_tcn',
    'shap_is_new_destination_tcn',
    'shap_total_payments_to_dest_so_far_tcn',
    'shap_doc_manual_tcn',
    'shap_doc_auto_tcn'
]

# ============================================================================
# FUNÇÕES UTILITÁRIAS
# ============================================================================

def clean_feature_name(col_name: str) -> str:
    """Remove prefixos de modelo da coluna."""
    name = col_name.replace('shap_', '').replace('_ae', '').replace('_tcn', '')
    # Converter snake_case para Title Case
    return name.replace('_', ' ').title()

def to_float(val) -> float:
    """Converte valor para float, lidando com formato brasileiro (virgula)."""
    try:
        if pd.isna(val):
            return np.nan
        return float(str(val).replace(',', '.'))
    except:
        return np.nan

def get_models_detected(row: pd.Series) -> List[str]:
    """Retorna lista de modelos que detectaram anomalia."""
    models = []
    if pd.notna(row.get('anomaly_label_ae')) and row['anomaly_label_ae'] == 1:
        models.append('Autoencoder')
    if pd.notna(row.get('anomaly_label_iso')) and row['anomaly_label_iso'] == 1:
        models.append('Isolation Forest')
    if pd.notna(row.get('anomaly_label_tcn')) and row['anomaly_label_tcn'] == 1:
        models.append('TCN')
    if pd.notna(row.get('anomaly_label_dq')) and row['anomaly_label_dq'] == 1:
        models.append('Dist. Quartil')
    return models

def get_shap_scores(row: pd.Series) -> Dict[str, float]:
    """Retorna dicionário com scores de anomalia por modelo."""
    scores = {}
    try:
        if pd.notna(row.get('anomaly_score_ae')):
            val = str(row['anomaly_score_ae']).replace(',', '.')
            scores['AE'] = float(val)
    except:
        pass
    try:
        if pd.notna(row.get('anomaly_score_tcn')):
            val = str(row['anomaly_score_tcn']).replace(',', '.')
            scores['TCN'] = float(val)
    except:
        pass
    try:
        if pd.notna(row.get('anomaly_score_iso')):
            val = str(row['anomaly_score_iso']).replace(',', '.')
            scores['ISO'] = float(val)
    except:
        pass
    try:
        if pd.notna(row.get('anomaly_score_dq')):
            val = str(row['anomaly_score_dq']).replace(',', '.')
            scores['DQ'] = float(val)
    except:
        pass
    return scores

def analyze_reasons(row: pd.Series) -> str:
    """
    Cria uma descrição dos motivos da anomalia.
    Estratégia: Use features anômolas, SHAP values, e modelos detectados.
    """
    reasons = []
    
    # 1. Modelos que detectaram
    models = get_models_detected(row)
    if models:
        reasons.append(f"[OK] Detectado por: {', '.join(models)}")
    
    # 2. Scores
    scores = get_shap_scores(row)
    if scores:
        score_str = " | ".join([f"{k}: {v:.2f}" for k, v in scores.items()])
        reasons.append(f"[OK] Scores: {score_str}")
    
    # 3. Análise de features anômalas
    anomalies = []
    
    # Dias desde último pagamento
    days = to_float(row.get('days_since_last_payment_ae'))
    if not np.isnan(days):
        if days > 200:
            anomalies.append(f"Intervalo muito longo: {days:.0f} dias desde último pagamento")
        elif days > 100:
            anomalies.append(f"Intervalo aumentado: {days:.0f} dias desde último pagamento")
    
    # Amount z-score
    z_score = to_float(row.get('amount_z_score_ae'))
    if not np.isnan(z_score):
        if z_score > 3:
            anomalies.append(f"Valor extremamente alto (z-score: {z_score:.2f})")
        elif z_score > 2:
            anomalies.append(f"Valor muito alto (z-score: {z_score:.2f})")
        elif z_score < -2:
            anomalies.append(f"Valor muito baixo (z-score: {z_score:.2f})")
    
    # Novo destino
    is_new = to_float(row.get('is_new_destination_ae'))
    if not np.isnan(is_new) and int(is_new) == 1:
        anomalies.append("Novo destino (nunca foi pagado antes)")
    
    # Ratio para último pagamento
    ratio = to_float(row.get('ratio_to_last_amount_ae'))
    if not np.isnan(ratio):
        if ratio > 2:
            anomalies.append(f"Valor {ratio:.1f}x maior que último pagamento")
        elif ratio > 1.5:
            anomalies.append(f"Valor {ratio:.1f}x maior que último pagamento")
        elif ratio < 0.5:
            anomalies.append(f"Valor significativamente menor que último pagamento")
    
    # Desvio padrão alto
    cv = to_float(row.get('coefficient_of_variation_amount_ae'))
    if not np.isnan(cv) and cv > 1:
        anomalies.append("Variabilidade muito alta nos valores anteriores")
    
    # Desvios de frequência
    dev_monthly = to_float(row.get('deviation_from_monthly_ae'))
    if not np.isnan(dev_monthly) and dev_monthly > 50:
        anomalies.append(f"Desvio grande na frequência mensal ({dev_monthly:.0f} dias)")
    
    if anomalies:
        reasons.append("[OK] Motivos identificados:")
        for anom in anomalies:
            reasons.append(f"  - {anom}")
    else:
        reasons.append("[OK] Motivos: Padrão anômalo identificado pelos modelos")
    
    return '\n'.join(reasons)

# ============================================================================
# CARREGAMENTO E PROCESSAMENTO DE DADOS
# ============================================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega arquivos de anomalias e base de pagamentos."""
    logger.info("Carregando arquivos...")
    
    # Carregar anomalias
    df_anomalies = pd.read_csv(ANOMALIES_FILE, sep=';')
    logger.info(f"Anomalias carregadas: {len(df_anomalies)} registros")
    
    # Converter id para int
    df_anomalies['id'] = pd.to_numeric(df_anomalies['id'], errors='coerce')
    
    # Converter data_lancto para datetime
    df_anomalies['data_lancto'] = pd.to_datetime(
        df_anomalies['data_lancto'],
        format='%d/%m/%Y %H:%M',
        errors='coerce'
    )
    
    # Carregar base de pagamentos
    df_base = pd.read_csv(BASE_DATA_FILE, sep=';', low_memory=False)
    logger.info(f"Base de pagamentos carregada: {len(df_base)} registros")
    
    # Converter id para int
    df_base['id'] = pd.to_numeric(df_base['id'], errors='coerce')
    
    # Converter data_lancto para datetime
    df_base['data_lancto'] = pd.to_datetime(
        df_base['data_lancto'],
        format='%d/%m/%Y %H:%M',
        errors='coerce'
    )
    
    # Converter mont_mi para numeric
    if 'mont_mi' in df_base.columns:
        df_base['mont_mi'] = pd.to_numeric(
            df_base['mont_mi'].astype(str).str.replace('.', '').str.replace(',', '.'),
            errors='coerce'
        )
    
    # Fazer merge das anomalias com base para obter mont_mi
    merge_cols = ['id', 'mont_mi']
    base_subset = df_base[merge_cols].copy()
    base_subset = base_subset.dropna(subset=['id'])
    
    df_anomalies = df_anomalies.merge(
        base_subset,
        on='id',
        how='left',
        suffixes=('', '_base')
    )
    
    # Usar mont_mi_base se mont_mi estiver vazio
    if 'mont_mi_base' in df_anomalies.columns:
        df_anomalies['mont_mi'] = df_anomalies['mont_mi'].fillna(df_anomalies['mont_mi_base'])
        df_anomalies = df_anomalies.drop(columns=['mont_mi_base'])
    
    return df_anomalies, df_base

def filter_high_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra registros com anomaly_count > 3."""
    filtered = df[df['anomaly_count'] > 3].copy()
    logger.info(f"Registros com anomaly_count > 3: {len(filtered)}")
    return filtered

def calculate_monthly_average(
    df_base: pd.DataFrame,
    unidade: str,
    destino: str,
    start_date: pd.Timestamp = TRAIN_START,
    end_date: pd.Timestamp = TRAIN_END
) -> float:
    """Calcula a média de pagamentos para uma unidade e destino específicos."""
    
    # Lidar com NaN
    if pd.isna(unidade) or pd.isna(destino):
        return 0.0
    
    mask = (
        (df_base['nome_lotacao'] == unidade) &
        (df_base['destino'] == destino) &
        (df_base['data_lancto'] >= start_date) &
        (df_base['data_lancto'] <= end_date)
    )
    
    subset = df_base[mask]
    if len(subset) == 0:
        return 0.0
    
    # Calcular média mensal
    subset_copy = subset.copy()
    subset_copy['ano_mes'] = subset_copy['data_lancto'].dt.to_period('M')
    monthly_sums = subset_copy.groupby('ano_mes')['mont_mi'].sum()
    
    if len(monthly_sums) == 0:
        return 0.0
    
    return float(monthly_sums.mean())

def calculate_frequency_last_months(
    df_base: pd.DataFrame,
    unidade: str,
    destino: str,
    reference_date: pd.Timestamp,
    months: int = 12
) -> Dict:
    """Calcula frequência de pagamentos nos últimos N meses."""
    
    # Lidar com NaN
    if pd.isna(unidade) or pd.isna(destino):
        return {
            'total_pagamentos': 0,
            'valor_total': 0.0,
            'meses_com_pagamento': 0,
            'frequencia_media': 0.0
        }
    
    start_date = reference_date - timedelta(days=months * 30)
    
    mask = (
        (df_base['nome_lotacao'] == unidade) &
        (df_base['destino'] == destino) &
        (df_base['data_lancto'] >= start_date) &
        (df_base['data_lancto'] <= reference_date)
    )
    
    subset = df_base[mask]
    total_payments = len(subset)
    total_amount = subset['mont_mi'].sum() if len(subset) > 0 else 0.0
    
    # Distribuição por mês
    if len(subset) > 0:
        subset_copy = subset.copy()
        subset_copy['ano_mes'] = subset_copy['data_lancto'].dt.to_period('M')
        monthly_counts = subset_copy.groupby('ano_mes').size()
        months_with_payment = len(monthly_counts)
    else:
        months_with_payment = 0
    
    return {
        'total_pagamentos': total_payments,
        'valor_total': float(total_amount),
        'meses_com_pagamento': months_with_payment,
        'frequencia_media': total_payments / months if total_payments > 0 else 0.0
    }

# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================

def main():
    """Executa a análise completa."""
    logger.info("Iniciando análise de anomalias detalhada (versão 2)...")
    
    # Carregar dados
    df_anomalies, df_base = load_data()
    
    # Filtrar anomalias com score > 3
    df_filtered = filter_high_anomalies(df_anomalies)
    
    if len(df_filtered) == 0:
        logger.warning("Nenhum registro com anomaly_count > 3 encontrado")
        return
    
    # Preparar resultado
    result_data = []
    
    for idx, row in df_filtered.iterrows():
        unidade = row['nome_lotacao']
        destino = row['destino']
        data_lancto = row['data_lancto']
        
        logger.info(f"Processando {idx}: {unidade} -> {destino} ({data_lancto.date()})")
        
        # Calcular métricas
        media_mensal = calculate_monthly_average(df_base, unidade, destino)
        freq_info = calculate_frequency_last_months(df_base, unidade, destino, data_lancto)
        
        # Analisar motivos
        motivos = analyze_reasons(row)
        
        # Compilar resultado
        result_data.append({
            'id': int(row['id']) if pd.notna(row['id']) else None,
            'emp': row.get('emp', ''),
            'no_doc': row.get('no_doc', ''),
            'nome_lotacao': unidade if pd.notna(unidade) else 'NÃO INFORMADO',
            'destino': destino if pd.notna(destino) else 'NÃO INFORMADO',
            'data_lancto': row['data_lancto'],
            'anomaly_count': int(row['anomaly_count']),
            'mont_mi': to_float(row.get('mont_mi', 0)),
            'media_mensal_treino': media_mensal,
            'desvio_valor_mensal': f"{((to_float(row.get('mont_mi', 0)) / media_mensal - 1) * 100):.1f}%" 
                if media_mensal > 0 and pd.notna(row.get('mont_mi')) else "N/A",
            'pgtos_ultimos_12m': freq_info['total_pagamentos'],
            'meses_com_pagamento': freq_info['meses_com_pagamento'],
            'valor_total_12m': freq_info['valor_total'],
            'frequencia_media_12m': f"{freq_info['frequencia_media']:.2f}",
            'motivos_anomalia': motivos,
        })
    
    # Criar DataFrame resultado
    df_result = pd.DataFrame(result_data)
    
    # Salvar resultado
    df_result.to_csv(OUTPUT_REPORT, sep=';', index=False, encoding='utf-8')
    logger.info(f"Relatório salvo em: {OUTPUT_REPORT}")
    
    # Exibir resumo
    print("\n" + "="*100)
    print("ANÁLISE DETALHADA DE ANOMALIAS - Registros com 4+ Modelos Detectando")
    print("="*100)
    print(f"\nTotal de registros analisados: {len(df_result)}\n")
    
    for idx, row in df_result.iterrows():
        print(f"\n{'-'*100}")
        print(f"[{idx + 1}] ID: {row['id']} | Período: {row['data_lancto'].strftime('%d/%m/%Y')}")
        print(f"    Unidade: {row['nome_lotacao']} > Destino: {row['destino']}")
        print(f"    Valor: R$ {row['mont_mi']:.2f} | Anomalias detectadas: {row['anomaly_count']} modelos")
        print(f"\n    Contexto Histórico:")
        print(f"      - Média mensal no período de treino: R$ {row['media_mensal_treino']:.2f}")
        print(f"      - Desvio do valor: {row['desvio_valor_mensal']}")
        print(f"      - Pagamentos últimos 12 meses: {row['pgtos_ultimos_12m']} em {row['meses_com_pagamento']} meses")
        if row['valor_total_12m'] > 0:
            print(f"      - Valor total (12m): R$ {row['valor_total_12m']:.2f}")
        
        print(f"\n    Análise:")
        for line in row['motivos_anomalia'].split('\n'):
            print(f"      {line}")
    
    print(f"\n{'='*100}")
    logger.info("Análise concluída com sucesso!")

if __name__ == '__main__':
    main()
