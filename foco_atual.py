# %% 
import pandas as pd
import os
import numpy as np

# Path current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

csv_path_input = os.path.join(current_dir, 'input', 'basepagamentos.csv')
csv_path_output_ae = os.path.join(current_dir, 'output', 'ae_pagamentos_anomalias.csv')
csv_path_output_tcn = os.path.join(current_dir, 'output', 'tcn_pagamentos_anomalias.csv')
csv_path_output_dq = os.path.join(current_dir, 'output', 'dq_pagamentos_anomalias.csv')
csv_path_output_iso = os.path.join(current_dir, 'output', 'iso_pagamentos_anomalias.csv')
csv_path_output_sarima = os.path.join(current_dir, 'output', 'sarima_pagamentos_anomalias.csv')


# Carregar dados do CSV
df_input = pd.read_csv(csv_path_input, sep=';', encoding='utf-8')
df_ae = pd.read_csv(csv_path_output_ae, sep=';', encoding='utf-8')
df_tcn = pd.read_csv(csv_path_output_tcn, sep=';', encoding='utf-8')
df_dq = pd.read_csv(csv_path_output_dq, sep=';', encoding='utf-8')
df_iso = pd.read_csv(csv_path_output_iso, sep=';', encoding='utf-8')
df_sarima = pd.read_csv(csv_path_output_sarima, sep=';', encoding='utf-8')

print(df_input.dtypes)
"""
print('BASEPAGAMENTOS\n', df_input.dtypes)
print('\nAE_PAGAMENTOS_ANOMALIAS\n', df_ae.dtypes)
print('\nTCN_PAGAMENTOS\n', df_tcn.dtypes)
print('\nDQ_PAGAMENTOS\n', df_dq.dtypes)
print('\nISO_PAGAMENTOS\n', df_iso.dtypes)
print('\nSARIMA_PAGAMENTOS\n', df_sarima.dtypes)
"""

# Selecionar colunas relevantes para o JOIN
df_input = df_input[['id', 'emp', 'no_doc', 'mont_mi', 'doc_tipo', 'data_lancto', 'destino', 'nome_lotacao']]
df_ae = df_ae[['id', 'emp', 'no_doc', 'anomaly_label', 'anomaly_score', 'days_since_last_payment', 'shap_days_since_last_payment', 'days_since_penultimate_payment', 'shap_days_since_penultimate_payment', 'day_of_month_regularity', 'shap_day_of_month_regularity', 'deviation_from_monthly', 'shap_deviation_from_monthly', 'deviation_from_weekly', 'shap_deviation_from_weekly', 'amount_z_score', 'shap_amount_z_score', 'ratio_to_last_amount', 'shap_ratio_to_last_amount', 'coefficient_of_variation_amount', 'shap_coefficient_of_variation_amount', 'is_new_destination', 'shap_is_new_destination', 'total_payments_to_dest_so_far', 'shap_total_payments_to_dest_so_far', 'doc_manual', 'shap_doc_manual', 'doc_auto', 'shap_doc_auto']]
df_tcn = df_tcn[['id', 'emp', 'no_doc', 'is_anomaly', 'anomaly_score', 'shap_days_since_last_payment', 'shap_days_since_penultimate_payment', 'shap_day_of_month_regularity', 'shap_deviation_from_monthly', 'shap_deviation_from_weekly', 'shap_amount_z_score', 'shap_ratio_to_last_amount', 'shap_coefficient_of_variation_amount', 'shap_is_new_destination', 'shap_total_payments_to_dest_so_far', 'shap_doc_manual', 'shap_doc_auto']]
df_dq = df_dq[['id', 'emp', 'no_doc', 'anomaly_label', 'anomaly_score', 'lower_bound', 'upper_bound']]
df_iso = df_iso[['id', 'emp', 'no_doc', 'anomaly_label', 'anomaly_score']]
df_sarima = df_sarima[['id', 'emp', 'no_doc', 'anomalia_binaria', 'nivel_anomalia', 'y_prev', 'err_rel', 'z_score']]

# renomear colunas para evitar conflitos durante o JOIN
# renomear colunas para evitar conflitos durante o JOIN
df_ae = df_ae.rename(columns={'anomaly_label': 'anomaly_label_ae', 'anomaly_score': 'anomaly_score_ae', 'days_since_last_payment': 'days_since_last_payment_ae', 'shap_days_since_last_payment': 'shap_days_since_last_payment_ae', 'days_since_penultimate_payment': 'days_since_penultimate_payment_ae', 'shap_days_since_penultimate_payment': 'shap_days_since_penultimate_payment_ae', 'day_of_month_regularity': 'day_of_month_regularity_ae', 'shap_day_of_month_regularity': 'shap_day_of_month_regularity_ae', 'deviation_from_monthly': 'deviation_from_monthly_ae', 'shap_deviation_from_monthly': 'shap_deviation_from_monthly_ae', 'deviation_from_weekly': 'deviation_from_weekly_ae', 'shap_deviation_from_weekly': 'shap_deviation_from_weekly_ae', 'amount_z_score': 'amount_z_score_ae', 'shap_amount_z_score': 'shap_amount_z_score_ae', 'ratio_to_last_amount': 'ratio_to_last_amount_ae', 'shap_ratio_to_last_amount': 'shap_ratio_to_last_amount_ae', 'coefficient_of_variation_amount': 'coefficient_of_variation_amount_ae', 'shap_coefficient_of_variation_amount': 'shap_coefficient_of_variation_amount_ae', 'is_new_destination': 'is_new_destination_ae', 'shap_is_new_destination': 'shap_is_new_destination_ae', 'total_payments_to_dest_so_far': 'total_payments_to_dest_so_far_ae', 'shap_total_payments_to_dest_so_far': 'shap_total_payments_to_dest_so_far_ae', 'doc_manual': 'doc_manual_ae', 'shap_doc_manual': 'shap_doc_manual_ae', 'doc_auto': 'doc_auto_ae', 'shap_doc_auto': 'shap_doc_auto_ae'})
df_tcn = df_tcn.rename(columns={'is_anomaly': 'anomaly_label_tcn', 'anomaly_score': 'anomaly_score_tcn', 'shap_days_since_last_payment': 'shap_days_since_last_payment_tcn', 'shap_days_since_penultimate_payment': 'shap_days_since_penultimate_payment_tcn', 'shap_day_of_month_regularity': 'shap_day_of_month_regularity_tcn', 'shap_deviation_from_monthly': 'shap_deviation_from_monthly_tcn', 'shap_deviation_from_weekly': 'shap_deviation_from_weekly_tcn', 'shap_amount_z_score': 'shap_amount_z_score_tcn', 'shap_ratio_to_last_amount': 'shap_ratio_to_last_amount_tcn', 'shap_coefficient_of_variation_amount': 'shap_coefficient_of_variation_amount_tcn', 'shap_is_new_destination': 'shap_is_new_destination_tcn', 'shap_total_payments_to_dest_so_far': 'shap_total_payments_to_dest_so_far_tcn', 'shap_doc_manual': 'shap_doc_manual_tcn', 'shap_doc_auto': 'shap_doc_auto_tcn'})
df_dq = df_dq.rename(columns={'anomaly_label': 'anomaly_label_dq', 'anomaly_score': 'anomaly_score_dq'})
df_iso = df_iso.rename(columns={'anomaly_label': 'anomaly_label_iso', 'anomaly_score': 'anomaly_score_iso'})

# IMPORTANTE: Filtrar SARIMA para anomalias ANTES de renomear as colunas
df_sarima_anomalias_only = df_sarima[df_sarima['nivel_anomalia'] == 'anomalia'].copy()
# Remover a coluna nivel_anomalia antes de renomear
df_sarima_anomalias_only = df_sarima_anomalias_only.drop(columns=['nivel_anomalia'])
df_sarima_anomalias_only = df_sarima_anomalias_only.rename(columns={'anomalia_binaria': 'anomaly_label_sarima', 'y_prev': 'y_prev_sarima', 'err_rel': 'err_rel_sarima', 'z_score': 'z_score_sarima'})
df_sarima = df_sarima_anomalias_only

# CORREÇÃO: Pegar todos os IDs únicos dos modelos (ao invés de partir de df_input que perde anomalias)
df_all_ids = pd.concat([
    df_ae[['id', 'emp', 'no_doc']], 
    df_tcn[['id', 'emp', 'no_doc']], 
    df_dq[['id', 'emp', 'no_doc']], 
    df_iso[['id', 'emp', 'no_doc']],
    df_sarima[['id', 'emp', 'no_doc']]
], ignore_index=True).drop_duplicates()

print(f"\nDados carregados com sucesso!")
print(f"  - Total de IDs únicos (UNION de todos os modelos): {len(df_all_ids)}")

# Preparar df_input: manter apenas colunas relevantes e dropar duplicatas por ID
df_input_clean = df_input[['id', 'emp', 'no_doc', 'mont_mi', 'doc_tipo', 'data_lancto', 'destino', 'nome_lotacao']].drop_duplicates(subset=['id', 'emp', 'no_doc'])

# JOIN dos dataframes com base nas colunas 'id', 'emp', 'no_doc'.
# Começa com todos os IDs dos modelos, depois traz dados de df_input e cada modelo
df_join = df_all_ids.merge(df_input_clean, on=['id', 'emp', 'no_doc'], how='left')
df_join = df_join.merge(df_ae, on=['id', 'emp', 'no_doc'], how='left')
df_join = df_join.merge(df_tcn, on=['id', 'emp', 'no_doc'], how='left')
df_join = df_join.merge(df_dq, on=['id', 'emp', 'no_doc'], how='left')
df_join = df_join.merge(df_iso, on=['id', 'emp', 'no_doc'], how='left')
df_join = df_join.merge(df_sarima, on=['id', 'emp', 'no_doc'], how='left')

# Exibir o resultado do JOIN
print('\nJOIN RESULTADO (primeiros 5):')
print(df_join.head())

# CORREÇÃO: Filtrar anomalias com as FLAGS CORRETAS de cada modelo
# Uma anomalia é qualquer registro que foi detectado por pelo menos UM modelo
# (ou seja, tem valor não-NaN em pelo menos uma coluna de anomaly_label)
df_anomalies = df_join[
    (df_join['anomaly_label_ae'].notna()) | 
    (df_join['anomaly_label_tcn'].notna()) | 
    (df_join['anomaly_label_dq'].notna()) | 
    (df_join['anomaly_label_iso'].notna()) | 
    (df_join['anomaly_label_sarima'].notna())
].copy()

print(f'Total de anomalias detectadas: {len(df_anomalies)}')

# CORREÇÃO: Contar anomalias com as flags corretas de cada modelo
# Contar como 1 cada vez que há dado detectado (não é NaN)
df_anomalies['anomaly_count'] = (
    (df_anomalies['anomaly_label_ae'].notna()).astype(int) + 
    (df_anomalies['anomaly_label_tcn'].notna()).astype(int) + 
    (df_anomalies['anomaly_label_dq'].notna()).astype(int) + 
    (df_anomalies['anomaly_label_iso'].notna()).astype(int) +  
    (df_anomalies['anomaly_label_sarima'].notna()).astype(int)
)

# drop de colunas vazias
df_anomalies = df_anomalies.dropna(axis=1, how='all')

# NOVO: Reorganizar colunas na ordem desejada
# 1. Colunas base: id, emp, no_doc, nome_lotacao, destino, data_lancto, anomaly_count
base_cols = ['id', 'emp', 'no_doc', 'nome_lotacao', 'destino', 'data_lancto', 'anomaly_count']

# 2. Colunas de cada modelo (separadas por sufixo)
dq_cols = [col for col in df_anomalies.columns if col.endswith('_dq')]
iso_cols = [col for col in df_anomalies.columns if col.endswith('_iso')]
ae_cols = [col for col in df_anomalies.columns if col.endswith('_ae')]
tcn_cols = [col for col in df_anomalies.columns if col.endswith('_tcn')]
sarima_cols = [col for col in df_anomalies.columns if col.endswith('_sarima')]

# 3. Função para intercalar colunas shap e não-shap
def intercalar_shap(cols):
    """Intercala colunas shap e não-shap mantendo a ordem"""
    shap_cols = [c for c in cols if 'shap_' in c]
    non_shap_cols = [c for c in cols if 'shap_' not in c]
    
    resultado = []
    # Para cada coluna não-shap, adicionar a versão shap correspondente se existir
    for col in non_shap_cols:
        resultado.append(col)
        # Procurar coluna shap correspondente (shap_<nome_sem_shap>)
        base_name = col.replace('_ae', '').replace('_tcn', '').replace('_dq', '').replace('_iso', '')
        shap_col = f'shap_{base_name}_ae' if col.endswith('_ae') else f'shap_{base_name}_tcn'
        if shap_col in shap_cols:
            resultado.append(shap_col)
            shap_cols.remove(shap_col)
    
    # Adicionar qualquer coluna shap que sobrou
    resultado.extend(shap_cols)
    return resultado

# 4. Intercalar colunas de AE e TCN
ae_cols_ordered = intercalar_shap(ae_cols)
tcn_cols_ordered = intercalar_shap(tcn_cols)

# 5. Montar ordem final
cols_order = base_cols + dq_cols + iso_cols + ae_cols_ordered + tcn_cols_ordered + sarima_cols

# Selecionar apenas colunas que existem
cols_order = [col for col in cols_order if col in df_anomalies.columns]

# Aplicar reordenação
df_anomalies = df_anomalies[cols_order]

print("\n" + "="*80)
print("DISTRIBUIÇÃO DE ANOMALIAS POR NÍVEL DE CONSENSO:")
print("="*80)
consensus_dist = df_anomalies['anomaly_count'].value_counts().sort_index(ascending=False)
for n_models, count in consensus_dist.items():
    print(f"  {int(n_models)} modelo(s): {count} anomalias")
print(f"\nTotal de colunas no arquivo final: {len(df_anomalies.columns)}")
print("="*80 + "\n")

# NOVO: Converter para formato numérico brasileiro (vírgula como decimal)
df_to_save = df_anomalies.copy()

# Converter colunas numéricas: . → ,
for col in df_to_save.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns:
    df_to_save[col] = df_to_save[col].apply(
        lambda x: '' if pd.isna(x) else str(x).replace('.', ',')
    )

#salvar em arquivo CSV, separado por ';' e com encoding 'utf-8' (formato brasileiro)
output_path = os.path.join(current_dir, 'output', 'foco_atual_anomalias.csv')
df_to_save.to_csv(output_path, sep=';', encoding='utf-8', index=False)
