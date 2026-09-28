# doc_artifacts_transversais.md

Última versão em: 28/09/2026

## 1. Objetivo

Documentar artifacts compartilhados entre multiplos modelos no estado real atual.

## 2. dict_iqr.json

### 2.1 Uso

- Classificação do detector IQR.
- Enriquecimento de avg/median nos demais modelos.

### 2.2 Schema as-is observado

Campos de topo:

- feature
- period.start_train
- period.end_train
- iqr_multiplier
- rows
- rows_tipo_doc

Campos por linha em rows:

- destino
- area_depto
- sign
- iqr
- lower_bound
- upper_bound
- avg
- median

Campos por linha em rows_tipo_doc:

- tipo_doc
- sign
- iqr
- lower_bound
- upper_bound
- avg
- median

## 3. ruler.json

### 3.1 Uso

Regua de padronizacao de magnitude usada em features.py:

- salvar mean/std no treino
- reaplicar no score para montar mont_mi_z

### 3.2 Schema as-is observado

- feature (`mont_mi_w`)
- mean
- std
- applied_to (`mont_mi_z` <- `mont_mi`, `mont_mi_wz` <- `mont_mi_w`)
- fit_panel (`painel_train`)
- winsorization (cortes por `tipo_doc`, informativos; o score não winsoriza)

Nota: dict_iqr.json e ruler.json sao artifacts distintos e ambos ativos.

## 4. Dicts de embedding

### 4.1 Families ativas

- AE: dict_account_autoencoder.json (destino), dict_unit_autoencoder.json (area_depto)
- IK: dict_destino_ik.json, dict_area_depto_ik.json
- TCN: dict_account_tcnautoencoder.json (destino), dict_unit_tcnautoencoder.json (area_depto)

### 4.2 Schema comum observado

- embedding_dim
- embedding_type
- category_to_vector

Tokens esperados no runtime:

- OOV
- AUTO

## 5. ik_meta.json

Campos principais observados:

- trained_at
- config (ik_embedding_dim, ik_n_estimators, ik_psi, ik_random_state, ik_min_lancamentos)
- accounts = destinos (n_included, n_excluded_rare, svd_explained_variance, knn_overlap_at_10, quality_ok, output_path)
- units = area_depto (idem)
- execution_context
- next_step

## 6. result_benford.json

Uso:

- resultado da análise Benford classica (modulo `_benford.py`)
- artefato forense estrutural, fora da pontuacao do ensemble

Schema (score_only_schema_version=1):

- envelope: score_only_schema_version, created_at, train_window, contagens, benford_min_n, groups
- groups: por (emp, tipo_doc), com blocos por teste (1, 2, 12)
- campos por teste: n, df, calc_x2, x2_0.01, x2_0.05, mad, mad_result, freq_real
- contem so dados de START_TRAIN..END_TRAIN; o score (output/benford_score.json) e comparado a esta referencia

## 7. Arrays .npy do TCN

Arquivos observados:

- `*_train_dense.npy`, `*_test_dense.npy`, `*_score_dense.npy`
- `*_train_scalar_dense.npy`, `*_test_scalar_dense.npy`, `*_score_scalar_dense.npy`
- `*_train_account_idx.npy`, `*_test_account_idx.npy`, `*_score_account_idx.npy` (índices de destino)
- `*_train_unit_idx.npy`, `*_test_unit_idx.npy`, `*_score_unit_idx.npy` (índices de area_depto)

Uso:

- cache/intermediario de pipeline temporal no tcnautoencoder.

## 8. Inconsistências as-is relevantes

1. Convivencia AE + IK e intencional no estado atual: cada autoencoder treina seus próprios dicts; IF/EIF/kNN/LOF usam os dicts IK.
2. result_benford.json tem schema operacional proprio, diferente de modelos teoricos mais amplos com summary unificado.
