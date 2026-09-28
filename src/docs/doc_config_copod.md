# doc_config_copod.md

Última versão em: 28/09/2026

## Configuração - COPOD

### Contexto

Parametros do detector COPOD, com foco em controle de variância zero e cap de treino.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| COPOD_CONTAMINATION | 0.0325 (calibrado; padrão inicial 0.0025) | taxa alvo inicial | maior -> mais atipicos | valor calibrado pelo fluxo analyze/set_contamination | PYOD DEVELOPERS. pyod.models.copod.COPOD. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.copod.COPOD>. Acesso em: 15 mar. 2026. |
| COPOD_TRAINING_ROWS_CAP | 1000000 | limite de treino | maior -> maior custo | cap para estabilidade | Decisão de dominio no config.py |
| COPOD_ZERO_VARIANCE_EPSILON | 1e-12 (= ECOD_ZERO_VARIANCE_EPSILON) | remover variância zero | maior -> mais exclusao de colunas | evita ruido numerico | Decisão de dominio no config.py |
| COPOD_RANDOM_STATE | 67 (= RANDOM_SEED) | reproducibilidade de downsample | muda amostra sob cap | auditoria e repetibilidade | SCIKIT-LEARN random_state docs |
| COPOD_FEATURE_COLUMNS | 5 features (mont_mi_z, tipo_doc_hot, dias_ultimo, e_primeiro, log1p_var_median_3m) | lista de entrada do modelo (definida em src/models/_copod.py) | altera espaco de score; exige retreino (schema 4) | sem sin_data/cos_data: falso positivo sazonal na virada de trimestre (doc_model_copod, secao 9.3) | src/models/_copod.py |
| COPOD_SCORE_BATCH_SIZE | 250000 | lote de inferência | maior -> maior pico de memória | com a ECDF fixada no treino (EcdfOutlierScorer) o score não depende do lote | Comentário técnico em src/config.py |
| COPOD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de drift de threshold treino vs teste | maior -> menos alertas | governança operacional | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes em contamination, epsilon, random_state e cap exigem retreino completo em src/models/_copod.py.
2. Alteracao de COPOD_SCORE_BATCH_SIZE so afeta memoria/tempo da inferencia (ECDF fixada no treino).
3. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
