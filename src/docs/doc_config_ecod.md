# doc_config_ecod.md

Última versão em: 28/09/2026

## Configuração - ECOD

### Contexto

Parametros do detector ECOD (Empirical Cumulative Distribution Outlier Detection), incluindo features escalares, cap de treino e controle numerico.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| ECOD_CONTAMINATION | 0.0441 (calibrado; padrão inicial 0.0025) | taxa alvo de anomalias | maior -> mais atipicos | valor calibrado pelo fluxo analyze/set_contamination | PYOD DEVELOPERS. pyod.models.ecod.ECOD. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.ecod.ECOD>. Acesso em: 15 mar. 2026. |
| ECOD_TRAINING_ROWS_CAP | 1000000 | limite de treino | maior -> maior custo | cap para operação estavel | Decisão de dominio no config.py |
| ECOD_SCORE_BATCH_SIZE | 250000 | lote de inferencia | maior -> maior pico de memoria | balanceio throughput/memoria | Decisão de dominio no config.py |
| ECOD_RANDOM_STATE | 67 (= RANDOM_SEED) | reproducibilidade | muda amostra sob cap | auditoria exige repetibilidade | SCIKIT-LEARN DEVELOPERS. Controlling randomness. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026. |
| ECOD_ZERO_VARIANCE_EPSILON | 1e-12 | filtro de variância zero | maior -> exclui mais colunas | evita instabilidade em colunas constantes | Decisão de dominio no config.py |
| ECOD_FEATURE_COLUMNS | ['mont_mi_z', 'tipo_doc_hot', 'dias_ultimo', 'e_primeiro', 'log1p_var_median_3m'] | lista de entrada do modelo | altera espaco de score | sem sin_data/cos_data: a cauda da ECDF da codificacao ciclica gera falso positivo sazonal na virada de trimestre (doc_model_ecod, secao 9.2) | src/config.py |
| ECOD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de drift de threshold treino vs teste | maior -> menos alertas | governança operacional | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes em contamination, features, epsilon ou cap exigem reexecucao completa de src/models/_ecod.py.
2. Alteracao de score batch exige nova execução de inferencia para atualizar saídas.
3. Fluxo recomendado para contamination: 0,25% inicial -> src/analyze_contamination.py -> src/set_contamination.py (elbow) -> reexecucao.
