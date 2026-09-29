# doc_config_fastabod.md

Última versão em: 28/09/2026

## Configuração - FastABOD

### Contexto

Parametros do detector FastABOD (ABOD aproximado), com foco em vizinhanca local e controle de threshold de estabilidade.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| FABOD_CONTAMINATION | 0.0085 (calibrado; padrão inicial 0.0025) | taxa alvo inicial | maior -> mais atipicos | valor calibrado pelo fluxo analyze/set_contamination | PYOD DEVELOPERS. pyod.models.abod.ABOD. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.abod.ABOD>. Acesso em: 15 mar. 2026. |
| FABOD_N_NEIGHBORS | 10 | tamanho da vizinhanca angular | maior -> score mais suave | equilibrio custo/sensibilidade | PYOD doc ABOD |
| FABOD_METHOD | fast | modo aproximado | reduz custo vs ABOD completo | viavel para volume alto | PYOD doc ABOD |
| FABOD_ALGORITHM | brute | busca de vizinhos exata | custo proporcional a n x m | mesma escolha de KNN_ALGORITHM [VERIFICAR COM AUTOR] | scikit-learn Nearest Neighbors |
| FABOD_N_JOBS | N_JOBS (4 por padrão; CONTABIL_N_JOBS sobrescreve) | paralelismo | menor -> menos CPU | ver doc_config_global (N_JOBS) | scikit-learn Parallelism |
| FABOD_LEAF_SIZE | 30 | ajuste da estrutura de busca | altera custo de consulta | tuning padrão do projeto | scikit-learn neighbors |
| FABOD_SCORE_BATCH_SIZE | 250000 | lote de score | maior -> maior memoria | throughput/memoria | Decisão de dominio |
| FABOD_ABOD_BATCH_SIZE | 50000 | linhas por lote no cálculo vetorizado do ABOD | maior -> memória ~ lote x k x k x 8 B | só desempenho/memória | Comentário técnico em src/config.py |
| FABOD_TRAINING_ROWS_CAP | 20000 | cap de treino | maior -> custo muito elevado | ABOD e custoso em n grande | Decisão de dominio no config.py |
| FABOD_RANDOM_STATE | 67 (= RANDOM_SEED) | reproducibilidade | muda amostragem sob cap | rastreabilidade | scikit-learn randomness |
| FABOD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de delta de threshold | maior -> menos alertas | governança operacional | Decisão de dominio |

O FastABOD usa apenas as 7 features escalares (sem embeddings IK): segundo comentário de src/config.py, o sinal angular degrada no espaço com embeddings.

### Como modificar com segurança

1. Qualquer alteracao em n_neighbors/method/algorithm/cap exige retreino em src/models/_fastabod.py.
2. Alteracao de contamination exige recalibracao pelo fluxo analyze/set_contamination.
3. Reexecutar score apos ajuste de batch size.
