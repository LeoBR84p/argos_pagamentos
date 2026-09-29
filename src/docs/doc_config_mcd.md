# doc_config_mcd.md

Última versão em: 28/09/2026

## Configuração - MCD

### Contexto

Parametros do detector MCD (Minimum Covariance Determinant), com controle de contaminação, tamanho de treino e estabilidade de threshold.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| MCD_CONTAMINATION | 0.0283 (calibrado; padrão inicial 0.0025) | taxa alvo inicial | maior -> mais atipicos | valor calibrado pelo fluxo analyze/set_contamination | PYOD DEVELOPERS. pyod.models.mcd.MCD. <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.mcd.MCD>. Acesso em: 15 mar. 2026. |
| MCD_SUPPORT_FRACTION | None | fração robusta de suporte; None = ~(n+p+1)/2 (ponto de ruptura máximo) | valores maiores REDUZEM a tolerância a contaminação (requer retreino) | default do metodo no pacote | PYOD doc MCD |
| MCD_STORE_PRECISION | True | persistir precisão/covariancia | True aumenta rastreabilidade | diagnostico numerico requerido | PYOD doc MCD |
| MCD_SCORE_BATCH_SIZE | 250000 | lote de score | maior -> maior memoria | equilibrio operacional | Decisão de dominio |
| MCD_TRAINING_ROWS_CAP | 100000 | limite de treino | maior -> custo alto em covariancia | cap para viabilidade | Decisão de dominio no config.py |
| MCD_RANDOM_STATE | 67 (= RANDOM_SEED) | reproducibilidade | muda downsample | auditoria | scikit-learn randomness |
| MCD_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de estabilidade | maior -> menos alertas | monitoramento de drift | Decisão de dominio |

### Como modificar com segurança

1. Alteracoes em contamination/support_fraction/store_precision/cap exigem retreino em src/models/_mcd.py.
2. Alteracao de score_batch_size exige nova inferencia.
3. Fluxo contamination: 0,25% -> src/analyze_contamination.py -> src/set_contamination.py -> reexecucao.
