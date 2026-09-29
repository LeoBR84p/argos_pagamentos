# doc_config_benfordregression.md

Última versão em: 28/09/2026

## Configuração - BenfordRegression

### Contexto

Parametros do detector Benford adaptativo por regressao, que estima distribuições esperadas de digitos (1o e 2o) por grupo e marca desvio via MAD normalizado.

### Parâmetros

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| BENFORDREGRESSION_CONTAMINATION | 0.0078 (calibrado; padrão inicial 0.0025) | taxa alvo de atípicos | maior -> thresholds mais permissivos para anomalia | baseline da rodada | Decisão de dominio |
| BENFORDREGRESSION_MIN_LANCAMENTOS | 30 | mínimo por grupo para treino mensal | maior -> menos grupos treinados | estabilidade estatística das frequencias | Decisão de dominio |
| BENFORDREGRESSION_RIDGE_ALPHA | 1.0 | regularizacao do Ridge | maior -> maior viés e menor variância | baseline comparativo ao RF | sklearn Ridge |
| BENFORDREGRESSION_RF_N_ESTIMATORS | 200 | número de arvores | maior -> mais estabilidade, maior custo | robustez de previsão | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MAX_DEPTH | 8 | profundidade maxima RF | maior -> mais flexibilidade | controle de overfit/custo | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | 5 | mínimo por folha | maior -> suavizacao | evitar folhas instaveis em grupos pequenos | sklearn RandomForestRegressor |
| BENFORDREGRESSION_RANDOM_STATE | 67 (= RANDOM_SEED) | reproducibilidade | altera amostragem/particoes | auditoria | sklearn randomness |
| BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | 0.10 | alerta de drift de threshold treino vs teste | maior -> menos alertas | governança operacional | Decisão de dominio |
| BENFORDREGRESSION_DIGIT_BATCH_ROWS | 500000 | linhas por lote na extração de dígitos (strings intermediárias ~170 bytes/linha); <= 0 desativa os lotes | maior -> maior pico de memória | só desempenho/memória, não altera o resultado [VERIFICAR COM AUTOR] | Comentário técnico em src/config.py |

### Parâmetros do Benford clássico (src/models/_benford.py)

| Parametro | Valor | Intuição | Efeito | Premissa | Referência |
| --- | --- | --- | --- | --- | --- |
| BENFORD_CRITERIA | faixas de MAD por teste: `tipo_teste_1` (1º dígito) OK <= 0.006, Aceitável <= 0.012, Atenção <= 0.015; `tipo_teste_2` (2º dígito) OK <= 0.008, Aceitável <= 0.010, Atenção <= 0.012; `tipo_teste_12` (1º e 2º) OK <= 0.0012, Aceitável <= 0.0018, Atenção <= 0.0022 | classifica a conformidade de cada grupo pela MAD | limites maiores -> menos grupos fora de conformidade | critérios de Nigrini | NIGRINI, Mark J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012. Ver também <https://en.wikipedia.org/wiki/Benford%27s_law#Forensic_accounting_application> (citado em src/config.py). |
| BENFORD_MIN_N | {"tipo_teste_1": 300, "tipo_teste_2": 300, "tipo_teste_12": 1000} | tamanho mínimo de amostra por grupo para o teste ter significado | maior -> mais grupos marcados como `insuficiente` em vez de classificados | Nigrini recomenda amostras grandes | NIGRINI, 2012 (comentário em src/config.py) |

### Como modificar com segurança

1. Mudancas em Ridge/RF exigem reexecucao completa de src/models/_benfordregression.py.
2. Mudanca de contamination deve seguir o fluxo src/analyze_contamination.py -> src/set_contamination.py -> retreino.
3. BENFORD_CRITERIA e BENFORD_MIN_N exigem reexecucao de src/models/_benford.py (treino e score).
4. Validar sempre delta_rel de thresholds (1d e 2d) no meta e no log antes de promover para producao.
5. Os thresholds 1d/2d estao na escala da razao MAD / E0[MAD | n] (E0 = MAD_NULL_CONST / sqrt(total_validos), constante do modulo derivada dos vetores Benford; nao e parametro do config): ~1 sob a nula para qualquer tamanho de grupo. Artefatos anteriores (MAD bruto, score_only_schema_version 2) exigem retreino, inclusive para o `--recalibrate`.
