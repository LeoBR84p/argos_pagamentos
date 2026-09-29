# doc_config_isoforest.md

Última versão em: 28/09/2026

## Configuração — Isolation Forest

### Contexto

Este grupo controla treinamento, amostragem, paralelismo e inferencia batch do detector Isolation Forest baseado em embeddings IK + features escalares.

### Parâmetros

#### ISOFOR_N_ESTIMATORS = 200

**Intuição:** número de arvores do ensemble.
**Efeito de aumentar:** maior estabilidade estatística, com custo maior de treino/score.
**Efeito de diminuir:** menor custo, com maior variância dos scores.
**Premissa subjacente:** 200 arvores equilibram robustez e custo para o volume atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_CONTAMINATION = 0.0125 (calibrado; padrão inicial 0.0025)

**Intuição:** proporção esperada de anomalias usada para calibrar offset/threshold interno.
**Efeito de aumentar:** classificador tende a marcar mais anomalias.
**Efeito de diminuir:** classificador tende a ser mais conservador.
**Premissa subjacente:** 0,25% e o valor padrão de partida da rodada; apos execução inicial, o parametro pode ser recalibrado via analyze_contamination.py e set_contamination.py com base em análise de elbow.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_MAX_SAMPLES = 100000

**Intuição:** tamanho de subamostra por arvore no fit.
**Efeito de aumentar:** cada arvore enxerga mais diversidade, com maior custo.
**Efeito de diminuir:** reduz custo por arvore, podendo perder representatividade.
**Premissa subjacente:** 100k evita amostra muito pequena do modo auto sob cap de treino.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_BOOTSTRAP = False

**Intuição:** controla reposicao na amostragem de cada arvore.
**Efeito de aumentar (True):** permite repeticao de exemplos por arvore.
**Efeito de diminuir (False):** amostragem sem reposicao por arvore.
**Premissa subjacente:** sem bootstrap preserva diversidade suficiente no contexto atual.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_RANDOM_STATE = 67 (= RANDOM_SEED)

**Intuição:** semente para reproducibilidade de amostragens e arvores.
**Efeito de aumentar/diminuir:** altera sequência aleatoria sem mudar capacidade intrinseca do algoritmo.
**Premissa subjacente:** reproducibilidade e requisito de auditoria.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness. scikit-learn Common pitfalls, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### ISOFOR_N_JOBS = N_JOBS (4 por padrão)

**Intuição:** paralelismo por processo; herda `N_JOBS` de src/config.py (4 = núcleos físicos sem a variável `CONTABIL_N_JOBS`; o src/run_pipeline.py define `CONTABIL_N_JOBS` por processo filho).
**Efeito de aumentar:** mais threads por processo; acima dos núcleos físicos causa oversubscription em BLAS/joblib (comentário em config.py).
**Efeito de diminuir:** reduz uso de CPU e aumenta tempo.
**Premissa subjacente:** n_jobs=-1 (8 threads lógicas) causava oversubscription na máquina alvo; SMT rende pouco em GEMM/argsort.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism, resource management, and configuration. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_TRAINING_ROWS_CAP = 1000000

**Intuição:** limite superior de linhas para ajuste do modelo.
**Efeito de aumentar:** melhora cobertura do treino com maior custo de memoria/tempo.
**Efeito de diminuir:** acelera ajuste com risco de perda de representatividade.
**Premissa subjacente:** acima de 1M usa downsample estratificado para manter operação viavel.
**Referência (ABNT):**
> Decisão de dominio. Cap definido para controlar custo computacional com preservacao de estratos temporais e de conta. Referência mais proxima: SCIKIT-LEARN DEVELOPERS. Scaling strategies: computational performance. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/computational_performance.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_SCORE_BATCH_SIZE = 250000

**Intuição:** tamanho de lote de inferencia para score_samples no painel_score.
**Deduplicacao:** o lote e contado em linhas distintas da matriz (o score so pontua as linhas distintas e expande pelo inverso; resultado bit a bit identico).
**Efeito de aumentar:** menos iteracoes e maior pico de memoria.
**Efeito de diminuir:** menor memoria por lote e maior overhead de loop.
**Premissa subjacente:** 250k equilibra throughput e memoria para o ambiente alvo.
**Referência (ABNT):**
> Decisão de dominio. Valor definido empiricamente para throughput/memoria no pipeline local. Referência mais proxima: NUMPY DEVELOPERS. numpy.ndarray. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_FEATURE_COLUMNS = ["mont_mi_z", "tipo_doc_hot", "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m", "destino", "area_depto"]

**Intuição:** conjunto declarativo das features base do modelo (escalares + categorias fonte de embedding).
**Efeito de aumentar:** pode melhorar separacao, mas aumenta dimensionalidade e ruido.
**Efeito de diminuir:** simplifica modelo com possivel perda de sinal.
**Premissa subjacente:** colunas escolhidas cobrem magnitude, tempo, recorrencia e contexto categorial.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Feature engineering and selection. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/feature_selection.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_SCORE_MAX_BATCH_ROWS = 125000

**Intuição:** limite de linhas por lote no score (memória transitória do sklearn); os lotes são pontuados em paralelo por threads.
**Efeito de aumentar:** menos lotes, maior pico de memória.
**Efeito de diminuir:** menor pico de memória, mais overhead de despacho.
**Premissa subjacente:** só desempenho/memória; não altera o score [VERIFICAR COM AUTOR].
**Referência (ABNT):**
> Decisão de domínio — comentário técnico em src/config.py. Referência mais próxima: SCIKIT-LEARN DEVELOPERS. Parallelism, resource management, and configuration. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### ISOFOR_THRESHOLD_STABILITY_ALERT = 0.10

**Intuição:** limiar relativo para alertar deslocamento de threshold entre treino e painel_test.
**Efeito de aumentar:** reduz alertas de instabilidade.
**Efeito de diminuir:** aumenta sensibilidade a variação de threshold.
**Premissa subjacente:** variações acima de 10% merecem atenção operacional.
**Referência (ABNT):**
> Decisão de domínio — regra de monitoramento de estabilidade no pipeline.

### Como modificar com segurança

- ISOFOR_N_ESTIMATORS, ISOFOR_CONTAMINATION, ISOFOR_MAX_SAMPLES, ISOFOR_BOOTSTRAP, ISOFOR_RANDOM_STATE, ISOFOR_N_JOBS: requer retreino de src/models/_isoforest.py e regeneracao de saídas/modelo/meta.
- ISOFOR_TRAINING_ROWS_CAP: altera população de ajuste e pode mudar threshold e distribuição de degree; requer retreino completo do isoforest.
- ISOFOR_SCORE_BATCH_SIZE: altera apenas estrategia de inferencia; requer reexecucao de src/models/_isoforest.py para novas saídas.
- ISOFOR_FEATURE_COLUMNS: qualquer mudanca exige revisar _prepare_model_matrix em src/models/_isoforest.py para manter consistencia entre declaracao e matriz real.
- Fluxo recomendado para contamination: executar primeiro com valor padrão 0,25% (0.0025), depois rodar src/analyze_contamination.py, aplicar ajuste com src/set_contamination.py (elbow) e reexecutar src/models/_isoforest.py.
