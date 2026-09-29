# doc_config_global.md

Última versão em: 28/09/2026

## Configuração — Global

### Contexto

Este grupo concentra parametros transversais usados por multiplos componentes: paralelismo, semente, embeddings categóricos, guardas numericas, regra de consolidacao do ensemble e prior de phi. Mudancas aqui podem afetar tanto treino/score de modelos quanto a camada analítica final.

### Parâmetros

#### EMBEDDING_DIM = 10

**Intuição:** define a dimensionalidade dos embeddings aprendidos no autoencoder e no TCN autoencoder (destino e area_depto), impactando capacidade de representacao categorial.
**Efeito de aumentar:** pode capturar mais nuances semanticas, mas aumenta custo computacional e risco de overfitting.
**Efeito de diminuir:** simplifica o modelo e reduz custo, mas pode perder informação discriminativa de categorias raras.
**Premissa subjacente:** 10 dimensoes oferecem compromisso adequado entre expressividade e estabilidade [VERIFICAR COM AUTOR].
**Referência (ABNT):**
> MIKOLOV, Tomas et al. Efficient Estimation of Word Representations in Vector Space. arXiv, 2013. Disponivel em: <https://arxiv.org/abs/1301.3781>. Acesso em: 15 mar. 2026. (Base conceitual para escolha de dimensionalidade de embeddings.)

#### FEATURE_ABS_CLIP = 1000000.0

**Intuição:** limita valores absolutos de features numericas para prevenir explosao numerica em vetores e scores.
**Efeito de aumentar:** preserva extremos mais altos, mas aumenta risco de instabilidade numerica.
**Efeito de diminuir:** aumenta robustez numerica, mas pode truncar sinais validos de magnitude.
**Premissa subjacente:** valores acima do teto sao raros e mais provaveis de representar ruido/extremos que degradam estabilidade.
**Referência (ABNT):**
> NUMPY DEVELOPERS. numpy.clip. NumPy Reference, 2025. Disponivel em: <https://numpy.org/doc/stable/reference/generated/numpy.clip.html>. Acesso em: 15 mar. 2026.

#### OOV_TOKEN = "OOV"

**Intuição:** token de fallback para categorias nao vistas durante treino de dicionarios de embedding.
**Efeito de aumentar:** nao aplicavel (token categorico nominal).
**Efeito de diminuir:** nao aplicavel.
**Premissa subjacente:** sempre existirao categorias fora do vocabulario de treino e elas precisam de representacao deterministica.
**Referência (ABNT):**
> TENSORFLOW. tf.keras.layers.TextVectorization. TensorFlow API Docs, 2024. Disponivel em: <https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization>. Acesso em: 15 mar. 2026. (Documenta token OOV em vocabulario de texto/categorias.)

#### AUTO_TOKEN = "AUTO"

**Intuição:** token padrão para categorias ausentes: `area_depto` nulo/vazio após o mapeamento user2 x base_users (vigência) e `tipo_doc` nulo/vazio, normalizados para "AUTO" em src/features.py.
**Efeito de aumentar:** nao aplicavel (token categorico nominal).
**Efeito de diminuir:** nao aplicavel.
**Premissa subjacente:** categorias faltantes ou vazias devem convergir para um identificador unico e estavel para evitar inconsistências de codificacao.
**Referência (ABNT):**
> TENSORFLOW. tf.keras.layers.TextVectorization. TensorFlow API Docs, 2024. Disponivel em: <https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization>. Acesso em: 15 mar. 2026. (Uso de token especial para vocabulario com categorias fora do conjunto observado.)

#### N_JOBS = 4 (padrão) e TORCH_NUM_THREADS = N_JOBS

**Intuição:** paralelismo por processo usado pelos `*_N_JOBS` dos modelos e pelos `torch_num_threads` dos autoencoders. Resolvido por `_resolve_n_jobs()`: lê a variável de ambiente `CONTABIL_N_JOBS` (inteiro >= 1; vazia ou "auto" -> 4); valor não inteiro -> `ValueError`. O src/run_pipeline.py define `CONTABIL_N_JOBS` para cada processo filho.
**Efeito de aumentar:** mais threads por processo; acima dos núcleos físicos causa oversubscription em BLAS/joblib.
**Efeito de diminuir:** menos CPU por processo, permitindo mais processos em paralelo.
**Premissa subjacente:** máquina alvo Ryzen 3 5400U (4 núcleos/8 threads, 16 GB, sem CUDA), segundo comentário em config.py; n_jobs=-1 causava oversubscription e SMT rende pouco em GEMM, argsort e convoluções.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Parallelism, resource management, and configuration. scikit-learn User Guide, 2025. Disponivel em: <https://scikit-learn.org/stable/computing/parallelism.html>. Acesso em: 15 mar. 2026.

#### RANDOM_SEED = 67

**Intuição:** semente canônica do projeto; todos os `*_RANDOM_STATE` e `random_state` dos autoencoders apontam para ela.
**Efeito de aumentar/diminuir:** não aplicável; outro inteiro altera amostragens e inicializações mantendo reprodutibilidade.
**Premissa subjacente:** reprodutibilidade é requisito de auditoria.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. Controlling randomness. scikit-learn Common pitfalls, 2025. Disponivel em: <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>. Acesso em: 15 mar. 2026.

#### ENSEMBLER_MIN_MODELS = 5

**Intuição:** número mínimo de modelos votantes (de 15 detectores, GMM incluído) exigido por src/outcome_reader.py para selecionar um documento (emp, no_doc) para o analyze_ia; src/probability.py usa `min(ENSEMBLER_MIN_MODELS, n_elegiveis)`.
**Efeito de aumentar:** menos documentos selecionados, maior concordância exigida.
**Efeito de diminuir:** mais documentos selecionados, maior volume de revisão.
**Premissa subjacente:** comentário em config.py: "revisar após backtest".
**Referência (ABNT):**
> Decisão de domínio — regra de voto do ensemble. Referência mais próxima: SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.VotingClassifier. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html>. Acesso em: 15 mar. 2026.

#### PHI_PRIOR_ERRORS = 1.0, PHI_PRIOR_NON_ERRORS = 3.0 e PHI_CREDIBLE_LEVEL = 0.90

**Intuição:** prior Beta(a, b) da estimativa de phi = P(erro | documento sinalizado) em src/phi_estimator.py, a partir do registro de revisões (paths.REVIEWS_PATH): `phi = (erros + a) / (revisados + a + b)`; PHI_CREDIBLE_LEVEL é o nível do intervalo de credibilidade pelos quantis da posterior.
**Efeito de aumentar a + b:** o prior domina por mais revisões.
**Efeito de diminuir a + b:** a estimativa passa a seguir o registro com menos revisões.
**Premissa subjacente:** Beta(1, 3) tem média 0,25 (resultado inicial do piloto, no projeto de referência contábil) e peso de 4 revisões. Validade para a base de pagamentos: [VERIFICAR COM AUTOR].
**Referência (ABNT):**
> GELMAN, Andrew et al. Bayesian Data Analysis. 3. ed. Boca Raton: CRC Press, 2013. Disponivel em: <https://sites.stat.columbia.edu/gelman/book/>. Acesso em: 28 set. 2026. (Modelo Beta-Binomial conjugado.)

### Como modificar com segurança

- EMBEDDING_DIM: requer retreino do autoencoder e reexecucao dos modelos que dependem dos dicts gerados por ele.
- FEATURE_ABS_CLIP: requer reexecucao dos scripts/modelos que aplicam clip numerico (ex.: analyze_contamination, train_embedding_ik, autoencoder).
- OOV_TOKEN e AUTO_TOKEN: requer regenerar dicionarios e reexecutar modelos que usam embeddings categoricos para evitar incompatibilidade de chaves.
- N_JOBS/CONTABIL_N_JOBS: só desempenho; nenhuma reexecução obrigatória.
- RANDOM_SEED: altera amostragens; requer retreino de todos os modelos para reprodutibilidade.
- ENSEMBLER_MIN_MODELS: reexecutar apenas src/outcome_reader.py, src/probability.py e src/analyze_ia.py.
- PHI_*: reexecutar src/probability.py e src/outcome_reader.py (phi é recalculado em cada execução).
