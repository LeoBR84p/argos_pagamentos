# doc_config_global.md

Última versão em: 29/03/2026

## Configuração — Global

### Contexto

Este grupo concentra parametros transversais usados por multiplos componentes: embeddings categóricos, guardas numericas e regra de consolidacao do ensemble. Mudancas aqui podem afetar tanto treino/score de modelos quanto a camada analítica final.

### Parâmetros

#### EMBEDDING_DIM = 10

**Intuição:** define a dimensionalidade dos embeddings aprendidos no autoencoder (conta e area), impactando capacidade de representacao categorial.
**Efeito de aumentar:** pode capturar mais nuances semanticas, mas aumenta custo computacional e risco de overfitting.
**Efeito de diminuir:** simplifica o modelo e reduz custo, mas pode perder informação discriminativa de categorias raras.
**Premissa subjacente:** 10 dimensoes oferecem compromisso adequado entre expressividade e estabilidade para os dados atuais do painel.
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

**Intuição:** token padrão para preencher informação de area_depto como lançamento automatizado. Lançamentos automatizados realizados por sistemas não indicam na base de dados de input uma area_depto de origem.
**Efeito de aumentar:** nao aplicavel (token categorico nominal).
**Efeito de diminuir:** nao aplicavel.
**Premissa subjacente:** categorias faltantes ou vazias devem convergir para um identificador unico e estavel para evitar inconsistências de codificacao.
**Referência (ABNT):**
> TENSORFLOW. tf.keras.layers.TextVectorization. TensorFlow API Docs, 2024. Disponivel em: <https://www.tensorflow.org/api_docs/python/tf/keras/layers/TextVectorization>. Acesso em: 15 mar. 2026. (Uso de token especial para vocabulario com categorias fora do conjunto observado.)

### Como modificar com segurança

- EMBEDDING_DIM: requer retreino do autoencoder e reexecucao dos modelos que dependem dos dicts gerados por ele.
- FEATURE_ABS_CLIP: requer reexecucao dos scripts/modelos que aplicam clip numerico (ex.: analyze_contamination, train_embedding_ik, autoencoder).
- OOV_TOKEN e AUTO_TOKEN: requer regenerar dicionarios e reexecutar modelos que usam embeddings categoricos para evitar incompatibilidade de chaves.
- OOV_CUT_AREA_DEPTO: requer reexecucao de train_embedding_ik.py para regenerar dict_area_depto_ik.json e dict_destino_ik.json e retreino dos modelos IK (IF, EIF, kNN, LOF).

#### OOV_CUT_AREA_DEPTO = 15

**Intuição:** limiar exclusivo para treino de embeddings IK de area_depto — areas com menos de 15 lançamentos no painel de treino não geram embedding IK próprio e são tratadas como OOV.
**Efeito de aumentar:** menos areas incluídas no treino IK, mais destinos usando centroide como fallback; maior risco de perda de sinal semântico para áreas medianas.
**Efeito de diminuir:** mais areas incluídas, mas embeddings baseados em amostras muito pequenas podem ser instáveis e prejudicar a qualidade dos embeddings derivados de destino.
**Premissa subjacente:** 15 lançamentos representam o ponto de equilíbrio entre cobertura e estabilidade estatística dos perfis de area_depto.

**Referência (ABNT):**
> TING, Kai Ming; ZHU, Yue; ZHOU, Zhi-Hua. Isolation Kernel and Its Effect on SVM. In: KDD 2018. Disponivel em: <https://doi.org/10.1145/3219819.3219990>. Acesso em: 25 abr. 2026.
