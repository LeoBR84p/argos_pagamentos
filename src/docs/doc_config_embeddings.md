# doc_config_embeddings.md

Última versão em: 28/09/2026

## Configuração — Embeddings

### Contexto

Este grupo cobre os parametros ativos do pipeline IK (Isolation Kernel) para dicionarios de destino/area_depto (src/train_embedding_ik.py).

### Parâmetros

#### IK_EMBEDDING_DIM = 7

**Intuição:** número de componentes usados para comprimir o feature map IK via SVD no train_embedding_ik.py.
**Efeito de aumentar:** preserva mais variância, aumenta custo e pode introduzir ruido em dimensoes extras.
**Efeito de diminuir:** reduz custo e simplifica, com risco de perder informação discriminativa.
**Premissa subjacente:** valor definido pela decisão humana aplicada por src/set_embedding.py (comentário em config.py) a partir da recomendação de src/analyze_embedding.py.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.decomposition.TruncatedSVD. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html>. Acesso em: 15 mar. 2026.

#### IK_N_ESTIMATORS = 2000

**Intuição:** número de particoes aleatorias (estimadores) usadas para construir o feature map IK.
**Efeito de aumentar:** melhora estabilidade estatística do mapa, com maior custo computacional.
**Efeito de diminuir:** reduz custo, mas pode aumentar variância e instabilidade entre execucoes.
**Premissa subjacente:** segundo comentário em config.py, 200 estimadores deixavam a vizinhança dos embeddings dominada por ruído de Monte Carlo (overlap kNN@10 entre sementes 0,24 em dados sintéticos; 0,59 com 4000); o custo é baixo (matriz ~entidades x estimadores).
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Parametro n_estimators como base conceitual de ensemble por particoes aleatorias.)

#### IK_PSI = 0.0025

**Intuição:** controla o tamanho da amostra de referência por estimador no IK (fracao quando < 1, absoluto quando >= 1).
**Efeito de aumentar:** referência mais ampla por particao, com maior custo e tendencia a fronteiras mais estaveis.
**Efeito de diminuir:** referência menor, reduz custo e pode tornar a particao mais sensivel a ruido.
**Premissa subjacente:** uma fracao pequena da base por estimador preserva eficiencia sem perder separacao util.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Conceito correlato a max_samples.) Fórmula no projeto: fração (0 < psi < 1) -> `psi_eff = min(n, max(IK_PSI_MIN, round(IK_PSI·n)))`; absoluto (>= 1) -> `min(n, IK_PSI)`.

#### IK_PSI_MIN = 16

**Intuição:** piso do psi efetivo quando IK_PSI é fração; evita que `IK_PSI·n` arredonde para 1 (todas as partições degeneradas e embeddings constantes; ex.: 0.0025 x 30 áreas).
**Efeito de aumentar:** partições com mais referências em entidades pequenas.
**Efeito de diminuir:** risco de partições degeneradas com poucas entidades.
**Premissa subjacente:** 16 referências por partição bastam para o mapa ser informativo.
**Referência (ABNT):**
> [VERIFICAR COM AUTOR] — valor determinado empiricamente; justificativa do piso no comentário de src/config.py.

#### IK_RANDOM_STATE = 67 (= RANDOM_SEED)

**Intuição:** semente pseudoaleatoria para reproducibilidade na amostragem e particionamento do IK.
**Efeito de aumentar:** nao melhora desempenho por si; apenas altera sequência aleatoria.
**Efeito de diminuir:** idem; qualquer inteiro altera a sequência, mantendo reproducibilidade se fixo.
**Premissa subjacente:** reproducibilidade e requisito operacional para auditoria de resultados.
**Referência (ABNT):**
> SCIKIT-LEARN DEVELOPERS. sklearn.ensemble.IsolationForest. scikit-learn API Reference, 2025. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html>. Acesso em: 15 mar. 2026. (Documenta papel de random_state em metodos estocasticos.)

#### IK_MIN_LANCAMENTOS = 30

**Intuição:** mínimo de lancamentos por entidade para incluir destino/area_depto no treino do IK; abaixo disso, entidade usa fallback de centroide.
**Efeito de aumentar:** exclui mais entidades raras do treino, elevando robustez e reduzindo cobertura especifica.
**Efeito de diminuir:** inclui mais entidades raras, aumentando cobertura com possivel perda de estabilidade.
**Premissa subjacente:** perfis com amostra muito pequena nao produzem estatísticas confiaveis para embedding.
**Referência (ABNT):**
> REHUREK, Radim; SOJKA, Petr. gensim.models.word2vec. Gensim Documentation, 2024. Disponivel em: <https://radimrehurek.com/gensim/models/word2vec.html>. Acesso em: 15 mar. 2026. (Conceito relacionado a corte mínimo de frequência/ocorrencia para estabilidade de representacao.)

### Como modificar com segurança

- IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_PSI_MIN, IK_RANDOM_STATE e IK_MIN_LANCAMENTOS: exigem reexecucao de src/train_embedding_ik.py e, depois, reexecucao dos modelos que consomem dicts IK (ex.: `_isoforest.py`, `_eif.py`, `_knn.py`, `_lof.py`).
