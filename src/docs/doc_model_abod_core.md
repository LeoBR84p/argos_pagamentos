# doc_model_abod_core.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/models/_abod_core.py
- **Tipo:** Utilitário de modelo (núcleo numérico importável; não é script executável nem votante do ensemble)
- **Consumidor:** src/models/_fastabod.py (`from models._abod_core import AbodVectorized`)
- **Tempo de execução (benchmark):** não aplicável isoladamente; o custo entra no fit/score de `_fastabod.py` ([VERIFICAR COM AUTOR] medição na base de pagamentos)

## 2. Objetivo

Implementar o FastABOD (Kriegel et al., 2008, variante com k vizinhos) vetorizado em NumPy, reproduzindo a semântica do PyOD `ABOD(method="fast")` com cálculo em lotes. A classe vive em módulo importável porque vai para o pickle de `model_artifacts/fastabod.joblib`; deve ser importada sempre como `from models._abod_core import AbodVectorized`.

## 3. Posição no pipeline completo

features.py -> models/_fastabod.py (usa `AbodVectorized` no fit e no score) -> outcome_reader.py/probability.py/analyze_ia.py

Dependências: nenhuma de I/O. Usa `sklearn.neighbors.NearestNeighbors` e `threadpoolctl.threadpool_limits`.

## 4. Dados de entrada

| Entrada | Motivo |
| --- | --- |
| Matriz `X` (float64, 2-D, finita) passada por `_fastabod.py` | Pontos de treino (`fit`) e de consulta (`decision_function`/`predict`); as 7 features escalares padronizadas montadas em `_fastabod.py` |

`X` com valores não finitos gera `ValueError` ("preencha/clipe as features antes do ABOD"); `X` não 2-D também.

## 5. Saídas produzidas

Nenhum arquivo é gravado. O objeto ajustado expõe:

| Atributo | Conteúdo |
| --- | --- |
| `decision_scores_` | score de cada linha distinta do treino (-Var(wcos); maior = mais anômalo) |
| `threshold_` | `percentile(decision_scores_, 100 * (1 - contamination))` |
| `labels_` | 1 quando `decision_scores_ > threshold_` |
| `n_duplicates_removed_`, `n_train_`, `n_neighbors_` | linhas duplicadas removidas antes do fit, linhas distintas do treino e k efetivo |
| `train_pairs_valid_min_` | menor número de pares válidos observado no treino |
| `X_train_`, `neigh_` | treino deduplicado e `NearestNeighbors` ajustado (vão para o pickle) |

## 6. Funcionamento

### 6.1 Fórmula

Para um ponto `p` e seus k vizinhos `x_1..x_k`, para todos os pares `i < j` (mesma ordem de `itertools.combinations`):

```text
wcos(x_i, x_j) = <x_i - p, x_j - p> / |x_i - p|^2 / |x_j - p|^2
pares com |x_i - p| = 0 ou |x_j - p| = 0 sao descartados
score(p) = -Var(wcos) com ddof = 0   (NaN quando restam menos de 2 pares validos)
```

`abof_variance_from_neighbors(points, neighbors)` calcula a variância em float64 com `einsum` (normas e matriz de Gram por ponto) e devolve `(variancia, n_pares_validos)`; shapes incompatíveis geram `ValueError`; com `k < 2` devolve NaN e zero pares.

### 6.2 `AbodVectorized`

1. `__init__` valida `contamination` em (0, 0.5], `n_neighbors >= MIN_NEIGHBORS = 4` e `batch_size >= 1` (`ValueError` caso contrário).
2. `fit(X)`: remove linhas duplicadas (`np.unique(axis=0)`, mantendo a primeira ocorrência); exige ao menos `MIN_DISTINCT_TRAIN_ROWS = 5` linhas distintas (`ValueError`); se `n_neighbors >= n_train`, reduz k para `n_train - 1` com `RuntimeWarning`; ajusta `NearestNeighbors` sob `threadpool_limits(n_jobs)` e pontua o próprio treino (o próprio ponto entra como vizinho e é descartado pelo filtro de norma zero).
3. `_score_matrix`: consulta os k vizinhos em lotes de `batch_size` linhas e aplica `abof_variance_from_neighbors`; o resultado não depende do tamanho do lote.
4. `decision_function(X)`: exige modelo ajustado (`RuntimeError`) e o mesmo número de colunas do treino (`ValueError`).
5. `predict(X)`: `decision_function(X) > threshold_`.

### 6.3 Diferenças deliberadas em relação ao PyOD

- linhas duplicadas do treino são removidas antes do fit;
- menos de 2 pares válidos -> NaN (o PyOD devolve -0.0 com 1 par e NaN com 0 pares, com warnings suprimidos);
- cálculo em lotes com `einsum`, em float64;
- mínimos que garantem score finito no treino (`n_neighbors >= 4` e 5 linhas distintas): no treino o próprio ponto ocupa uma vaga, restando k - 1 vizinhos e (k - 1)(k - 2)/2 pares; são precisos 3 vizinhos válidos para ter 2 pares.

**Referências (ABNT):**

- KRIEGEL, H.-P.; SCHUBERT, M.; ZIMEK, A. Angle-based outlier detection in high-dimensional data. In: ACM SIGKDD, 14., 2008, Las Vegas. Proceedings... New York: ACM, 2008. p. 444-452. DOI: 10.1145/1401890.1401946.
- ZHAO, Y.; NASRULLAH, Z.; LI, Z. PyOD: A Python Toolbox for Scalable Outlier Detection. Journal of Machine Learning Research, v. 20, n. 96, p. 1-7, 2019. Disponível em: <https://www.jmlr.org/papers/v20/19-011.html>.

## 7. Parâmetros relevantes

Valores passados por `_fastabod.py` a partir de config.py:

| Parâmetro do construtor | Constante em config.py | Valor atual |
| --- | --- | --- |
| contamination | FABOD_CONTAMINATION | 0.0085 |
| n_neighbors | FABOD_N_NEIGHBORS | 10 |
| algorithm | FABOD_ALGORITHM | "brute" |
| leaf_size | FABOD_LEAF_SIZE | 30 |
| n_jobs | FABOD_N_JOBS (= N_JOBS) | resolvido em config.py (`CONTABIL_N_JOBS`) |
| batch_size | FABOD_ABOD_BATCH_SIZE | 50_000 (memória ~ lote x k x k x 8 B) |

Constantes do módulo: `MIN_NEIGHBORS = 4`, `MIN_DISTINCT_TRAIN_ROWS = 5`.

O módulo não depende do domínio (não lê `destino`, `tipo_doc` nem `area_depto`); é idêntico ao do argos_account.

## 8. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_abod_core.py | 9 | scores/threshold/labels iguais ao PyOD, decision_function igual ao PyOD inclusive em pontos iguais a linhas do treino, invariância ao batch_size, deduplicação antes do fit com threshold finito, NaN com menos de 2 pares, variância igual a `np.var` nos pares válidos, pickle e validação de entrada, k reduzido como no PyOD, mínimo de 5 linhas distintas |
