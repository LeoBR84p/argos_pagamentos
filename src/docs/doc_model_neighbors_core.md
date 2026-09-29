# doc_model_neighbors_core.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/models/_neighbors_core.py
- **Tipo:** Utilitário de modelo (núcleo compartilhado de busca de vizinhos e deduplicação do score; não é script executável nem votante do ensemble)
- **Consumidores:** `_knn.py` (`block_search_for`, `knn_decision_function`, `unique_rows`), `_lof.py` (`block_search_for`, `lof_score_samples`, `unique_rows`), `_isoforest.py` e `_eif.py` (`unique_rows`), `_eif_core.py` (`unique_rows` em `decision_function_batched`)
- **Tempo de execução (benchmark):** não aplicável isoladamente ([VERIFICAR COM AUTOR] medição na base de pagamentos)

## 2. Objetivo

1. Pontuar só as linhas distintas da matriz de score e expandir o resultado pelo inverso (bit a bit idêntico ao score integral, pois esses modelos pontuam cada linha de forma independente).
2. Acelerar a busca EXATA dos k vizinhos no score do kNN e do LOF podando pares (consulta, treino) impossíveis a partir dos blocos de embedding (destino, area_depto). O ajuste continua no sklearn/pyod.

## 3. Posição no pipeline completo

features.py -> `models/_knn.py`, `_lof.py`, `_isoforest.py`, `_eif.py` (score) -> outcome_reader.py/probability.py/analyze_ia.py

Dependências: `numpy`, `threadpoolctl`, `concurrent.futures.ThreadPoolExecutor` e as rotinas internas do sklearn `ArgKmin` e `_openmp_effective_n_threads` (a mesma função que `NearestNeighbors.kneighbors` usa com `algorithm="brute"` no sklearn 1.7.2).

## 4. Dados de entrada

| Entrada | Motivo |
| --- | --- |
| Matriz de score montada pelo modelo (7 escalares padronizadas nas colunas `[0, emb_start)` + embeddings IK de destino e area_depto em `[emb_start:]`) | Deduplicação e consultas de vizinhos |
| `NearestNeighbors`/`LocalOutlierFactor` ajustado (`_fit_X`, `_fit_method`, `effective_metric_`) | Construção do índice por blocos (`block_search_for`) |

## 5. Saídas produzidas

Nenhum arquivo é gravado. Funções devolvem arrays (scores, distâncias, índices). Opcionalmente preenchem o dicionário `stats` com `pairs_evaluated`, `pairs_brute`, `rows_global_brute`, `query_groups` e, no LOF, `tie_rows_fallback`.

## 6. Funcionamento

### 6.1 Deduplicação

- `unique_rows(X)`: chave por linha (bytes como `np.void`) e `np.unique`; devolve `(U, inverse)` com `X == U[inverse]`, U na ordem da primeira ocorrência; sem duplicatas devolve `(X, None)`. Equivale a `np.unique(X, axis=0, return_inverse=True)` (a menos da ordem), ~6x mais rápido segundo o docstring.
- `score_unique_rows(score_fn, X)`: aplica `score_fn` só em U e expande. Hoje não é chamada por nenhum módulo de `src/` (só pelos testes); os modelos chamam `unique_rows` diretamente.

### 6.2 `EmbeddingBlockSearch` (k vizinhos exatos, euclidiana)

Limite inferior usado na poda: como as colunas de embedding são um subconjunto das colunas da matriz, `||q - x|| >= ||emb(q) - emb(x)||`.

1. No construtor, as linhas de treino são agrupadas pelo par de embeddings (destino, area_depto) e ordenadas por par.
2. Para cada grupo de consultas com o mesmo par (`_search_group`):
   - k-dist provisória (limite SUPERIOR) com o brute nas linhas dos pares mais próximos em embedding que somem `>= max(k, PROVISIONAL_MIN_ROWS)` linhas;
   - só os pares com `||emb(q) - emb(x)||^2 <= kdist^2 * (1 + BOUND_REL_MARGIN) + BOUND_NORM_MARGIN * (||q||^2 + max||x||^2)` podem conter vizinhos; como os pares estão ordenados por essa distância, o conjunto é um prefixo;
   - consultas ordenadas pelo tamanho do prefixo e pontuadas em sublotes de `QUERY_CHUNK` com o brute; o número de consultas que usam o recorte minimiza `GATHER_COST * copia + pares avaliados + restantes * treino inteiro`;
   - consultas cujo prefixo cobre mais que `FAR_FRACTION` do treino vão para o brute global.
3. `kneighbors` resolve os grupos em paralelo por threads (maiores primeiro), cada chamada com 1 thread OpenMP e BLAS em 1 thread; o brute global é chamado uma vez, com todas as threads (`strategy="parallel_on_X"`). `k` maior que o treino gera `ValueError`.
4. As k menores distâncias são as mesmas do brute global; em empates exatos pode mudar qual linha empatada é escolhida e a ordem das empatadas.

`block_search_for(nn, emb_start)` só constrói o índice para `NearestNeighbors` ajustado com brute, métrica euclidiana densa e sem parâmetros de métrica; caso contrário devolve `None` e o modelo usa o score padrão.

### 6.3 Score dos modelos

- `knn_decision_function(model, X, index)`: `pyod KNN.decision_function` (2.0.7) com as distâncias da busca por blocos (idênticas às do brute).
- `lof_score_samples(model, X, index)`: `LocalOutlierFactor.score_samples` (sklearn 1.7.2, `novelty=True`) em variante segura: busca k+1 vizinhos; linhas com quase-empate na fronteira (`|d_(k+1) - d_k| <= LOF_TIE_RTOL * d_k`) usam os vizinhos do brute global; nas demais a diferença é de poucos ulp em float32 (medido no argos_account: <= 4 ulp), sem mudar flags na prática. Com `X` vazio ou `k + 1 >` treino, usa `model.score_samples(X)`.

## 7. Parâmetros relevantes

| Parâmetro | Origem | Valor atual | Impacto |
| --- | --- | --- | --- |
| KNN_BLOCK_SEARCH | config.py | True | liga a busca por blocos no score do kNN |
| LOF_BLOCK_SEARCH | config.py | True | liga a busca por blocos no score do LOF |
| emb_start | `len(SCALAR_FEATURES)` em `_knn.py`/`_lof.py` | 7 | primeira coluna de embedding |
| PROVISIONAL_MIN_ROWS | constante do módulo | 256 | linhas mínimas para a k-dist provisória |
| QUERY_CHUNK | constante do módulo | 128 | sublote de consultas por chamada do brute |
| FAR_FRACTION | constante do módulo | 0.5 | acima disso a consulta vai para o brute global |
| GATHER_COST | constante do módulo | 8.0 | custo relativo de copiar uma linha de treino |
| BOUND_REL_MARGIN / BOUND_NORM_MARGIN | constantes do módulo | 1e-9 / 256 * eps(float64) | margem de arredondamento na poda |
| LOF_TIE_RTOL | constante do módulo | 1e-4 | tolerância de quase-empate no LOF |

O módulo não lê colunas por nome; o domínio entra só pela composição da matriz (embeddings de destino e area_depto). É idêntico ao do argos_account.

## 8. Observações de qualidade

- O import de `ArgKmin`/`_openmp_effective_n_threads` usa `except Exception` e deixa a busca por blocos desligada quando o sklearn não tem esses módulos (`block_search_for` devolve `None`; `EmbeddingBlockSearch` levanta `RuntimeError`). Captura genérica, sem log (ver AGENTS.md P19/P20) [VERIFICAR COM AUTOR].
- `_single_openmp_thread` usa `# type: ignore[attr-defined]` para guardar o limite OpenMP na thread.

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_neighbors_core.py | 8 | `unique_rows` igual a `np.unique` e reconstrução, entrada sem duplicatas, `score_unique_rows` chamando o scorer uma vez, distâncias kNN bit a bit iguais ao brute, `decision_function` do pyod KNN idêntica, variante segura do LOF (flags idênticas, <= 4 ulp), índice não usado para árvores ou outras métricas, consulta vazia |
