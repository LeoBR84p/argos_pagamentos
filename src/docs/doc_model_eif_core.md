# doc_model_eif_core.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/models/_eif_core.py
- **Tipo:** Utilitário de modelo (núcleo numérico importável; não é script executável nem votante do ensemble)
- **Consumidor:** src/models/_eif.py (`from models._eif_core import EIFTree, ExtendedIsolationForest, _c_factor, decision_function_batched`), que re-exporta os nomes para analyze_contamination, artefatos e testes
- **Tempo de execução (benchmark):** não aplicável isoladamente; o custo entra no fit/score de `_eif.py` ([VERIFICAR COM AUTOR] medição na base de pagamentos)

## 2. Objetivo

Implementar o Extended Isolation Forest (EIF) em Python/NumPy puro, sem pacote `eif` externo. As classes são serializadas em `model_artifacts/eif.joblib` e por isso vivem em módulo importável (`models._eif_core`), nunca em script executado como `__main__`.

## 3. Posição no pipeline completo

features.py -> models/_eif.py (fit do `ExtendedIsolationForest` e score por `decision_function_batched`) -> outcome_reader.py/probability.py/analyze_ia.py

Dependências: `numpy`, `joblib.Parallel` (threads na soma de caminhos) e `threadpoolctl.threadpool_limits`. Importa `unique_rows` de `models._neighbors_core` dentro de `decision_function_batched`.

## 4. Dados de entrada

| Entrada | Motivo |
| --- | --- |
| Matriz `X` 2-D montada por `_eif.py` (7 escalares padronizadas + embeddings IK de destino e area_depto) | Ajuste das árvores e cálculo do score; convertida para float32 no fit e no score (contrato das features) |

`X` não 2-D, sem linhas (no fit) ou com dimensão diferente da do treino (no score) gera `ValueError`; `decision_function` em modelo sem árvores gera `ValueError("Modelo EIF nao treinado.")`.

## 5. Saídas produzidas

Nenhum arquivo é gravado. `decision_function(X)` devolve float32 com o mesmo sinal do IsolationForest do sklearn (menor = mais anômalo). O threshold não é calculado aqui: `_eif.py` usa o quantil dos scores de ajuste (a classe não recebe `contamination`).

## 6. Funcionamento

### 6.1 Fórmulas

Correção do comprimento de caminho (Liu, Ting e Zhou, 2008; mesma convenção do sklearn):

```text
c(n) = 0                          se n <= 1
c(n) = 1                          se n = 2
c(n) = 2 * (ln(n - 1) + 0.5772156649) - 2 * (n - 1) / n   caso contrario
```

Score de anomalia:

```text
h(x)   = media, sobre as arvores, da profundidade ate a folha + c(tamanho da folha)
s(x)   = 2 ^ (-h(x) / c(max_samples_resolved))      (s = 1 quando c <= 0)
decision_function(x) = -s(x)
```

### 6.2 `EIFTree`

1. Arrays pré-alocados para `2^(max_depth + 1) - 1` nós: `normals` e `intercepts` em float64 (valores arredondados em float32 no fit), `left_child`/`right_child` (-1 = folha) e `leaf_sizes`.
2. `_build` (recursivo): vira folha quando `n <= 1`, `depth >= max_depth`, a normal sorteada tem norma não finita ou zero, a projeção é constante/não finita, ou o corte deixa todos os pontos de um lado. Caso contrário sorteia uma normal gaussiana normalizada e um intercepto uniforme em [min, max] da projeção dos pontos do nó (variante de Hariri, Kind e Brunner, 2019) e divide por `proj <= intercept`.
3. `path_lengths_vectorized`: percorre a árvore para todas as linhas em paralelo (NumPy), com no máximo `max_depth + 2` passos; ao chegar a uma folha soma `c(leaf_size)` a partir de um cache (`c_cache`) sem chamar `_c_factor` por linha.

### 6.3 `ExtendedIsolationForest`

1. `fit`: `max_samples_resolved = min(max(max_samples, 1), n_samples)`; cache `c(0..max_samples_resolved)`; `np.random.default_rng(random_state)`; para cada uma das `n_estimators` árvores, subamostra sem reposição (ou todas as linhas se `n <= max_samples_resolved`) e constrói a árvore sob `threadpool_limits(1)` (matrizes pequenas; threads BLAS só adicionam overhead).
2. `decision_function`: entrada arredondada em float32 e promovida a float64 uma vez; com `n_jobs > 1` as árvores são divididas em blocos somados em threads (`Parallel(prefer="threads")`). Cada árvore devolve profundidades float32 (< 2^13) e a soma em float64 é exata, logo o resultado independe da partição das árvores.

### 6.4 `decision_function_batched(model, X, batch_size)`

Pontua só as linhas distintas de `X` (comparação byte a byte após o arredondamento em float32, via `unique_rows`), em lotes de `batch_size`, e expande o resultado pelo inverso: idêntico ao score integral, pois o score de cada linha independe das demais.

**Referências (ABNT):**

- LIU, F. T.; TING, K. M.; ZHOU, Z.-H. Isolation Forest. In: IEEE INTERNATIONAL CONFERENCE ON DATA MINING, 8., 2008, Pisa. Proceedings... IEEE, 2008. p. 413-422. DOI: 10.1109/ICDM.2008.17.
- HARIRI, S.; KIND, M. C.; BRUNNER, R. J. Extended Isolation Forest. IEEE Transactions on Knowledge and Data Engineering, v. 33, n. 4, p. 1479-1489, 2021. DOI: 10.1109/TKDE.2019.2947676.

## 7. Parâmetros relevantes

Valores passados por `_eif.py` a partir de config.py:

| Parâmetro | Constante em config.py | Valor atual |
| --- | --- | --- |
| n_estimators | EIF_N_ESTIMATORS | 200 |
| max_samples | EIF_MAX_SAMPLES | 256 |
| max_depth | EIF_MAX_DEPTH | 8 |
| random_state | EIF_RANDOM_STATE (= RANDOM_SEED) | 67 |
| n_jobs | EIF_N_JOBS (= N_JOBS) | resolvido em config.py (`CONTABIL_N_JOBS`) |
| batch_size de `decision_function_batched` | EIF_SCORE_BATCH_SIZE | 250_000 |

Constante do módulo: `_EULER_GAMMA = 0.5772156649`.

O módulo não depende do domínio (não lê colunas); é idêntico ao do argos_account.

## 8. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_eif.py | `c(n)` não negativo e `c(2) = 1`, caminhos vetorizados finitos, normais em float64 com valores float32, `path_lengths_vectorized` sem chamar `_c_factor`, separação de um outlier sintético, deduplicação do score bit a bit idêntica (não há `tests/test_eif_core.py`: o núcleo é testado via `models._eif`) |
| tests/test_neighbors_core.py | `unique_rows`, usado por `decision_function_batched` |
