# doc_model_scoring_core.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/models/_scoring_core.py
- **Tipo:** Utilitário de modelo (núcleo de scoring picklável; não é script executável nem votante do ensemble)
- **Consumidores:** `_ecod.py` e `_copod.py` (`EcdfOutlierScorer`), `_hbos.py` (`HBOSVectorized`)
- **Tempo de execução (benchmark):** não aplicável isoladamente ([VERIFICAR COM AUTOR] medição na base de pagamentos)

## 2. Objetivo

Fornecer os estimadores serializados nos artefatos joblib do ECOD, do COPOD e do HBOS: ECDF calculada SOMENTE no treino (o score de uma linha não depende do lote nem do painel) e HBOS com `decision_function` vetorizada. O módulo NUNCA deve ser executado como `__main__`: o nome `models._scoring_core` entra no pickle; importar sempre como `from models._scoring_core import EcdfOutlierScorer, HBOSVectorized`.

## 3. Posição no pipeline completo

features.py -> `models/_ecod.py`, `_copod.py`, `_hbos.py` (fit e score) -> outcome_reader.py/probability.py/analyze_ia.py

Dependências: `numpy`, `scipy.stats.skew`, `sklearn.utils` (`check_array`, `check_is_fitted`) e `pyod.models.hbos.HBOS` (opcional no import; ver 6.3).

## 4. Dados de entrada

| Entrada | Motivo |
| --- | --- |
| Matriz `X` 2-D de features escalares montada pelo modelo consumidor | Ajuste (`fit`) e score (`decision_function`/`predict`) |

`EcdfOutlierScorer` converte `X` para float32 (`check_array`); `HBOSVectorized` usa o `check_array` padrão do sklearn.

## 5. Saídas produzidas

Nenhum arquivo é gravado. Após `fit`: `decision_scores_`, `threshold_ = percentile(decision_scores_, 100 * (1 - contamination))` e `labels_` (1 quando `decision_scores_ > threshold_`). Maior score = mais anômalo nas duas classes.

## 6. Funcionamento

### 6.1 `EcdfOutlierScorer(mode, contamination)`

Reproduz o pyod ECOD/COPOD 2.0.7 no treino. Para cada coluna j e amostra i, com n linhas de treino:

```text
F_l = #{x_treino <= x_ij} / n        F_r = #{x_treino >= x_ij} / n   (contagem com piso 1: probabilidade minima 1/n)
U_l = -log F_l                       U_r = -log F_r
s   = sinal da assimetria (skew) da coluna no treino; NaN (coluna constante) -> 0
U_skew = U_l * -sign(s - 1) + U_r * sign(s + 1)     (U_l se s < 0; U_r se s > 0; U_l + U_r se s = 0)
ECOD : O_ij = max(U_l, U_r, U_skew)
COPOD: O_ij = max(U_skew, (U_l + U_r) / 2)
score_i = soma_j O_ij
```

1. `__init__`: `mode` em {"ecod", "copod"} e `contamination` em (0, 0.5), senão `ValueError`.
2. `fit`: exige ao menos 2 linhas (`ValueError`); guarda as colunas ordenadas (`sorted_columns_`) e o sinal da assimetria (`skew_sign_`); pontua o próprio treino.
3. `_lookup_tables`: por coluna, valores distintos do treino e tabelas de `-log(grid)` indexadas pelas contagens (grid = `linspace(1/n, 1, n)`, idêntico a `pyod.utils.stat_models.column_ecdf`); bit a bit idênticas ao `searchsorted` na coluna inteira. As tabelas são cache fora do pickle (`__getstate__`) e recalculadas na primeira chamada após o load.
4. `decision_function`: exige modelo ajustado (`NotFittedError`) e o mesmo número de colunas (`ValueError`); `skew_sign_` não finito (artefatos antigos) é tratado como 0.

### 6.2 `HBOSVectorized` (subclasse de `pyod.models.hbos.HBOS`)

- `fit` com `n_bins="auto"`: mesmos passos do pyod 2.0.7, com `n_bins` por coluna vindo de `_optimal_n_bins_sorted` (Birgé-Rozenblac, igual a `pyod.utils.utility.get_optimal_n_bins`, mas com contagens por `searchsorted` na coluna ordenada em vez de um `np.histogram` por b; mesmo argmax, bit a bit). Checa que cada histograma integra a 1 (`atol = 0.1`), senão `AssertionError`. Com `n_bins` inteiro usa o `fit` do pyod.
- `decision_function`: por coluna, `log2(hist + alpha)` do bin (`np.digitize(right=True)`); fora do range usa o bin da borda se a distância for `<= largura_do_bin * tol`, senão `min(log2(hist + alpha))`; score = `-soma` das colunas (`invert_order` do pyod). Numericamente idêntica a `_calculate_outlier_scores[_auto]` do pyod.

### 6.3 Dependência opcional do pyod

Se `from pyod.models.hbos import HBOS` falhar com `ImportError`, `HBOSVectorized` vira um placeholder que levanta `ImportError` com instrução de instalação ao ser instanciado (o módulo continua importável para ECOD/COPOD).

**Referências (ABNT):**

- LI, Z. et al. ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions. IEEE Transactions on Knowledge and Data Engineering, v. 35, n. 12, p. 12181-12193, 2023. DOI: 10.1109/TKDE.2022.3159580.
- LI, Z. et al. COPOD: Copula-Based Outlier Detection. In: IEEE INTERNATIONAL CONFERENCE ON DATA MINING, 20., 2020. Proceedings... IEEE, 2020. p. 1118-1123. DOI: 10.1109/ICDM50108.2020.00135.
- GOLDSTEIN, M.; DENGEL, A. Histogram-based Outlier Score (HBOS): A fast Unsupervised Anomaly Detection Algorithm. In: KI-2012: Poster and Demo Track, 2012. p. 59-63.

## 7. Parâmetros relevantes

| Parâmetro | Constante em config.py | Valor atual | Consumidor |
| --- | --- | --- | --- |
| contamination (ECOD) | ECOD_CONTAMINATION | 0.0441 | `EcdfOutlierScorer(mode="ecod")` em `_ecod.py` |
| contamination (COPOD) | COPOD_CONTAMINATION | 0.0325 | `EcdfOutlierScorer(mode="copod")` em `_copod.py` |
| contamination (HBOS) | HBOS_CONTAMINATION | 0.0032 | `HBOSVectorized(n_bins="auto")` em `_hbos.py` |

`alpha` e `tol` do HBOS são os defaults do pyod (não sobrescritos em `_hbos.py`). O módulo não depende do domínio (não lê colunas por nome); é idêntico ao do argos_account.

## 8. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_scoring_core.py | 16 | scores e threshold de ECOD/COPOD iguais ao pyod (inclusive coluna constante e coluna simétrica), invariância ao lote e pickle, HBOS vetorizado igual ao pyod (bins auto e inteiros), docstring de `U_skew` com skew zero, `mode` inválido, tabelas de consulta bit a bit iguais ao `searchsorted`, tabelas fora do pickle e reconstruídas sob demanda, `_optimal_n_bins_sorted` igual ao pyod, fit auto do HBOS bit a bit igual ao pyod |
