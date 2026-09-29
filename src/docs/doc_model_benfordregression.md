# doc_model_benfordregression.md

Última versão em: 28/09/2026

> Terminologia (argos_pagamentos): `destino` substitui `no_conta_5d` e `tipo_doc` substitui `no_conta_1d` do argos_account; nos trechos herdados, "conta" designa o `destino` do pagamento e "lancamento" um pagamento. `tipo_doc` chega aos paineis ja normalizado por features.py (strip/upper; nulo/vazio -> "AUTO"), `mont_mi` com sinal por natureza e `area_depto` derivado de user2 x base_users. Diferente do argos_account, o grupo de regressao inclui o `tipo_doc` real do painel: (destino, area_depto, tipo_doc, ano_mes), e o one-hot de `tipo_doc` usa o vocabulario aprendido no treino (`tipo_doc_encoder`) no lugar do one-hot fixo do primeiro digito da conta. Medicoes e evidencias numericas citadas (tempos, contagens de linhas, "base real", experimentos da auditoria) foram obtidas no argos_account e devem ser revalidadas na base de pagamentos [VERIFICAR COM AUTOR].

## 1. Identificação

- **Arquivo:** src/models/_benfordregression.py
- **Tipo:** Detector de anomalia por Benford adaptativo via regressao supervisionada por grupos
- **Posicao no ensemble:** votante 10 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Modos de execução:** padrão (treino + score), `--train-only`, `--score-only` e `--recalibrate` (mutuamente exclusivos; `main(score_only, train_only, recalibrate)` levanta `ValueError` se mais de um for verdadeiro)
- **Execução típica:** [VERIFICAR COM AUTOR] na base de pagamentos (ainda sem medicao no log/pipeline_log.jsonl deste repositorio). Referencia herdada do argos_account (base contabil, grupo sem tipo_doc): 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa - AMD Ryzen 3 5400U (4 nucleos e 8 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits (tempo medido ANTES das otimizacoes de 2026-09-22; recalcular apos nova execucao)

## 2. Objetivo

Estimar um baseline Benford contextualizado por destino/area/tipo de documento e sazonalidade, reduzindo falsos positivos de uma Benford universal unica.

## 3. Fundamentação teórica

O modelo aprende frequencias esperadas de digitos por grupo (destino, area_depto, tipo_doc, mes) usando regressao multivariada. Os digitos vem sempre de `mont_mi` BRUTO (nunca do valor winsorizado; o sinal e ignorado). O desvio observado vs previsto e medido por MAD (1o e 2o digitos), dividido pelo seu valor esperado sob a hipotese nula para o tamanho do grupo (E0[MAD | n, p_Benford]) e normalizado por thresholds calibrados com residuos FORA DA AMOSTRA (K-fold) do treino.

No pipeline:

- mad_1d = mean(abs(freq_real_1d - freq_pred_1d)); mad_2d idem com os 10 segundos digitos
- r_1d = mad_1d / E0[MAD_1d | n]; r_2d = mad_2d / E0[MAD_2d | n] (n = total_validos do grupo)
- mad_1d_norm = r_1d / threshold_1d
- mad_2d_norm = r_2d / threshold_2d
- degree = mean(mad_1d_norm, mad_2d_norm)
- atipico_degree = degree / threshold_final
- atipico = 1 quando atipico_degree > 1.0 (equivale a degree > threshold_final)

**Referências (ABNT):**

- BENFORD, F. The Law of Anomalous Numbers. Proceedings of the American Philosophical Society, v. 78, n. 4, p. 551-572, 1938.
- NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012.
- SCIKIT-LEARN DEVELOPERS. sklearn.linear_model.Ridge; sklearn.ensemble.RandomForestRegressor. Disponivel em: <https://scikit-learn.org/>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

A Lei de Benford diz que digitos iniciais nao sao uniformes em muitos processos naturais/economicos. O modelo adaptativo aprende a distribuição esperada por contexto, em vez de usar uma curva unica para tudo.

Para cada grupo, temos frequencias reais $f^{real}_{1d}$ e $f^{real}_{2d}$ e frequencias previstas $f^{pred}_{1d},f^{pred}_{2d}$. O desvio e medido por MAD:
$$
MAD_{1d}=\frac{1}{9}\sum_{i=1}^{9}|f^{real}_{1d,i}-f^{pred}_{1d,i}|,
\qquad
MAD_{2d}=\frac{1}{10}\sum_{j=0}^{9}|f^{real}_{2d,j}-f^{pred}_{2d,j}|
$$
O MAD bruto cai com o tamanho do grupo: sob a nula (frequencias multinomiais com $p$ = Benford), $|f_d - p_d|$ e aproximadamente meia-normal com desvio $\sqrt{p_d(1-p_d)/n}$, logo
$$
E_0[MAD \mid n] = \frac{1}{k}\sum_{d}\sqrt{\frac{2\,p_d(1-p_d)}{\pi\,n}} = \frac{c_k}{\sqrt{n}},\qquad c_{1d}=0{,}2348,\; c_{2d}=0{,}2389
$$
(`MAD_NULL_CONST`; validado por simulacao multinomial: erro < 0,5% para n >= 30, 1d e 2d). Comparado a um quantil unico, o MAD bruto so deixava passar grupos pequenos (evidencia do argos_account: um grupo manipulado de ~4.600 linhas/mes, 20% dos valores forcados a comecar por 4, tinha MAD_1d = 0,037 < t1 e nunca era marcado). Por isso cada teste usa a razao $r = MAD / E_0[MAD \mid n]$ (~1 sob a nula para qualquer n) antes dos quantis:
$$
degree=\frac{1}{2}\left(\frac{r_{1d}}{T_{1d}}+\frac{r_{2d}}{T_{2d}}\right),
\qquad
atipico\_degree=\frac{degree}{T_{final}}
$$
$T_{1d}$ e $T_{2d}$ sao o quantil $1-contamination$ das razoes K-fold do treino e $T_{final}$ e o quantil $1-contamination$ do $degree$ K-fold. Se $atipico\_degree>1$, o grupo excede o comportamento esperado; por construcao, a fracao de grupos atipicos fora da amostra fica proxima de contamination.

Intuição: o modelo separa "desvio estrutural" (mudanca real de padrão) de "desvio explicavel pelo contexto" (sazonalidade, perfil de destino/area/tipo de documento).

## 4. Adaptações para o contexto BNDES

1. Treino E score por grupos (destino, area_depto, tipo_doc, ano_mes) com mínimo de lancamentos validos; `tipo_doc` e a coluna real do painel ('AUTO' para nulo/vazio). Cada lancamento do painel_score herda o grupo do seu mes e do seu tipo_doc (lancamento sem data nao e pontuado e e contado em `score_rows_no_date`; lancamento com o mesmo (destino, area_depto, mes) de um grupo atipico mas outro tipo_doc nao herda aquele score).
2. Duplo alvo (1d e 2d) para capturar padroes distintos de desvio.
3. Selecao Ridge vs Random Forest fora da amostra: ambos sao ajustados SO no dataset do painel_train (encoders de area_depto e tipo_doc e historico de periodos tambem so do painel_train) e comparados por R2 no dataset do painel_test (ultimos TEST_HOLDOUT_MONTHS meses do treino); o tipo escolhido (R2 >= 0; empate favorece RF; R2 < 0 nos dois -> fallback_mean) e REAJUSTADO no dataset de train+test (modelo final, com encoders/historico de train+test). Sem grupos no painel_train ou no painel_test nao ha evidencia fora da amostra: fallback_mean com R2 = -1. A selecao independe de HOLDOUT_DIAGNOSTICS.
4. Fallback hierarquico (`_predict_fallback_freq`): destino+area_depto (`account_dept`, chave `"destino|area_depto"`, media das frequencias de todos os grupos mensais e tipos de documento do par) -> tipo_doc (`account_1d`, chave = tipo_doc real, media dos grupos daquele tipo_doc) -> global (vetores Benford universais). No argos_account o segundo nivel era o primeiro digito da conta.
5. Flag explicita is_new_account no output final: par (destino, area_depto) sem grupo mensal no treino (fora de `fallback_dict["account_dept"]`); o tipo_doc do grupo nao entra nessa regra.
6. One-hot de tipo_doc com vocabulario do treino (`_build_label_encoders`): `tipo_doc_encoder = {tipo_doc: indice}` em ordem alfabetica dos valores do treino, persistido no payload e listado no meta (`tipo_doc_vocabulary`); tipo_doc ausente do treino vira vetor zero no score. Substitui o `tipo_doc_map` fixo 1..9 (primeiro digito da conta) do argos_account; area_depto segue a mesma regra (`area_encoder`).
7. `n_periodos_historico` (`periods_map`) continua por (destino, area_depto): numero de meses distintos do par no treino, sem separar por tipo_doc.
8. Thresholds de decisao a partir de residuos fora da amostra (`_compute_decision_thresholds`): K-fold com K = 5 (`OOF_N_SPLITS`; KFold embaralhado com `BENFORDREGRESSION_RANDOM_STATE`) sobre o dataset de train+test, com `cross_val_predict` de um regressor novo do MESMO tipo escolhido (fallback_mean: frequencias de fallback construidas so com os folds de ajuste). threshold_1d/threshold_2d = quantil 1-contamination da razao MAD / E0[MAD | n] K-fold; threshold_final = quantil 1-contamination de degree K-fold. Com menos de 2 grupos nao ha K-fold: residuos dentro da amostra do modelo final, com aviso (`threshold_calibration.source`).
9. Diagnostico fora da amostra (HOLDOUT_DIAGNOSTICS = True): usa os proprios modelos da selecao (tipo escolhido, ajustado so no painel_train; nenhum ajuste extra de regressor final) e a mesma regra de thresholds (K-fold no painel_train) para medir threshold_train_only (`{"1d", "2d", "final"}`), threshold_test_calibrated (os mesmos quantis no painel_test; o "final" com t1/t2 do auxiliar), anomaly_rate_test (fracao de grupos do painel_test com mean(r_1d / t1, r_2d / t2) > threshold_final do auxiliar, a regra do score) e delta/alerta de estabilidade. Com fallback_mean, as frequencias de fallback do diagnostico vem so do painel_train. O score nao muda com a flag.

## 5. Premissas adotadas

1. Desvios Benford sao mais informativos quando condicionados ao contexto do grupo (destino, area_depto, tipo_doc, mes).
2. contamination = BENFORDREGRESSION_CONTAMINATION (0,78% hoje) na calibração de thresholds.
3. score por grupo (destino, area_depto, tipo_doc, mes) e propagado para os lancamentos daquele grupo.
4. Como `tipo_doc` e chave do grupo e `tipo_doc_hot` = tipo_doc em `DOC_AUTO` (features.py), a feature `pct_tipo_doc_auto` vale 0 ou 1 em cada grupo e e redundante com o one-hot de tipo_doc; foi mantida por paridade com o argos_account [VERIFICAR COM AUTOR].
5. Normalizacao por E0[MAD | n] (evidencia do argos_account, 2026-09-25; prova em `scratchpad/r6D/breg_nbias2.py`, 3,4 milhoes de linhas, digitos Benford exatos, fallback_mean, score = 3 meses seguintes do MESMO processo): grau mediano por faixa de total_validos 30-50 / 50-100 / 100-200 / 200-500 / 500-1000 / 1000-5000 / > 5000 = 0,68 / 0,48 / 0,34 / 0,23 / 0,16 / 0,10 / 0,07 antes (so a faixa 30-50 tinha atipicos: 2,6%) e 0,67 / 0,65 / 0,65 / 0,64 / 0,65 / 0,64 / 0,76 depois; taxa K-fold por faixa ~ contamination (`threshold_calibration.oof_anomaly_rate_by_n`). Limitacao: E0 cobre so o ruido amostral do grupo; o erro da predicao (ex.: fallback_mean com historico curto) nao entra. Grupo muito maior no score do que no seu historico mensal fica acima da taxa nominal (no argos_account: taxa 1,9% para score/historico <= 2x, 16,6% para 2-10x e 37,5% para 10-100x). Revalidar na base de pagamentos [VERIFICAR COM AUTOR].

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| contamination | 0.0078 | BENFORDREGRESSION_CONTAMINATION | taxa alvo (quantil dos thresholds fora da amostra) |
| min_lancamentos | 30 | BENFORDREGRESSION_MIN_LANCAMENTOS | estabilidade de frequência |
| ridge_alpha | 1.0 | BENFORDREGRESSION_RIDGE_ALPHA | baseline linear regularizado |
| rf_n_estimators | 200 | BENFORDREGRESSION_RF_N_ESTIMATORS | robustez RF |
| rf_max_depth | 8 | BENFORDREGRESSION_RF_MAX_DEPTH | controle de complexidade |
| rf_min_samples_leaf | 5 | BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | robustez em grupos pequenos |
| random_state | RANDOM_SEED (67) | BENFORDREGRESSION_RANDOM_STATE | reproducibilidade (RF e folds do K-fold) |
| n_jobs | N_JOBS | N_JOBS | paralelismo do RandomForestRegressor |
| oof_n_splits | 5 | OOF_N_SPLITS (constante do modulo) | K do K-fold dos residuos fora da amostra (menos grupos que K: K = grupos) |
| threshold_stability_alert | 0.10 | BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | alerta se abs(threshold_train_only - threshold_test_calibrated) / abs(threshold_train_only) passar do limite em 1d, 2d ou final |
| holdout_diagnostics | True | HOLDOUT_DIAGNOSTICS | calcula os residuos dos modelos da selecao no painel_train/painel_test; False = diagnosticos None (a selecao fora da amostra continua) |
| holdout_months | 3 | TEST_HOLDOUT_MONTHS | tamanho do painel_test (ultimos meses do treino) usado na selecao e no diagnostico |
| digit_batch_rows | 500_000 | BENFORDREGRESSION_DIGIT_BATCH_ROWS | lote de `_extract_leading_digits` (limita a memoria das strings intermediarias); valor <= 0 desativa os lotes (passada unica); o resultado nao depende do lote |
| mad_null_const | 1d: 0,2348; 2d: 0,2389 | MAD_NULL_CONST (constante do modulo, derivada dos vetores Benford) | E0[MAD \| n] = const / sqrt(n); normaliza o MAD antes dos quantis |
| n_band_edges_diagnostic | 50, 100, 200, 500, 1000, 5000 | N_BAND_EDGES_DIAGNOSTIC (constante do modulo) | faixas de total_validos so do diagnostico `oof_anomaly_rate_by_n` no meta |
| score_only_schema_version | 4 | SCORE_ONLY_SCHEMA_VERSION (constante do modulo) | versao do contrato do artefato; score-only e `--recalibrate` exigem >= 4 |

### 6.1 Fluxo de calibração de contamination na rodada

1. Executar com o valor atual de BENFORDREGRESSION_CONTAMINATION.
2. Avaliar em src/analyze_contamination.py.
3. Aplicar em src/set_contamination.py.
4. `python src/models/_benfordregression.py --recalibrate`: recalcula threshold_1d/2d/final com o novo valor, sem retreino (secao 14); depois `--score-only`.

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | id, emp, no_doc, tipo_doc, destino, area_depto, data_lancto, mont_mi (BRUTO, fonte dos digitos), mont_mi_z (bruto na regua do treino; so na feature media_mont_mi_z), tipo_doc_hot | modelo final (train+test); selecao Ridge vs RF e diagnostico fora da amostra (ajuste so no painel_train, avaliacao no painel_test) |
| painel_score.parquet | mesmas | inferencia por (destino, area_depto, tipo_doc, mes) |
| dict_iqr.json | `rows` (destino, area_depto, sign, avg, median) e `rows_tipo_doc` (tipo_doc, sign, avg, median) | enriquecimento de saída (avg/median por par, fallback por tipo_doc e depois global_avg/global_median do treino) |

As colunas obrigatorias (id, emp, no_doc, tipo_doc, destino, area_depto, data_lancto, tipo_doc_hot, mont_mi, mont_mi_z) sao validadas nos tres paineis (sem fallback para `mont_mi_w`/`mont_mi_wz`): a ausencia gera `KeyError` claro, impresso em stderr e registrado como evento JSON no log de execucao. `sign` (positive/negative; ausente para mont_mi NaN) e recalculado de `mont_mi` em `_prepare_reference_keys`, nao e lido do parquet.

## 8. Saídas produzidas

### 8.0 Referência de contrato de artefatos

Este documento segue o contrato base de artefatos definido em:

- src/docs/template_spec_doc_artifacts.md (governança geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (critérios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/benfordregression.parquet | Parquet snappy | lancamentos atipicos com score final |
| output/benfordregression.csv | CSV BRL | saída operacional |
| model_artifacts/benfordregression.joblib | joblib lz4 | modelos 1d/2d, area_encoder, tipo_doc_encoder, periods_map, fallback_dict, thresholds e bloco `recalibration` |
| model_artifacts/benfordregression_meta.json | JSON | métricas de treino/teste, estabilidade, `feature_names`, `tipo_doc_vocabulary` (sem contagens do score: secao 13) |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental (normalizado; 'AUTO' para nulo/vazio) | Segmentacao (chave do grupo) |
| destino | str | Destino do pagamento | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag final | 1 = anomalo |
| atipico_degree | float | Grau final | mean(mad_1d_norm, mad_2d_norm) / threshold_final (mad_1d_norm e mad_2d_norm = razao MAD / E0[MAD \| n] dividida por threshold_1d e threshold_2d); > 1 = atipico |
| is_new_account | bool | Par novo no score | True = par (destino, area_depto) sem grupo mensal no treino |
| avg | float | Media referência | Contextualizacao (par destino+area_depto+sign -> tipo_doc+sign -> global) |
| median | float | Mediana referência | Contextualizacao robusta (mesma hierarquia) |

CSV: `;`, `data_lancto` dd/mm/aaaa e mont_mi, mont_mi_z, atipico_degree, avg e median em BRL (1.234,56), no mesmo formato dos demais modelos; NaN/inf viram vazio.

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_benfordregression
- **Campo de grau:** atipico_degree_benfordregression
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida schema (mont_mi e mont_mi_z obrigatorios).
2. Prepara chaves (destino e tipo_doc como str; area vazia/nula -> AUTO; mont_mi NaN -> sign ausente) e extrai os digitos de cada linha UMA vez (`DIGIT_COLUMNS`, int8; train_full herda os de painel_train/painel_test no concat, e os datasets do modelo final e da selecao os reaproveitam).
3. Constroi os encoders (area_encoder, tipo_doc_encoder) e o historico de periodos por (destino, area_depto); o dataset de regressao do modelo final (train+test, encoders e historico de train+test) e os datasets da selecao (painel_train e painel_test, encoders e historico so do painel_train), todos por (destino, area_depto, tipo_doc, ano_mes) (mes como codigo inteiro datetime64[M]; o rotulo AAAA-MM e formatado so para os meses unicos; `df.loc` do filtro copia so as colunas usadas, `DATASET_SOURCE_COLUMNS`).
4. Seleciona Ridge vs RF fora da amostra para 1d e 2d (`_train_and_select`: ajuste no painel_train, R2 no painel_test) e reajusta o tipo escolhido em train+test (`_fit_regressor`); thresholds de decisao (threshold_1d, threshold_2d, threshold_final) a partir de residuos K-fold do dataset de train+test (`_compute_decision_thresholds`).
5. Diagnostico fora da amostra com os modelos da selecao (HOLDOUT_DIAGNOSTICS); com False, loga "diagnosticos desativados".
6. Persiste payload e meta atomicamente (temporario + `os.replace`).
7. Score (`score_pipeline`): carrega o artefato, pontua o painel_score por (destino, area_depto, tipo_doc, ano_mes) (`_score_panel`; grupos abaixo do minimo nao pontuados) e propaga para cada lancamento o grupo do seu mes e tipo_doc (`_merge_group_scores`, merge `many_to_one` com checagem de integridade de linhas).
8. Filtra os atipicos, enriquece so essas linhas com dict_iqr (mesma saida de enriquecer tudo e filtrar depois, sem copiar o painel inteiro) e grava parquet e CSV.

Desempenho: medicoes herdadas do argos_account (treino 66,9 s -> 45,4 s, pico 4,74 GB -> 4,12 GB, score 5,1 s -> 2,9 s no painel de 6 milhoes, com o grupo sem tipo_doc); na base de pagamentos [VERIFICAR COM AUTOR].

Consumidores externos (ex.: analyze_contamination) devem usar `score_rows_atipico_degree(score_df, payload)`, que devolve o atipico_degree de cada linha com a mesma granularidade (destino, area_depto, tipo_doc, ano_mes) e os thresholds do payload (aceita `periods_map` em `"destino|area_depto"` ou tupla).

### 9.2 Sinal e threshold

- atipico_degree = mean(r_1d / threshold_1d, r_2d / threshold_2d) / threshold_final, r = MAD / E0[MAD | total_validos] (como em `_score_groups` e `score_combination`/`mad_normalization` no meta)
- atipico = 1 quando atipico_degree > 1.0; `threshold_calibration.oof_anomaly_rate` no meta registra a taxa K-fold do treino (~ contamination)

### 9.3 Features utilizadas

Base numerica (`BASE_FEATURE_NAMES`), seguida dos one-hot na ordem dos encoders (`_build_feature_names`):

- log_n_lancamentos (log1p do total de lancamentos com digito valido no grupo)
- pct_tipo_doc_auto (media de tipo_doc_hot no grupo; 0 ou 1, ver premissa 4)
- media_mont_mi_z
- sin_mes
- cos_mes
- n_periodos_historico (meses distintos do par (destino, area_depto) no treino; par desconhecido -> 0)
- `area_depto=<valor>`: one-hot de area_depto (vocabulario do treino, ordem alfabetica; desconhecida -> vetor nulo)
- `tipo_doc=<valor>`: one-hot de tipo_doc (vocabulario do treino, ordem alfabetica; desconhecido -> vetor nulo)

No score-only, `feature_names` do artefato deve coincidir com as features geradas pelos encoders persistidos; divergencia gera `ValueError` pedindo retreino.

## 10. Logging e drift

- execution log em 7 etapas no treino (carregar paineis; validar colunas; preparar chaves; construir datasets de regressao; selecionar, reajustar e calibrar thresholds; diagnosticos fora da amostra; persistir modelo) e 5 etapas prefixadas `score-only` no score (carregar artefato; carregar e preparar painel_score; construir dataset de score por (destino, area_depto, tipo_doc, mes) e calcular MAD; propagar, enriquecer e filtrar; salvar saidas), na execucao padrao e no modo score-only.
- drift log so no score (`stage = "score_only"`) com threshold_1d/2d/final, contagens do score (score_groups, score_groups_scored, score_groups_fallback, score_groups_zero_validos, score_groups_below_min, score_groups_new_account, score_rows_no_date, atipico_groups), score_rows, score_rows_after_merge, anomaly_rows, anomaly_groups, exceedance_rate_1d/2d e artifact_created_at. Os diagnosticos fora da amostra ficam no meta (bloco abaixo) e no execution log do treino.
- meta: `r2_1d_ridge_holdout`, `r2_1d_rf_holdout`, `r2_2d_ridge_holdout`, `r2_2d_rf_holdout` (as chaves antigas `r2_*` repetem os mesmos valores), `model_selection`, `selection_train_groups`, `test_groups` (grupos do painel_test da selecao), `feature_names`, `feature_encoding`, `tipo_doc_vocabulary` (lista de tipo_doc na ordem do `tipo_doc_encoder`), `scoring_granularity` e o bloco `holdout_diagnostics = {enabled, method, holdout_months, threshold_train_only, threshold_test_calibrated, anomaly_rate_test, contamination, threshold_delta_abs, threshold_delta_rel, threshold_stability_warning, n_test, granularity}` com thresholds e deltas por teste (`{"1d": ..., "2d": ..., "final": ...}`); `threshold_calibration = {source, n_splits, n_groups, oof_anomaly_rate, oof_anomaly_rate_by_n, rule}` (`oof_anomaly_rate_by_n`: `{faixa de total_validos: {groups, anomaly_rate}}`); `mad_normalization = {rule, mad_null_const, caveat}`; as chaves top-level antigas (`threshold_test_calibrated_1d/2d`, `threshold_delta_abs_1d/2d`, `threshold_delta_rel_1d/2d`, `threshold_stability_warning`) repetem os valores do bloco (None quando desativado).
- `holdout_diagnostics.granularity` descreve os grupos como (destino, area_depto, tipo_doc, ano_mes), a mesma chave do dataset.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benfordregression.py | 50 | classes `TestBenfordRegression`, `TestBenfordRegressionScoreOnly`, `TestBenfordRegressionHoldout`, `TestBenfordRegressionRound4`, `TestBenfordRegressionRecalibrate` e `TestBenfordRegressionRound6`: vetores universais, `_extract_leading_digits` e `_build_regression_dataset` diretos (digitos de mont_mi bruto, grupos mensais com tipo_doc), fallback, regra de atipico, propagacao pelo mes e tipo_doc do lancamento (mesmo destino/area/mes com outro tipo_doc nao herda o score), metadados obrigatorios, thresholds K-fold, selecao fora da amostra, diagnostico, score-only, CSV BRL, treino apartado do score, recalibracao sem retreino, E0[MAD \| n] por simulacao, digitos extraidos uma vez e gravacao atomica. Contagem por `def test_`; suite portada do argos_account e ainda nao verificada neste repositorio [VERIFICAR COM AUTOR] |
| tests/test_score_only_roundtrip.py | [VERIFICAR COM AUTOR] | `-k benfordregression`: treino+score vs score-only com saida identica e artefato inalterado; `--train-only` sem painel_score seguido de `--score-only` |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos, `score_groups_new_account` e drift_stats por período.
4. Revisar casos top degree com apoio de avg/median.

## 12. Modo score-only (inferencia com artefato existente)

- `python src/models/_benfordregression.py --score-only` carrega `model_artifacts/benfordregression.joblib` + `benfordregression_meta.json` (e `dict_iqr.json`), pontua apenas `painel_score` e grava `output/benfordregression.csv|.parquet` e os logs, sem treinar e sem alterar nenhum artefato.
- Exige artefato gerado pela versao atual do codigo (`score_only_schema_version >= 4` no meta, com `global_avg`, `global_median`, threshold_1d/2d e threshold_final; no payload `model_1d/2d`, `model_*_selected`, thresholds, `feature_names`, `area_encoder`, `tipo_doc_encoder`, `periods_map` e `fallback_dict`). Artefato antigo gera erro pedindo retreino (v2: thresholds sobre o MAD bruto; v3: grupo sem tipo_doc e one-hot fixo do primeiro digito da conta).
- O threshold nunca e recalculado no score-only; o `painel_score` deve ter sido gerado com o mesmo `ruler.json`/`dict_iqr.json` do treino (`python src/features.py --score-only`).
- Teste de ida e volta: `tests/test_score_only_roundtrip.py -k benfordregression`.
- Execucao paralela com outros modelos: `python src/run_pipeline.py models --models benfordregression,... [--score-only]`.

## 13. Treino apartado do score (`--train-only`)

- `python src/models/_benfordregression.py --train-only` treina (painel_train + painel_test) e persiste `model_artifacts/benfordregression.joblib` + `benfordregression_meta.json` sem ler `painel_score` (pode nem existir) e sem gravar `output/benfordregression.*`.
- A execucao padrao e `train_pipeline()` (7 etapas no execution log) seguido de `score_pipeline()` (o mesmo codigo do `--score-only`): o artefato do `--train-only` e o mesmo da execucao padrao e `--train-only` seguido de `--score-only` gera output identico.
- O meta do treino nao guarda nada derivado do painel_score: contagens `score_groups*`/`score_rows_no_date`, `score_rows`, `score_rows_after_merge`, `anomaly_rows`, `anomaly_groups`, `exceedance_rate_1d/2d` e drift stats ficam no drift log do score (`stage = "score_only"`, gravado tambem na execucao padrao).
- Orquestrador: `python src/run_pipeline.py models --models benfordregression --train-only` (nao exige painel_score).

## 14. Recalibracao de contamination sem retreino (`--recalibrate`)

A contamination nao entra no ajuste dos regressores: so define os quantis t1, t2 e threshold_final sobre as razoes MAD / E0[MAD | n] de residuos K-fold. `python src/models/_benfordregression.py --recalibrate` (`main(recalibrate=True)`) recalcula os tres limites sem ler paineis nem pontuar:

- **Payload (`benfordregression.joblib`)**: `contamination`, `recalibration_schema_version = 1` e `recalibration = {schema_version, degree_orientation = "maior = mais atipico", reference: {mad_ratio_1d, mad_ratio_2d}, total_validos, mad_null_const, rule, holdout, oof, n_splits}`. `mad_ratio_1d`/`mad_ratio_2d` (float64): razao MAD / E0[MAD | n] K-fold (ou dentro da amostra se `oof = False`) de cada grupo (destino, area_depto, tipo_doc, ano_mes) do dataset de ajuste (train+test), `train_groups` valores; `total_validos` (int64, fora de `reference`) so alimenta `oof_anomaly_rate_by_n`; `holdout = {aux_ratio_1d, aux_ratio_2d (K-fold do auxiliar no painel_train), test_ratio_1d, test_ratio_2d (painel_test pelo auxiliar)}` ou None (diagnostico desativado ou painel_train sem grupos). O `analyze_contamination` reconstroi o degree de `reference` com `_combined_degree`/`_quantile_threshold` deste modulo. O meta registra `recalibration_schema_version`, `recalibration_rule` e `contamination`.
- **Regra**: `_thresholds_from_ratios` (a mesma do treino; reproduz os limites exatamente): t1/t2 = quantil 1-contamination de mad_ratio_1d/mad_ratio_2d; degree = mean(r_1d / t1, r_2d / t2); threshold_final = quantil 1-contamination do degree; `oof_anomaly_rate` e `oof_anomaly_rate_by_n` recalculados. O bloco `holdout_diagnostics` e recalculado por `_holdout_from_ratios` (a mesma do treino); sem `recalibration.holdout`, o bloco do meta e mantido so com a nova contamination.
- **Gravacao**: le BENFORDREGRESSION_CONTAMINATION do config; igual a do artefato -> no-op com mensagem (exit 0). Senao atualiza `threshold_1d/2d/final` e `contamination` do payload; no meta as mesmas chaves + `threshold_calibration`, `holdout_diagnostics` (e chaves de compatibilidade), `parameters.contamination`, `recalibrated_at` e `recalibration_history` (`{at, contamination_anterior, threshold_anterior (final), contamination_nova, threshold_novo (final), threshold_1d_novo, threshold_2d_novo}`); gravacao atomica (temporario + `os.replace`), evento JSON no pipeline_log e print curto.
- **Artefato sem `recalibration`** (ou outro `recalibration.schema_version`), ou com `score_only_schema_version < 4`: `RuntimeError` pedindo retreino. A mensagem distingue v2 (MAD bruto, sem normalizacao por E0) e v3 (grupo sem tipo_doc na chave).
- Testes: `tests/test_benfordregression.py::TestBenfordRegressionRecalibrate`.
