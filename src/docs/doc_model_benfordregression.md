# doc_model_benfordregression.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_benfordregression.py
- **Tipo:** Detector de anomalia por Benford adaptativo via regressao supervisionada por grupos
- **Posicao no ensemble:** votante 10 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 3 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/10 ate fim da etapa 10/10) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Estimular um baseline Benford contextualizado por conta/area e sazonalidade, reduzindo falsos positivos de uma Benford universal unica.

## 3. Fundamentação teórica

O modelo aprende frequencias esperadas de digitos por grupo usando regressao multivariada. O desvio observado vs previsto e medido por MAD (1o e 2o digitos), normalizado por thresholds calibrados no treino.

No pipeline:

- mad_1d = mean(abs(freq_real_1d - freq_pred_1d))
- mad_2d = mean(abs(freq_real_2d - freq_pred_2d))
- mad_1d_norm = mad_1d / threshold_1d
- mad_2d_norm = mad_2d / threshold_2d
- atipico_degree = max(mad_1d_norm, mad_2d_norm)
- atipico = 1 quando atipico_degree > 1.0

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
Depois normaliza por thresholds calibrados:
$$
degree=\max\left(\frac{MAD_{1d}}{T_{1d}},\frac{MAD_{2d}}{T_{2d}}\right)
$$
Se $degree>1$, o grupo excede o comportamento esperado.

Intuição: o modelo separa "desvio estrutural" (mudanca real de padrão) de "desvio explicavel pelo contexto" (sazonalidade, perfil de conta/area).

## 4. Adaptações para o contexto BNDES

1. Treino por grupos conta/area com agregação mensal e mínimo de lancamentos.
2. Duplo alvo (1d e 2d) para capturar padroes distintos de desvio.
3. Seleção automática entre Ridge e Random Forest por R2 em teste.
4. Fallback hierarquico (conta+area -> conta_1d -> global) para cobertura total.
5. Flag explicita is_new_account no output final.

## 5. Premissas adotadas

1. Desvios Benford sao mais informativos quando condicionados ao contexto do grupo.
2. contamination inicial de 0,25% na calibração de thresholds.
3. score por grupo e propagado para todos os lancamentos do grupo.

## 6. Parametros configurados

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| BENFORDREGRESSION_CONTAMINATION | 0.036 | Taxa alvo de anomalias. |
| BENFORDREGRESSION_MIN_LANCAMENTOS | OOV_CUT (30) | Minimo de amostras por grupo. |
| BENFORDREGRESSION_RIDGE_ALPHA | 1.0 | Regularizacao ridge. |
| BENFORDREGRESSION_RF_N_ESTIMATORS | 200 | Arvores no RandomForest auxiliar. |
| BENFORDREGRESSION_RF_MAX_DEPTH | 8 | Profundidade maxima no RF auxiliar. |
| BENFORDREGRESSION_RF_MIN_SAMPLES_LEAF | 5 | Minimo por folha no RF auxiliar. |
| BENFORDREGRESSION_RANDOM_STATE | RANDOM_SEED (67) | Reprodutibilidade. |
| BENFORDREGRESSION_THRESHOLD_STABILITY_ALERT | 0.10 | Alerta de estabilidade de threshold. |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | id, emp, no_doc, tipo_doc, destino, area_depto, data_lancto, mont_mi/mont_mi_w, mont_mi_z/mont_mi_wz, tipo_doc_hot | treino e calibração |
| painel_score.parquet | mesmas + chaves para merge por grupo | inferencia |
| dict_iqr.json | avg/median por par destino-area_depto | enriquecimento de saída |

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
| model_artifacts/benfordregression.joblib | joblib lz4 | modelos 1d/2d, encoders, fallback_dict e thresholds |
| model_artifacts/benfordregression_meta.json | JSON | métricas de treino/teste/score, estabilidade e drift |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| destino | str | Destino contabil | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| mont_mi_z | float | Valor padronizado | Magnitude relativa |
| atipico | int8 | Flag final | 1 = anomalo |
| atipico_degree | float32 | Grau final | max(mad_1d_norm, mad_2d_norm) |
| is_new_account | bool | Conta nova no score | True = nao observada no treino para previsão do grupo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_benfordregression
- **Campo de grau:** atipico_degree_benfordregression
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida schema.
2. Prepara chaves e padroniza colunas monetarias.
3. Construi datasets de regressao (train/test) por grupo.
4. Treina modelos 1d e 2d (Ridge vs RF) e seleciona por R2.
5. Calibra thresholds por quantil em train e mede estabilidade em test.
6. Calcula score por grupo no painel_score e propaga para linhas.
7. Enriquece com dict_iqr, filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = max(mad_1d / threshold_1d, mad_2d / threshold_2d)
- atipico = 1 quando atipico_degree > 1.0

### 9.3 Features utilizadas

- log_n_lancamentos
- pct_tipo_doc_auto
- media_mont_mi_z
- sin_mes
- cos_mes
- destino_1d_enc
- area_depto_enc
- n_periodos_historico

## 10. Logging e drift

- execution log em 10 etapas com grupos de treino/teste/score e estabilidade de threshold.
- drift log com threshold_1d/2d, score_rows, anomaly_rows, score_groups e score_groups_fallback.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benfordregression.py | 7 | vetores universais, fallback, regra de atipico, integridade de merge e metadados obrigatorios |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

