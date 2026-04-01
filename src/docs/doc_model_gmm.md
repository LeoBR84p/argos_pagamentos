# doc_model_gmm.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_gmm.py
- **Tipo:** Detector de anomalia por mistura gaussiana (GMM)
- **Posicao no ensemble:** votante 11 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/7 ate fim da etapa 7/7) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Modelar a densidade normal esperada e detectar pontos de baixa probabilidade com score de outlier baseado em GMM.

## 3. Fundamentação teórica

O GMM ajusta uma mistura de gaussianas por EM e converte baixa densidade em score de anomalia.

No pipeline:

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

**Referências (ABNT):**

- PYOD DEVELOPERS. pyod.models.gmm.GMM. PyOD Documentation, 2025. Disponivel em: <https://pyod.readthedocs.io/en/latest/pyod.models.html#pyod.models.gmm.GMM>. Acesso em: 15 mar. 2026.
- SCIKIT-LEARN DEVELOPERS. sklearn.mixture.GaussianMixture. Disponivel em: <https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html>. Acesso em: 15 mar. 2026.

### 3.1 Intuição e Modelo Matemático (Didático)

GMM modela os dados como mistura de distribuições gaussianas. Cada componente representa um "regime" estatístico; a soma ponderada explica a densidade observada.

Forma da mistura:
$$
p(x)=\sum_{m=1}^{M}\pi_m\,\mathcal{N}(x\mid \mu_m,\Sigma_m),\quad \sum_m\pi_m=1
$$
O ajuste e feito por EM (Expectation-Maximization), alternando:

1. E-step: responsabilidades de cada componente por ponto.
2. M-step: atualização de $\pi_m,\mu_m,\Sigma_m$.

Pontos com baixa verossimilhanca $p(x)$ tendem a receber maior score de anomalia. Intuição: se um ponto nao se encaixa bem em nenhum componente da mistura, ele e raro.

## 4. Adaptações para o contexto BNDES

1. Uso de 7 features escalares (sem embeddings).
2. n_components=1 como baseline com BIC/AIC monitorados para calibração futura.
3. Registro explicito de convergencia EM, n_iter e lower_bound.
4. Calibração de threshold no painel_test com alerta de estabilidade.

## 5. Premissas adotadas

1. Aproximacao gaussiana unica e util como baseline robusto no ensemble.
2. contamination inicial de 0,25%.
3. Cap de treino de 100k preserva custo sob controle.

## 6. Parametros configurados

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| GMM_N_COMPONENTS | 1 | Numero de componentes gaussianas. |
| GMM_COVARIANCE_TYPE | full | Matriz de covariancia completa. |
| GMM_TOL | 1e-3 | Tolerancia de convergencia. |
| GMM_REG_COVAR | 1e-6 | Regularizacao numerica da covariancia. |
| GMM_MAX_ITER | 100 | Maximo de iteracoes EM. |
| GMM_N_INIT | 1 | Reinicializacoes do ajuste. |
| GMM_CONTAMINATION | 0.009 | Taxa alvo de anomalias. |
| GMM_SCORE_BATCH_SIZE | 250000 | Lote de scoring. |
| GMM_TRAINING_ROWS_CAP | 100000 | Teto de linhas no treino. |
| GMM_RANDOM_STATE | RANDOM_SEED (67) | Reprodutibilidade. |
| GMM_THRESHOLD_STABILITY_ALERT | 0.10 | Alerta para variacao de threshold. |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares | Treino e calibração |
| painel_score.parquet | mesmas + campos base | Inferencia |
| dict_iqr.json | avg/median por par destino-area_depto | Enriquecimento |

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
| output/gmm.parquet | Parquet snappy | Registros atipicos com degree |
| output/gmm.csv | CSV BRL | Saída operacional |
| model_artifacts/gmm.joblib | joblib lz4 | Modelo + pesos/componentes |
| model_artifacts/gmm_meta.json | JSON | thresholds, convergencia EM, BIC/AIC e drift |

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
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Score GMM | Maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_gmm
- **Campo de grau:** atipico_degree_gmm
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida colunas.
2. Prepara treino e aplica cap.
3. Treina GMM e coleta convergencia/BIC/AIC.
4. Calibra threshold no painel_test.
5. Pontua painel_score em lotes.
6. Enriquece com dict_iqr por par (destino, area_depto), filtra atipicos e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = decision_function(x)
- atipico = 1 quando atipico_degree > threshold_train_model

### 9.3 Features utilizadas

- mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Sem embeddings.

## 10. Logging e drift

- execution log em 7 etapas.
- drift log com threshold_train_model, threshold_test_calibrated, rates, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_gmm.py | 12 | sinal, threshold positivo, batch scoring, convergencia, BIC/AIC e metadados completos |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

