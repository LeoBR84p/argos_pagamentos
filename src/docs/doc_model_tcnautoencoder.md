# doc_model_tcnautoencoder.md

Última versão em: 31/03/2026

## 1. Identificação

- **Arquivo:** src/models/_tcnautoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrução temporal (TCN Autoencoder)
- **Posicao no ensemble:** votante 5 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 7 h 32 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/13 ate fim da etapa 13/13) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Detectar anomalias que dependem de padrão temporal por grupo (emp, destino, area_depto), nao capturadas integralmente por modelos pontuais.

## 3. Fundamentação teórica

O modelo aplica convolucoes temporais sobre janelas de tamanho fixo e reconstrui a sequência escalar. O erro medio da janela final (endpoint) define o grau de anomalia por lancamento.

No pipeline:

- recon_error_window = mean((x_recon_seq - x_scalar_seq)^2)
- threshold = quantil(1 - anomaly_significance_level) no conjunto de validação
- atipico_degree = recon_error_window no endpoint da janela
- atipico = 1 quando atipico_degree > threshold

**Referências (ABNT):**

- BAI, S.; KOLOTER, J. Z.; KOLTUN, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuição e Modelo Matemático (Didático)

O TCN autoencoder aplica a logica de reconstrução do autoencoder em sequencias. Em vez de olhar um ponto isolado, ele aprende padroes temporais locais da janela.

Com uma sequência $X\in\mathbb{R}^{T\times p}$:

1. encoder temporal convolucional produz representacao latente $Z$;
2. decoder temporal reconstrui $\hat{X}$.

Perda media na janela:
$$
\mathcal{L}(X,\hat{X})=\frac{1}{Tp}\sum_{t=1}^{T}\sum_{j=1}^{p}(X_{t,j}-\hat{X}_{t,j})^2
$$
No pipeline, o erro da janela e atribuido ao endpoint (ultimo evento da janela), gerando:
$$
degree=\mathcal{L}(X,\hat{X}),\qquad atipico=\mathbb{1}[degree>T_h]
$$

Intuição: o modelo detecta "quebras de ritmo" temporal. Mesmo que cada ponto isolado pareca normal, a sequência como um todo pode ser inconsistente e gerar erro alto.

## 4. Adaptações para o contexto BNDES

1. Janela deslizante por grupo de negocio (emp, conta, area).
2. Exclusao de grupos com sequência insuficiente (< sequence_length).
3. Score por janela propagado apenas ao endpoint (linha final da janela).
4. SHAP temporal com peak timestep e peak contribution.
5. Persistência de embeddings dedicados do TCN para rastreabilidade.

## 5. Premissas adotadas

1. Dependencias temporais curtas (24 eventos) sao relevantes para o contexto.
2. Anomalia e atribuida ao endpoint da janela, preservando causalidade operacional.
3. contamination operacional inicial e refletido por significance de 0,5%.

## 6. Parametros configurados

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| EMBEDDING_DIM | 10 | Dimensao de embedding categorial. |
| TCN_AUTOENCODER_CONFIG.device | cpu | Execucao em CPU por padrao. |
| TCN_AUTOENCODER_CONFIG.random_state | 67 | Reprodutibilidade. |
| TCN_AUTOENCODER_CONFIG.score_batch_size | 32768 | Lote para inferencia e SHAP. |
| TCN_AUTOENCODER_CONFIG.shap_sample | 200 | Amostra de fundo para explicabilidade. |
| TCN_AUTOENCODER_CONFIG.train_num_workers | 4 | Workers no DataLoader. |
| TCN_AUTOENCODER_CONFIG.sequence_length | 24 | Janela temporal por amostra. |
| TCN_AUTOENCODER_CONFIG.bottleneck_channels | 12 | Canais do gargalo temporal. |
| TCN_AUTOENCODER_CONFIG.bottleneck_time | 5 | Compressao temporal no gargalo. |
| TCN_AUTOENCODER_CONFIG.dropout | 0.10 | Regularizacao do TCN. |
| TCN_AUTOENCODER_CONFIG.kernel_size | 3 | Kernel das convolucoes temporais. |
| TCN_AUTOENCODER_CONFIG.batch_size | 3072 | Lote de treino. |
| TCN_AUTOENCODER_CONFIG.epochs | 80 | Maximo de epocas. |
| TCN_AUTOENCODER_CONFIG.learning_rate | 7e-4 | Taxa de aprendizado AdamW. |
| TCN_AUTOENCODER_CONFIG.scheduler_factor | 0.3 | Fator de reducao de LR. |
| TCN_AUTOENCODER_CONFIG.scheduler_patience | 2 | Paciencia do scheduler. |
| TCN_AUTOENCODER_CONFIG.patience | 6 | Paciencia de early stopping. |
| TCN_AUTOENCODER_CONFIG.weight_decay | 0.0 | Sem L2 no treino padrao. |
| TCN_AUTOENCODER_CONFIG.gradient_clip | 1.0 | Clipping de gradiente. |
| TCN_AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | Quantil de calibracao do threshold. |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares + destino + area_depto + data_lancto + chaves base | treino temporal |
| painel_score.parquet | mesmas colunas | inferencia temporal |
| dict_iqr.json | avg/median | enriquecimento de saída |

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
| output/tcnautoencoder.parquet | Parquet snappy | lancamentos atipicos com SHAP temporal |
| output/tcnautoencoder.csv | CSV BRL | saída operacional |
| model_artifacts/tcnautoencoder.pt | checkpoint torch | pesos do TCN autoencoder |
| model_artifacts/tcnautoencoder_meta.json | JSON | threshold, histórico, config e drift |
| model_artifacts/dict_account_tcnautoencoder.json | JSON | embeddings de conta do TCN |
| model_artifacts/dict_unit_tcnautoencoder.json | JSON | embeddings de area do TCN |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| destino | str | Conta/destino contabil | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Erro de reconstrução temporal | maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |
| shap_peak_timestep | int32 | passo temporal mais influente | local da maior contribuição SHAP |
| shap_peak_contribution | float32 | contribuição maxima temporal | magnitude da explicacao |
| shap_mont_mi_z | float32 | contribuição SHAP | impacto da feature no erro |
| shap_tipo_doc_hot | float32 | contribuição SHAP | impacto da feature no erro |
| shap_sin_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_cos_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_dias_ultimo | float32 | contribuição SHAP | impacto da feature no erro |
| shap_e_primeiro | float32 | contribuição SHAP | impacto da feature no erro |
| shap_log1p_var_median_3m | float32 | contribuição SHAP | impacto da feature no erro |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_tcnautoencoder
- **Campo de grau:** atipico_degree_tcnautoencoder
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida schema.
2. Prepara referências e vocabulos de embeddings.
3. Monta matrizes escalares/indices em NPY.
4. Construi janelas deslizantes por grupo.
5. Treina TCN autoencoder com early stopping.
6. Calibra threshold no conjunto de validação.
7. Pontua janelas de score, projeta para endpoints e enriquece saída.
8. Gera SHAP temporal e persiste artefatos.

### 9.2 Sinal e threshold

- atipico_degree = erro de reconstrução da janela endpoint
- atipico = 1 quando atipico_degree > threshold

### 9.3 Features utilizadas

- Escalares: mont_mi_z/mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Embeddings: destino e area_depto.
- Estrutura temporal: janelas de comprimento sequence_length.

## 10. Logging e drift

- execution log em 13 etapas com contagem de janelas e grupos excluidos por sequência curta.
- drift log com threshold_degree, score_windows, anomaly_windows, score_rows e anomaly_rows.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_tcn_autoencoder.py | 10 | preparo de features, janelas, threshold, stats globais e SHAP temporal |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

