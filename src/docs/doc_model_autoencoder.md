# doc_model_autoencoder.md

Última versão em: 29/03/2026

## 1. Identificação

- **Arquivo:** src/models/_autoencoder.py
- **Tipo:** Detector de anomalia por erro de reconstrução (autoencoder denso)
- **Posicao no ensemble:** votante 4 de 15 elegiveis (catálogo com 16 modelos; Benford padrão e check estrutural)
- **Execução típica:** 61 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/13 ate fim da etapa 13/13) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Aprender padrão normal de comportamento contabil em features escalares + embeddings e detectar desvios por erro de reconstrução.

## 3. Fundamentação teórica

O autoencoder comprime e reconstrui apenas as features escalares, usando embeddings de conta e area como contexto de entrada. Valores com erro acima do quantil definido tornam-se anomalos.

No pipeline:

- recon_error = mean((x_recon - x_scalar)^2)
- threshold = quantil(1 - anomaly_significance_level) no painel_test
- atipico_degree = recon_error
- atipico = 1 quando atipico_degree > threshold

**Referências (ABNT):**

- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. Deep Learning. Cambridge: MIT Press, 2016.
- LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.

### 3.1 Intuição e Modelo Matemático (Didático)

Um autoencoder aprende uma compressão do comportamento normal. Se uma observacao nao pode ser bem reconstruida a partir desse "resumo latente", ela tende a ser anomala.

Estrutura:

1. Encoder: $z = f_\theta(x)$ (comprime entrada).
2. Decoder: $\hat{x}=g_\phi(z)$ (reconstroi).

Função de perda (MSE nas features escalares):
$$
\mathcal{L}(x,\hat{x})=\frac{1}{p}\sum_{j=1}^{p}(x_j-\hat{x}_j)^2
$$
No score:
$$
degree(x)=\mathcal{L}(x,\hat{x}),\qquad atipico(x)=\mathbb{1}[degree(x)>T]
$$

Intuição: dados frequentes no treino sao comprimidos/reconstruidos com erro baixo; padroes raros geram erro alto. Embeddings de conta/area fornecem contexto para a reconstrução.

## 4. Adaptações para o contexto BNDES

1. Entrada hibrida: 7 escalares + embeddings treinados de conta e area.
2. Reconstrução focada nas 7 features escalares (saída do decoder).
3. Denoising parcial no treino para robustez.
4. Threshold calibrado em painel_test por significancia operacional.
5. Explicabilidade SHAP por feature escalar no conjunto atipico.

## 5. Premissas adotadas

1. Padrão normal e comprimivel em espaco latente pequeno.
2. contamination operacional inicial mapeado por significancia de 0,5% no threshold.
3. Embeddings OOV/AUTO garantem inferencia para categorias nao vistas.

## 6. Parametros configurados

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| EMBEDDING_DIM | 10 | Dimensao de embedding categorial. |
| AUTOENCODER_CONFIG.device | cpu | Execucao em CPU por padrao. |
| AUTOENCODER_CONFIG.random_state | 67 | Reprodutibilidade. |
| AUTOENCODER_CONFIG.score_batch_size | 32768 | Lote para inferencia e SHAP. |
| AUTOENCODER_CONFIG.shap_sample | 200 | Amostra de fundo para explicabilidade. |
| AUTOENCODER_CONFIG.train_num_workers | 4 | Workers no DataLoader. |
| AUTOENCODER_CONFIG.batch_size | 4096 | Lote de treino. |
| AUTOENCODER_CONFIG.noise_std | 0.05 | Intensidade de ruido no denoising. |
| AUTOENCODER_CONFIG.noise_fraction_train | 0.1 | Fracao de amostras com ruido por epoca. |
| AUTOENCODER_CONFIG.dropout_rate | 0.20 | Regularizacao de rede. |
| AUTOENCODER_CONFIG.learning_rate | 1e-3 | Taxa de aprendizado AdamW. |
| AUTOENCODER_CONFIG.weight_decay | 5e-4 | Regularizacao L2. |
| AUTOENCODER_CONFIG.scheduler_factor | 0.3 | Fator de reducao de LR. |
| AUTOENCODER_CONFIG.scheduler_patience | 7 | Paciencia do scheduler. |
| AUTOENCODER_CONFIG.early_stopping_patience | 10 | Paciencia de early stopping. |
| AUTOENCODER_CONFIG.epochs | 100 | Maximo de epocas. |
| AUTOENCODER_CONFIG.layer_dims | [16, 8] | Camadas ocultas do encoder/decoder. |
| AUTOENCODER_CONFIG.bottleneck_dim | 6 | Dimensao do gargalo. |
| AUTOENCODER_CONFIG.anomaly_significance_level | 0.005 | Quantil de calibracao do threshold. |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| painel_train.parquet + painel_test.parquet | 7 escalares + destino + area_depto + chaves base | treino e calibração |
| painel_score.parquet | mesmas + campos base | inferencia |
| model_artifacts/ruler.json | mean/std de mont_mi_w, dias_ultimo e log1p_var_median_3m | padronizacao aplicada no autoencoder |
| dict_iqr.json | avg/median por grupo/fallback | enriquecimento |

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
| output/autoencoder.parquet | Parquet snappy | lancamentos atipicos com degree + SHAP |
| output/autoencoder.csv | CSV BRL | saída operacional |
| model_artifacts/autoencoder.pt | checkpoint torch | pesos do modelo |
| model_artifacts/autoencoder_meta.json | JSON | config, threshold, histórico e drift |
| model_artifacts/dict_account_autoencoder.json | JSON | embedding de destino + OOV/AUTO |
| model_artifacts/dict_unit_autoencoder.json | JSON | embedding de area_depto + OOV/AUTO |

### 8.2 Campos de output

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| id | str | Identificador | Chave técnica |
| emp | str | Empresa | Contexto |
| no_doc | str | Documento | Contexto |
| tipo_doc | str | Tipo documental | Contexto |
| destino | str | Destino do pagamento | Segmentacao |
| area_depto | str | Area/depto | Segmentacao |
| data_lancto | date | Data | Contexto temporal |
| mont_mi | float | Valor monetario | Montante observado |
| atipico | int8 | Flag | 1 = anomalo |
| atipico_degree | float32 | Erro de reconstrução | maior = mais anomalo |
| avg | float | Media referência | Contextualizacao |
| median | float | Mediana referência | Contextualizacao robusta |
| shap_mont_mi_z | float32 | contribuição SHAP | impacto da feature no erro |
| shap_tipo_doc_hot | float32 | contribuição SHAP | impacto da feature no erro |
| shap_sin_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_cos_data | float32 | contribuição SHAP | impacto da feature no erro |
| shap_dias_ultimo | float32 | contribuição SHAP | impacto da feature no erro |
| shap_e_primeiro | float32 | contribuição SHAP | impacto da feature no erro |
| shap_log1p_var_median_3m | float32 | contribuição SHAP | impacto da feature no erro |

### 8.3 Contribuição ao ensemble

- **Campo de voto:** atipico_autoencoder
- **Campo de grau:** atipico_degree_autoencoder
- **Direção:** maior atipico_degree = maior anomalia.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega paineis e valida schema.
2. Prepara chaves e normaliza categorias.
3. Carrega ruler.json e aplica z-score em dias_ultimo e log1p_var_median_3m; monta matriz escalar e indices categóricos.
4. Treina autoencoder com early stopping.
5. Calibra threshold no painel_test.
6. Pontua painel_score e gera mascaras atipicas.
7. Enriquece com dict_iqr, calcula SHAP e persiste saídas/artefatos.

### 9.2 Sinal e threshold

- atipico_degree = recon_error
- atipico = 1 quando recon_error > threshold

### 9.3 Features utilizadas

- Escalares: mont_mi_z ou mont_mi_wz, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m.
- Embeddings: destino e area_depto (dimensao EMBEDDING_DIM, com OOV/AUTO).
- Regua (ruler.json): usada no autoencoder para normalizar dias_ultimo e log1p_var_median_3m (mont_mi segue via mont_mi_z/mont_mi_wz do painel).
- Escopo atual: por ora, a normalizacao via regua esta habilitada apenas no autoencoder.

## 10. Logging e drift

- execution log em 13 etapas (inclui treino por epoca e SHAP).
- drift log com threshold_degree, score_rows, anomaly_rows e percentis de degree.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_autoencoder.py | 10 | preparo de features, vocabulario, threshold, warm_start e erros de reconstrução |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).

