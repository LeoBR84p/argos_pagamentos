# doc_analyze_ia.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/analyze_ia.py
- **Tipo:** Análise assistida por LLM (AWS Bedrock) sobre documentos de pagamento sinalizados pelo ensemble
- **Execução típica:** sob demanda após o `analyze_ia_[periodo].csv` do outcome_reader.py; tempo não identificado no pipeline_log.jsonl atual [VERIFICAR COM AUTOR]

## 2. Objetivo

Enriquecer deterministicamente cada pagamento dos documentos selecionados pelo outcome_reader.py (sinais e graus dos modelos, régua IQR, cadastro de parceiros base_bp por destino e textos do pagamento da base consolidada) e usar a LLM apenas para inferir motivo e confiança por documento `(emp, no_doc, data_lancto)`. Não recalcula scores nem sinais dos modelos.

## 3. Posição no pipeline completo

```text
ingestion.py -> features.py -> _modelos.py -> outcome_reader.py -> analyze_ia.py -> export_xlsx.py
base_bp.py (cadastro por destino) ---------------------------------^
proxy.py (import: configure_proxy*) -------------------------------^
```

Dependências: `output/analyze_ia_[periodo].csv` (outcome_reader.py), `input/processed/painel_score.parquet` e `output/<modelo>.parquet` (quando não há `analise_[periodo].parquet`), `input/base_pagamentos_raw.parquet` e, opcionalmente, `input/processed/base_bp.parquet`.

## 4. Dados de entrada

| Fonte | Conteúdo |
| --- | --- |
| output/analyze_ia_[periodo].csv (`--csv`; padrão: o mais recente em output/, com seleção interativa quando permitido) | documentos alvo; chaves `emp`, `no_doc`, `data_lancto` e `score_r_pct` opcional |
| output/analise_[periodo].parquet (`--parquet`) | dataset de análise pronto; nenhum script de src/ o gera atualmente [VERIFICAR COM AUTOR] |
| input/processed/painel_score.parquet (fallback, sem o parquet acima) | colunas `id`, `emp`, `data_lancto`, `no_doc`, `destino`, `mont_mi`, `tipo_doc`, `tipo_doc_hot`, `area_depto`, `dias_ultimo`, `e_primeiro` |
| output/iqr.parquet e `output/<modelo>.parquet` (fallback) | `upper_bound`, `lower_bound`, `avg`, `median` do IQR; `atipico_<m>`, `atipico_degree_<m>`, `atipico_degree_<m>_pct` e SHAP (AE como `shap_X`, TCN como `shap_tcn_X`); modelo sem arquivo fica com sinal 0 |
| input/base_pagamentos_raw.parquet (RAW_PAYMENTS_PATH) | textos do pagamento por `id`: `txt_hist_completo`, `txt_hist_padrao`, `txt_referencia`, `txt_cabecalho` (leitura seletiva com filtro de ids; exibidos no relatório, não entram no prompt) |
| input/processed/base_bp.parquet (BASE_BP_PATH) | `nome`, `cpf_cnpj`, `termo` por `destino` (linha mais completa quando há duplicata); ausente -> relatório sem esses campos, com nota no log |
| .env.local na raiz | token `AWS_BEARER_TOKEN_BEDROC` (ou `AWS_BEARER_TOKEN_BEDROCK`) |
| Variáveis de ambiente | `AWS_BEDROCK_INFERENCE_PROFILE_ID`, `ANALYZE_IA_SKIP_PROXY_SETUP`, `PROXY_USER`/`PROXY_PASSWORD`, `HTTP(S)_PROXY` |

## 5. Saídas produzidas

Em `output/analyze/` (ANALYZE_DIR), prefixo `analyze_ia_report_[periodo]` ou `--output-stem`:

| Arquivo | Conteúdo |
| --- | --- |
| analyze_ia_report_[periodo].html | um card por documento (emp, no_doc, data_lancto) com os registros, motivo e confiança |
| analyze_ia_report_[periodo].parquet | colunas `csv_row`, `emp`, `no_doc`, `data_lancto`, `unidade` (= area_depto), `id`, `destino`, `cpf_cnpj`, `termo`, `nome`, `mont_mi`, `score_r_pct`, `n_modelos_sinalizado`, `media`, `mediana`, `lower_bound`, `upper_bound`, `modelos_detectaram`, `motivo_atipicidade`, `confianca_ia`, `llm_bruto`, `features_context_json` e os 4 textos do pagamento (snappy) |
| analyze_ia_report_[periodo].csv | mesmas colunas, separador `;`, números no padrão BR (confiança com 1 casa, demais com 2) |

O parquet é a entrada de `export_xlsx.py`.

## 6. Funcionamento

Sete etapas monitoradas com `tqdm` e registradas em `log/pipeline_log.jsonl`:

1. **resolver caminhos**: CSV de entrada, parquet de análise (`analise_[periodo].parquet` ou fallback para painel_score) e saídas.
2. **carregar csv e parquet**: chaves normalizadas (`emp_key`, `no_doc_key`, `data_lancto_key`); no fallback, o dataset é montado de painel_score + saídas dos modelos (`_load_analysis_from_score_panel`).
3. **filtrar registros alvo**: junção interna pelas três chaves; `--limit` corta as linhas.
4. **enriquecer com ids, pagamentos e base_bp**: vincula `id` (heurística de menor diferença de `mont_mi` quando há vários candidatos), lê os textos do pagamento por `id` e o cadastro base_bp por `destino`. `mont_mi` do painel já tem sinal por natureza (features.py).
5. **preparar acesso llm**: sem `--dry-run`, garante proxy não-loopback (`_ensure_proxy_configured_for_bedrock`: pula com `--skip-proxy-setup`/`ANALYZE_IA_SKIP_PROXY_SETUP`; usa proxy existente; senão `PROXY_USER`/`PROXY_PASSWORD` via `proxy.configure_proxy`; senão modo interativo; não interativo sem proxy -> `RuntimeError`), carrega o token e cria o cliente `bedrock-runtime`.
6. **gerar explicacoes llm**: uma chamada por documento `(emp, no_doc, data_lancto)`; falhas não-proxy viram `LLM_ERROR:` em `llm_bruto` (campos determinísticos mantidos) e são contadas; `ProxyConnectionError` -> `RuntimeError`.
7. **persistir saidas**: HTML, parquet e CSV. Sem registros casados, grava saídas vazias e encerra.

### 6.1 Payload enviado à LLM

Por documento: `emp`, `no_doc`, `data_lancto`, `n_registros_grupo`, `n_modelos_sinalizado`, `modelos_detectaram` e `registros_grupo`; cada registro traz `area_depto`, `id`, `destino`, `cpf_cnpj`, `termo`, `nome`, `mont_mi`, `n_modelos_sinalizado` e `features_context` (features do registro sem chaves, identificadores, cadastro, textos, sinais `atipico_*` e campos de saída; `e_primeiro` e `tipo_doc_hot` sempre presentes, demais omitidas quando nulas ou zero). Campos vazios são podados. `score_r_pct` e os textos do pagamento **não** são enviados.

### 6.2 Prompt

- Sistema: analista de anomalias em pagamentos com foco em explicabilidade; não recalcular sinais, não inventar dados, JSON estrito.
- Usuário: contexto do projeto; catálogo dos 15 modelos (`iqr`, `isoforest`/`eif`, `lof`/`knn`, `hbos`/`ecod`/`copod`/`kdeadaptive`, `gmm`, `autoencoder`/`tcnautoencoder`, `benfordregression`, `fastabod`, `mcd`); glossário dos campos, com semântica obrigatória (`area_depto=AUTO`: lançamentos automatizados; `tipo_doc_hot` 0 = manual, 1 = automático; `destino` = código do beneficiário, com nome/cpf_cnpj/termo do cadastro de parceiros); heurísticas que só valem com evidência (manual x automático, recência, valor fora da régua, novo padrão, análise no nível do documento); regras e formato `{"motivo_atipicidade": "...", "confianca_ia": 0}`.

### 6.3 Chamada e pós-processamento

- API `converse`, uma mensagem `role=user` com `prompt_system + "\n\n" + prompt_user`; `inferenceConfig = {temperature: 0.1, topP: 0.9, maxTokens: 500}`.
- Alvo: `--inference-profile-id` (ou `AWS_BEDROCK_INFERENCE_PROFILE_ID`) quando definido; senão `--model-id`.
- Resposta: extrai o primeiro bloco `{...}`; `confianca_ia` limitada a [0, 100] (não numérica -> nulo); JSON inválido -> texto bruto (até 2000 caracteres) como motivo, com log de nível erro.
- `score_r_pct` do CSV é lido em pontos percentuais com ponto decimal (vírgula aceita como BRL) e limitado a [0, 100].

## 7. Parâmetros relevantes

Não usa src/config.py. CLI: `--csv`, `--parquet`, `--output-stem`, `--model-id` (padrão `DEFAULT_MODEL_ID` = Mistral Large 3 no Bedrock), `--inference-profile-id`, `--region` (padrão `sa-east-1`), `--limit`, `--dry-run`, `--non-interactive`, `--skip-proxy-setup`.

```bash
python src/proxy.py --run "python src/analyze_ia.py"
python src/analyze_ia.py --csv output/analyze_ia_202605-202605.csv --dry-run --limit 20
```

## 8. Premissas e limitações

- A chave de documento é `(emp, no_doc)`, a mesma do outcome_reader; o agrupamento para a LLM inclui `data_lancto`.
- O enriquecimento por base_bp e pelos textos do pagamento é específico do domínio de pagamentos; o restante segue o projeto contábil de referência.
- Sem base_bp, o relatório é gerado sem nome/cpf_cnpj/termo (fallback registrado em log).

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_analyze_ia.py | 76 | resolução de caminhos, parsing BRL e `score_r_pct`, fallback painel_score + modelos, vínculo de ids, textos do pagamento, base_bp por destino, payload e prompts, parse da resposta, proxy e token, saídas HTML/CSV/parquet |
