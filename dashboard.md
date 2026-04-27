# Argos: Saída de Recursos — Plano de Refatoração do Dashboard

> **Workflow para Identificação de Situações Atípicas**
> Documento de planejamento gerado em 2026-04-24 via 60 perguntas de levantamento. Revisado em 2026-04-24 com anotações do analista.
> Este arquivo é a fonte de verdade para a implementação do novo dashboard de orquestração.

---

## 1. Visão Geral

### 1.1 Objetivo

O novo dashboard **Argos** substitui integralmente o dashboard2 analítico. Seu propósito é ser um **painel de controle e orquestração de pipeline**, permitindo que o analista configure, execute, monitore e interrompa cada etapa do workflow de identificação de situações atípicas em pagamentos — tudo a partir de uma única interface Streamlit. Devem haver três pipelines de trabalho: i) ETL e geração de features; ii) treinamento de modelos e iii) predict / pontuação de situações atípicas

O pipeline de ETL e geração de features deve ser focado em gerar uma base incremental de dados com features calculadas de maneira uniforme, permitindo a geracao de dados em painel temporal que serão utilizados tanto para treinamento, quanto para predict e monitoramento de drift.

O pipeline de treinamento deve ser baseado em configurações mais extensas de setup dos modelos, com a persistência de dicts, artefatos joblib, torch, npz etc que possam ser carregados sob demanda no pipeline de predict

O pipeline de predict monitora previamente o drift nas distribuições de cada feature utilizada, comparando o estado no periodo usado para treino e no periodo pretendido para predict e, caso nao seja detectado drift relevante, prossegue para o fit dos modelos com os artefatos já treinados e organiza o resultado final. Caso encontre drift relevante, pode encaminhar para retreino dos modelos.

(1) ETL -> Features -> Setup -> Treino de Embeddings -> Treino de Modelos -> Ajuste de Contamination -> Artefatos persistidos para uso futuro
(2) ETL (novos dados appended ao painel base) -> Features -> Monitoramento de Drift (Embeddings e Features) -> Decisão: Retreinar ou Não (Retreinar retornar para (1), Não segue para (3))
(3) Predict -> Probability + Outcomer Reader -> Explicabilidade com IA -> Outputs de anomalia gerados

### 1.2 Decisões estruturais

| Decisão | Escolha |
| --- | --- |
| Tecnologia | Streamlit |
| Relação com dashboard2 | Substitui completamente |
| Localização do código | ``src/dashboard/`` (sem numeração) |
| Título exibido | **Argos: Saída de Recursos — Workflow para Identificação de Situações Atípicas** |
| Paleta de cores | Branco, azul e verde |
| Tema base | Padrão Streamlit (sem ``.streamlit/config.toml`` extra) |
| Executar pipeline completo | Não — apenas etapas individuais |
| Perfis de configuração | Não — apenas uma configuração ativa |
| Validação de parâmetros | Não — responsabilidade do analista |

---

## 2. Estrutura de Navegação

### 2.1 Painel de status (topo, fixo)

Faixa horizontal acima das abas, sempre visível, com **5 badges** — um por etapa. Cada badge exibe:

- Nome da etapa
- Ícone de estado: ⬜ Não executado | 🔄 Em execução | ✅ Concluído | ❌ Erro
- Timestamp da última execução bem-sucedida

O estado é lido do ``pipeline_log.jsonl`` + arquivo JSON de estado gerenciado pelo dashboard (``log/dashboard_state.json``).

> **Itens em aberto (ver Seção 18):** adequação do esquema de ``pipeline_log.jsonl`` para distinguir etapas de treino vs. predict; suporte de CLI dos modelos a modo ``--train`` vs. ``--predict``.

### 2.2 Abas (5 tabs)

| # | Nome da Aba | Escopo |
| --- | --- | --- |
| 1 | **Setup** | Configuração de parâmetros e proxy |
| 2 | **ETL** | Extração SAP, bases auxiliares e features |
| 3 | **Treinamento** | Pipeline completo de treinamento dos modelos |
| 4 | **Drift** | Monitoramento de distribuição entre treino e fit |
| 5 | **Pontuação** | Predict, scoring final e reconstrução do banco analítico |

> **Item em aberto (ver Seção 18):** avaliar se a estrutura de abas deve ser estática (5 fixas) ou dinâmica por intenção de uso (Pipeline 1 — Treino completo / Pipeline 2 — Atualização incremental / Pipeline 3 — Predict). Esta decisão afeta toda a arquitetura de navegação.

### 2.3 Sidebar

Sem conteúdo funcional na sidebar. Proxy configurável via modal acessível de qualquer aba (botão fixo na sidebar com link para modal).

---

## 3. Aba 1 — Setup

### 3.1 Seção: Períodos

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
| --- | --- | --- |
| Início do treinamento | Date picker | ``START_TRAIN`` |
| Fim do treinamento | Date picker | ``END_TRAIN`` |
| Início do período de score | Date picker | ``START_FIT`` |
| Fim do período de score | Date picker | ``END_FIT`` |

### 3.2 Seção: Parâmetros SAP

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
| --- | --- | --- |
| Variante SAP | Text input | ``VARIANTE`` |

### 3.3 Seção: Parâmetros do Modelo

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
| --- | --- | --- |
| Min. modelos para análise IA | Number input (int) | ``MIN_MODELS_FOR_ANALYZE_IA`` |
| Dimensão dos embeddings | Number input (int) | ``EMBEDDING_DIM`` |
| Taxa de confirmados (C_REAL) | Number input (float, 0–1) | ``C_REAL`` |

### 3.4 Seção: Taxas de Contaminação por Modelo

Tabela de number inputs (float, 0–0.5), uma linha por modelo:

| Modelo | Parâmetro |
| --- | --- |
| Isolation Forest | ``ISOFOR_CONTAMINATION`` |
| EIF | ``EIF_CONTAMINATION`` |
| KNN | ``KNN_CONTAMINATION`` |
| FastABOD | ``FABOD_CONTAMINATION`` |
| MCD | ``MCD_CONTAMINATION`` |
| GMM | ``GMM_CONTAMINATION`` |
| LOF | ``LOF_CONTAMINATION`` |
| ECOD | ``ECOD_CONTAMINATION`` |
| HBOS | ``HBOS_CONTAMINATION`` |
| COPOD | ``COPOD_CONTAMINATION`` |
| Benford Regression | ``BENFORDREGRESSION_CONTAMINATION`` |
| KDE Adaptive | ``KDEADAPTIVE_CONTAMINATION`` |

> Autoencoder, TCN Autoencoder, Benford e IQR não possuem contamination configurável.

### 3.5 Seção: Preview de config.py

Painel ``st.code()`` somente leitura com o conteúdo atual do arquivo ``src/config.py``. Atualizado após cada salvamento.

### 3.6 Salvar configuração

Botão **Salvar configuração**:

1. Gera backup em ``audit/config.py.bak_YYYYMMDD_HHMMSS`` (mesmo padrão atual).
2. Reescreve os valores alterados em ``src/config.py`` preservando a estrutura do arquivo (regex por parâmetro).
3. Exibe ``st.success`` com o caminho do backup gerado.

### 3.7 Modal de Proxy

Acessível via botão "⚙ Proxy" na sidebar.

- **User ID**: text input
- **Senha**: ``st.text_input(type="password")`` — nunca armazenada em disco
- **Botão Aplicar**: chama ``proxy.main()`` com as credenciais via argumento no mesmo processo
- Proxy não é persistido; deve ser reconfigurado a cada sessão Streamlit

> Credenciais Bedrock/AWS: lidas de ``aws.key`` sem expor no dashboard. Sem campos editáveis para região ou model ID.

---

## 4. Aba 2 — ETL

### 4.1 Pipeline ETL

Quatro scripts executados sequencialmente via ``subprocess.Popen``, na ordem:

```text
1. ingestion.py       → extração SAP GUI → input/sap_fbl1n_*.parquet
2. base_users.py      → base de usuários → input/processed/base_users.parquet
3. base_bp.py         → parceiros de negócio → input/processed/base_bp.parquet
4. features.py        → engenharia de features → input/processed/painel_*.parquet
```

**Execução individual obrigatória:** cada etapa é disparada por seu próprio botão. Não há automação sequencial no MVP — o analista progride passo a passo. A possibilidade de encadeamento automático será avaliada após o primeiro ciclo de uso.

### 4.2 Controles

- **Verificação de SAP GUI**: antes de executar ``ingestion.py``, tenta ``win32com.client.GetObject("SAPGUI")``. Se falhar, exibe ``st.warning`` com instrução para abrir o SAP.
- **Botão por script**: cada script tem seu próprio botão de execução individual (execução preferencial).
- **Botão "Executar ETL completo"**: encadeia os quatro scripts sequencialmente (ação secundária; habilitada apenas quando todos os pré-requisitos estiverem satisfeitos).
- **Botão Cancelar**: interrompe o subprocess via ``process.terminate()``.

### 4.3 Pré-requisitos para habilitar ETL

| Script | Pré-requisito verificado |
| --- | --- |
| ``ingestion.py`` | SAP GUI disponível |
| ``base_users.py`` | Nenhum (independente) |
| ``base_bp.py`` | Nenhum (independente) |
| ``features.py`` | ``input/sap_fbl1n_{START_TRAIN}_{END_FIT}.parquet`` existe |

### 4.4 Validação pós-ETL

Após cada script, card com:

- Arquivo gerado e tamanho em KB/MB
- Contagem de registros (linhas do parquet via ``pyarrow.parquet.read_metadata``)
- Intervalo de datas do campo ``data_lancto`` (quando aplicável)

**Estatísticas adicionais obrigatórias após ETL:**

- Volume por mês/ano no intervalo do arquivo gerado versus média histórica dos meses/anos anteriores presentes na base (comparativo automático).
- Contagem de campos nulos/vazios por coluna (absolutas e percentuais).

---

## 5. Aba 3 — Treinamento

### 5.1 Pipeline TRAIN (treinamento completo)

```text
[OPCIONAL] train_embedding_ik.py  → treina Isolation Kernel embeddings
[OPCIONAL] analyze_embedding.py   → analisa qualidade dos embeddings
[OPCIONAL] set_embedding.py       → fixa dimensão ótima dos embeddings

1. [modelos em paralelo — 1ª rodada]  → treina os 14 modelos base com painel de treino
2. analyze_contamination.py           → analisa taxas de contaminação ótimas
3. set_contamination.py               → atualiza taxas em config.py
4. [modelos em paralelo — 2ª rodada]  → retreina os 12 modelos com contamination com novas taxas

[SEPARADO] Autoencoder    → treinado individualmente via botão dedicado
[SEPARADO] TCN Autoencoder → treinado individualmente via botão dedicado
```

> **Etapas de embedding são opcionais.** Alterar frequentemente os embeddings implica perda de comparabilidade das distâncias entre registros e centroides ao longo do tempo. A dimensão de embedding deve permanecer fixa enquanto possível. As etapas de treino de IK ficam disponíveis em expander **"Embeddings (avançado)"** com aviso de impacto antes de executar.

### 5.2 Execução dos modelos

- **Botão "Treinar todos (1ª rodada)"**: executa os 14 modelos base (exceto Autoencoder e TCN Autoencoder) em paralelo via ``subprocess.Popen``.
- **Botão "Treinar todos (2ª rodada)"**: disponibilizado após execução de ``set_contamination.py``; retreina apenas os 12 modelos com ``contamination`` configurável.
- **Opção avançada**: expander com checkbox por modelo para seleção individual.
- **Botão "Treinar Autoencoder"** e **"Treinar TCN Autoencoder"**: botões individuais independentes do ciclo de contamination.

> **Ciclo de contamination:** 1ª rodada → ``analyze_contamination.py`` → ``set_contamination.py`` → 2ª rodada. Cada passo tem botão próprio. A 2ª rodada só é habilitada após a atualização de ``config.py`` pelo ``set_contamination``.

Modelos:

| Modelo | Script |
| --- | --- |
| Isolation Forest | ``models/_isoforest.py`` |
| LOF | ``models/_lof.py`` |
| HBOS | ``models/_hbos.py`` |
| COPOD | ``models/_copod.py`` |
| ECOD | ``models/_ecod.py`` |
| EIF | ``models/_eif.py`` |
| FastABOD | ``models/_fastabod.py`` |
| GMM | ``models/_gmm.py`` |
| KNN | ``models/_knn.py`` |
| KDE Adaptive | ``models/_kdeadaptive.py`` |
| MCD | ``models/_mcd.py`` |
| IQR | ``models/_iqr.py`` |
| Autoencoder | ``models/_autoencoder.py`` |
| TCN Autoencoder | ``models/_tcnautoencoder.py`` |
| Benford | ``models/_benford.py`` |
| Benford Regression | ``models/_benfordregression.py`` |

### 5.3 Pré-requisitos

| Etapa | Artefato verificado |
| --- | --- |
| train_embedding_ik | ``input/processed/painel_train.parquet`` |
| set_embedding | Saída do analyze_embedding em ``model_artifacts/`` |
| Treino dos modelos | ``model_artifacts/dict_destino_ik.json``, ``dict_area_depto_ik.json`` |
| set_contamination | Resultados de analyze_contamination em ``output/analyze/`` |

### 5.4 Métricas exibidas após treinamento

Cards ao final de cada etapa: tempo de execução, resultado do log, ``contamination`` utilizada, número de outliers detectados.

---

## 6. Aba 4 — Drift

> Seção atualizada com base em ``src/docs/doc_drift_monitor.md`` (2026-04-24), que se sobrepõe ao rascunho anterior.

Script: ``src/dashboard/drift_monitor.py`` (a implementar). Especificação técnica completa em ``doc_drift_monitor.md``.

### 6.1 Posição no workflow

```text
Aba 2 ETL (features.py)
    ↓
Aba 4 Drift (drift_monitor.py)  ← este módulo
    ↓
Aba 5 Pontuação (predict + probability + outcome_reader)
```

### 6.2 Features monitoradas

Derivadas de ``FIT_COLS`` em ``features.py``, excluídas colunas de identificação (``id``, ``no_doc``, ``data_lancto``, ``emp``):

| Feature | Tipo | Observações |
| --- | --- | --- |
| ``mont_mi_z`` | float64 contínua | Comparar com ``mont_mi_wz`` do train (mesma régua ``ruler.json``) |
| ``log1p_var_median_3m`` | float64 contínua | Sensível a mudanças de padrão temporal |
| ``tipo_doc_hot`` | float32 binária | Proporção de tipos automáticos |
| ``sin_data`` / ``cos_data`` | float32 [-1,1] | Drift indica calendário diferente |
| ``dias_ultimo`` | float32 contínua | Dias desde o último lançamento no grupo |
| ``e_primeiro`` | float32 binária | Indicador de primeiro lançamento |
| ``tipo_doc`` | categórica | PSI categórico + JSD secundário |
| ``area_depto`` | categórica | Novas categorias são OOV |
| ``destino`` | categórica | Novas categorias são OOV |

### 6.3 Métricas

#### PSI — Population Stability Index

$$\text{PSI}(P \| Q) = \sum_{i=1}^{B} \left( q_i - p_i \right) \cdot \ln\!\left( \frac{q_i}{p_i} \right)$$

Bins definidos por **decis do train** (10 bins equiprováveis). Suavização de Laplace com $\varepsilon = 1/(2N)$. Para categóricas: PSI por proporção de categoria; JSD como métrica secundária quando há categorias OOV.

Thresholds com distinção entre nível global e nível de célula:

| PSI | Nível global | Nível célula |
| --- | --- | --- |
| $< 0{,}05$ | Estável ✅ | Estável ✅ |
| $[0{,}05;\, 0{,}10)$ | Atenção ⚠️ | Estável ✅ |
| $[0{,}10;\, 0{,}25)$ | Investigar 🔶 | Atenção ⚠️ |
| $\geq 0{,}25$ | Alarme 🔴 | Investigar 🔶 |

#### KS — Estatística $D_{m,n}$

O **p-valor KS não é critério de decisão** com $n > 10^5$ (converge a 0 para qualquer alternativa). A decisão é baseada na **estatística D**:

| $D_{m,n}$ | Interpretação |
| --- | --- |
| $< 0{,}05$ | Estável ✅ |
| $[0{,}05;\, 0{,}10)$ | Atenção ⚠️ |
| $[0{,}10;\, 0{,}20)$ | Investigar 🔶 |
| $\geq 0{,}20$ | Alarme 🔴 |

KS aplicado apenas a features numéricas. Calculado via ``scipy.stats.ks_2samp``.

### 6.4 Escopos de análise

| Nível | Descrição |
| --- | --- |
| **Global** | Toda a base train vs. toda a base fit — detecta mudanças estruturais amplas |
| **Por célula** ``area_depto × destino`` | Comparação por par de célula — detecta mudanças localizadas que se cancelam no global |

Células com menos de 30 registros em qualquer dos conjuntos são descartadas e marcadas como ``insuficiente``. O nível de célula é o mais relevante operacionalmente.

### 6.5 Execução e alertas

- Executado **sob demanda**: botão **"Executar monitoramento de drift"**.
- Alerta vermelho (``st.error``) quando: PSI global $\geq 0{,}25$ **ou** KS stat $\geq 0{,}20$ em qualquer feature.
- Alerta laranja (``st.warning``) para nível "Investigar" em qualquer feature.
- Resultado persistido em ``log/drift_monitor.jsonl``.

### 6.6 Visualizações

1. **Gráfico de tendência**: PSI médio por execução ao longo do tempo (histórico do ``drift_monitor.jsonl``).
2. **Tabela comparativa**: feature | KS stat D | PSI | classificação (global).
3. **Heatmap de células**: ``area_depto`` × ``destino`` colorido por PSI_max da feature com maior drift na célula.

### 6.7 Formato de saída em ``drift_monitor.jsonl``

```json
{
  "user": "LEOBR",
  "timestamp": "YYYY-MM-DDTHH:MM:SS",
  "arquivo": "drift_monitor.py",
  "etapa": "2/3 - drift global por feature",
  "inicio": "YYYY-MM-DDTHH:MM:SS",
  "fim": "YYYY-MM-DDTHH:MM:SS",
  "resultado": "features_analisadas=10, features_em_alarme=1 (mont_mi_z PSI=0.31), features_em_investigacao=2",
  "detalhe": [
    {
      "feature": "mont_mi_z", "escopo": "global",
      "ks_stat": 0.21, "psi": 0.31,
      "classificacao": "alarme", "oov_categorias": null
    },
    {
      "feature": "area_depto", "escopo": "global",
      "ks_stat": null, "psi": 0.04, "jsd": 0.02,
      "classificacao": "estavel", "oov_categorias": ["NOVO_DEPTO_X"]
    }
  ]
}
```

Registro de nível de célula:

```json
{
  "etapa": "3/3 - drift por celula area_depto x destino",
  "resultado": "celulas_analisadas=47, celulas_insuficientes=12, celulas_em_alarme=3",
  "top_drift_celulas": [
    {"area_depto": "AREA_X", "destino": "DEST_Y", "psi_max_feature": "mont_mi_z", "psi_max": 0.42}
  ]
}
```

### 6.8 Pré-requisitos

- ``input/processed/painel_train.parquet``
- ``input/processed/painel_fit.parquet``

---

## 7. Aba 5 — Pontuação

### 7.1 Pipeline PREDICT

```text
1. features.py           → gera painel_fit.parquet (se não existir ou se forçado)
2. [modelos — predict]   → lêem painel_fit e geram scores
3. probability.py        → combina scores em probabilidade final
4. outcome_reader.py     → calcula ScoreR e gera output final
5. analyze_ia.py         → análise generativa via Bedrock (opcional)
```

### 7.2 Controles

- **Checkbox "Incluir análise de IA (analyze_ia)"**: controlado pelo analista.
- **Botão "Executar Pontuação"**: executa o pipeline com as opções selecionadas.
- **Botão Cancelar**: interrompe via ``process.terminate()``.
- **Botão "Reconstruir banco analítico"**: executa ``build_db.py`` separadamente.
- **Botão "Abrir Dashboard Analítico"**: dispara ``streamlit run src/dashboard/main.py --server.port 8502`` em novo subprocess.

### 7.3 KPIs de resultado

- Total de lançamentos analisados
- Total de ``no_doc`` atípicos (score > 0)
- Score médio dos casos atípicos
- Valor total em risco (R$ mi)

### 7.4 Pré-requisitos

| Etapa | Artefato verificado |
| --- | --- |
| Predict modelos | ``input/processed/painel_fit.parquet`` + artefatos em ``model_artifacts/`` |
| probability.py | Outputs CSV/parquet dos modelos em ``output/`` |
| outcome_reader.py | Output de probability em ``output/`` |
| analyze_ia.py | ``aws.key`` presente + proxy configurado |
| build_db.py | Outputs finais em ``output/`` |

---

## 8. Streaming de Logs e Estado de Execução

### 8.1 Mecanismo de streaming

``subprocess.Popen`` com ``stdout=PIPE, stderr=STDOUT, text=True, bufsize=1``. Thread dedicada lê linha a linha via ``queue.Queue``. Componente ``st.empty()`` consome a fila e atualiza o texto em tempo real.

### 8.2 Cancelamento

Botão ``st.button("Cancelar")`` chama ``process.terminate()``, aguarda ``process.wait(timeout=10)``. Se não terminar, chama ``process.kill()``.

### 8.3 Estado persistido em ``log/dashboard_state.json``

```json
{
  "setup":       {"status": "concluído", "ultimo_run": "2026-04-24T10:00:00"},
  "etl":         {"status": "concluído", "ultimo_run": "2026-04-24T10:15:00"},
  "treinamento": {"status": "não executado", "ultimo_run": null},
  "drift":       {"status": "não executado", "ultimo_run": null},
  "pontuacao":   {"status": "não executado", "ultimo_run": null}
}
```

---

## 9. Histórico de Execuções

Exibido em cada aba (expander "Histórico de execuções").

- Fonte: ``pipeline_log.jsonl`` (auditoria) + ``dashboard_state.json`` (estado rápido).
- Exibição: tabela com as **10 execuções mais recentes** para o script/etapa da aba atual.
- Colunas: ``timestamp`` | ``arquivo`` | ``etapa`` | ``início`` | ``fim`` | ``resultado`` (truncado a 120 chars).

---

## 10. Bloqueio de Etapas por Pré-requisitos

Botões desabilitados (``disabled=True``) quando artefatos esperados não existem. Mensagem ``st.info`` lista os arquivos faltantes.

Função central: ``check_prerequisites(stage: str) -> tuple[bool, list[str]]``.

---

## 11. Arquitetura de Código — ``src/dashboard/``

### 11.1 Estrutura de arquivos

```text
src/dashboard/
├── __init__.py
├── main.py                   # entrypoint Streamlit
├── state.py                  # leitura/escrita de dashboard_state.json
├── orchestrator.py           # subprocess.Popen, streaming, cancelamento
├── prerequisites.py          # check_prerequisites() por etapa
├── config_editor.py          # leitura/escrita de config.py por regex
├── drift_monitor.py          # monitoramento de drift (KS + PSI)
├── pages/
│   ├── __init__.py
│   ├── 01_setup.py
│   ├── 02_etl.py
│   ├── 03_treinamento.py
│   ├── 04_drift.py
│   └── 05_pontuacao.py
└── components/
    ├── __init__.py
    ├── status_bar.py         # painel de status horizontal no topo
    ├── log_viewer.py         # streaming e exibição de logs
    ├── history_table.py      # tabela de histórico do pipeline_log.jsonl
    └── proxy_modal.py        # modal de configuração de proxy
```

### 11.2 Executar

```bash
streamlit run src/dashboard/main.py
```

---

## 12. Edição de ``config.py`` — Mecanismo

Função ``update_config_param(param: str, value: Any, config_path: Path)`` em ``config_editor.py``:

1. Lê o arquivo como texto.
2. Aplica regex ``^{param}\s*=\s*.+$`` (multiline) para localizar e substituir o valor.
3. Copia o arquivo para ``audit/config.py.bak_YYYYMMDD_HHMMSS`` antes de escrever.
4. Escreve o arquivo atualizado.
5. Retorna o caminho do backup.

---

## 13. ``drift_monitor.py`` — Especificação

Script novo seguindo o padrão do projeto (``def main()``, ``log_execution_event``, ``pipeline_log.jsonl``). Especificação técnica completa em ``src/docs/doc_drift_monitor.md``.

Responsabilidades:

- Carregar ``painel_train.parquet`` e ``painel_fit.parquet``
- Calcular PSI (10 bins por decis do train) e KS stat $D$ por feature numérica — escopo global
- Calcular PSI categórico + JSD para features categóricas; detectar categorias OOV
- Calcular drift por célula ``area_depto × destino`` (mín. 30 registros por conjunto; bins globais reutilizados)
- Persistir em ``drift_monitor.jsonl`` (formatos das Seções 6.7)
- Retornar flag ``has_drift: bool``

Critérios de alarme: PSI global $\geq 0{,}25$ **ou** KS stat $\geq 0{,}20$ em qualquer feature.

---

## 14. Testes — ``tests/test_dashboard.py``

| Módulo | O que cobrir |
| --- | --- |
| ``prerequisites.py`` | Artefatos presentes e ausentes por etapa |
| ``config_editor.py`` | Leitura, escrita com backup, regex não encontrada |
| ``state.py`` | Leitura válida; ausente (defaults); escrita; transições |
| ``orchestrator.py`` | Mock subprocess: início, streaming, cancelamento, sucesso e erro |
| ``drift_monitor.py`` | PSI/KS com distribuições idênticas e divergentes; escopo célula; OOV; insuficiente |
| ``history_table.py`` | Parsing do ``pipeline_log.jsonl``; filtragem; top-N |

---

## 15. Documentação — ``src/docs/doc_dashboard.md``

A ser criado após revisão deste plano, seguindo o padrão dos demais ``doc_*.md``.

---

## 16. Dependências Python

Verificar em ``requirements.txt``:

| Biblioteca | Uso |
| --- | --- |
| ``streamlit`` | Dashboard |
| ``scipy`` | KS test no drift_monitor |
| ``pandas``, ``pyarrow`` | Leitura de parquets |

---

## 17. Sequência de Implementação

1. Criar ``src/dashboard/`` (estrutura de pastas e ``__init__.py``)
2. Implementar ``state.py`` e ``config_editor.py``
3. Implementar ``orchestrator.py``
4. Implementar ``prerequisites.py``
5. Implementar ``drift_monitor.py``
6. Implementar ``components/``
7. Implementar ``pages/``
8. Implementar ``main.py``
9. Criar ``tests/test_dashboard.py``
10. Criar ``src/docs/doc_dashboard.md``
11. Remover ``src/dashboard2/`` após validação

---

## 18. Itens em Aberto

| Item | Observação |
| --- | --- |
| **Navegação dinâmica vs. estática** | Avaliar se as 5 abas são fixas ou reorganizadas por pipeline (1-Treino / 2-Atualização / 3-Predict). Impacto em toda a arquitetura de navegação. |
| **Esquema de ``pipeline_log.jsonl``** | Inserir campos ``pipeline`` (1/2/3) e ``modo`` (treino/predict) para distinguir linhas de log por contexto de execução. |
| **CLI dos modelos (train vs. predict)** | Verificar se os ``_*.py`` de modelos suportam argumento ``--modo`` (treino/predict). Ajustar CLIs onde necessário. |
| **Paralelismo de modelos** | Definir número máximo de processos simultâneos (sugestão: ``min(8, cpu_count())``) |
| **Encadeamento automático ETL** | Avaliar após o primeiro ciclo de uso se os passos ETL podem ser encadeados automaticamente. |
| **painel incremental (Pipeline 2)** | Definir se ``painel_fit.parquet`` é sobrescrito ou gerado com sufixo de data; e se o train é recarregado ou reutilizado. |
| **Roteamento pós-drift** | Definir comportamento quando drift é detectado: aviso simples, bloqueio da aba Pontuação, ou botão direto para aba Treinamento. |
| **Badges de status por pipeline** | Com 3 pipelines distintos, definir quantos badges o status bar exibe e o que cada um representa. |
| **Porta do dashboard analítico** | Definir porta padrão (sugestão: 8502) |
| **``if __name__ == "__main__"`` nos modelos** | Verificar se os ``_*.py`` dos modelos suportam invocação direta |
| **Timeout de cancelamento** | Sugestão: 10 segundos antes de ``process.kill()`` |
