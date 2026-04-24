# Argos: Saída de Recursos — Plano de Refatoração do Dashboard

> **Workflow para Identificação de Situações Atípicas**
> Documento de planejamento gerado em 2026-04-24 via 60 perguntas de levantamento.
> Este arquivo é a fonte de verdade para a implementação do novo dashboard de orquestração.

---

## 1. Visão Geral

### 1.1 Objetivo

O novo dashboard **Argos** substitui integralmente o dashboard2 analítico. Seu propósito é ser um **painel de controle e orquestração de pipeline**, permitindo que o analista configure, execute, monitore e interrompa cada etapa do workflow de identificação de situações atípicas em pagamentos — tudo a partir de uma única interface Streamlit.

### 1.2 Decisões estruturais

| Decisão | Escolha |
|---|---|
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

### 2.2 Abas (5 tabs)

| # | Nome da Aba | Escopo |
|---|---|---|
| 1 | **Setup** | Configuração de parâmetros e proxy |
| 2 | **ETL** | Extração SAP, bases auxiliares e features |
| 3 | **Treinamento** | Pipeline completo de treinamento dos modelos |
| 4 | **Drift** | Monitoramento de distribuição entre treino e fit |
| 5 | **Pontuação** | Predict, scoring final e reconstrução do banco analítico |

### 2.3 Sidebar

Sem conteúdo funcional na sidebar. Proxy configurável via modal acessível de qualquer aba (botão fixo na sidebar com link para modal).

---

## 3. Aba 1 — Setup

### 3.1 Seção: Períodos

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
|---|---|---|
| Início do treinamento | Date picker | ``START_TRAIN`` |
| Fim do treinamento | Date picker | ``END_TRAIN`` |
| Início do período de score | Date picker | ``START_FIT`` |
| Fim do período de score | Date picker | ``END_FIT`` |

### 3.2 Seção: Parâmetros SAP

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
|---|---|---|
| Variante SAP | Text input | ``VARIANTE`` |

### 3.3 Seção: Parâmetros do Modelo

| Campo | Tipo de controle | Parâmetro em ``config.py`` |
|---|---|---|
| Min. modelos para análise IA | Number input (int) | ``MIN_MODELS_FOR_ANALYZE_IA`` |
| Dimensão dos embeddings | Number input (int) | ``EMBEDDING_DIM`` |
| Taxa de confirmados (C_REAL) | Number input (float, 0–1) | ``C_REAL`` |

### 3.4 Seção: Taxas de Contaminação por Modelo

Tabela de number inputs (float, 0–0.5), uma linha por modelo:

| Modelo | Parâmetro |
|---|---|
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

```
1. ingestion.py       → extração SAP GUI → input/sap_fbl1n_*.parquet
2. base_users.py      → base de usuários → input/processed/base_users.parquet
3. base_bp.py         → parceiros de negócio → input/processed/base_bp.parquet
4. features.py        → engenharia de features → input/processed/painel_*.parquet
```

### 4.2 Controles

- **Verificação de SAP GUI**: antes de executar ``ingestion.py``, tenta ``win32com.client.GetObject("SAPGUI")``. Se falhar, exibe ``st.warning`` com instrução para abrir o SAP.
- **Botão por script**: cada script tem seu próprio botão de execução individual.
- **Botão "Executar ETL completo"**: executa os quatro scripts sequencialmente.
- **Botão Cancelar**: interrompe o subprocess via ``process.terminate()``.

### 4.3 Pré-requisitos para habilitar ETL

| Script | Pré-requisito verificado |
|---|---|
| ``ingestion.py`` | SAP GUI disponível |
| ``base_users.py`` | Nenhum (independente) |
| ``base_bp.py`` | Nenhum (independente) |
| ``features.py`` | ``input/sap_fbl1n_{START_TRAIN}_{END_FIT}.parquet`` existe |

### 4.4 Validação pós-ETL

Após cada script, card com:

- Arquivo gerado e tamanho em KB/MB
- Contagem de registros (linhas do parquet via ``pyarrow.parquet.read_metadata``)
- Intervalo de datas do campo ``data_lancto`` (quando aplicável)

---

## 5. Aba 3 — Treinamento

### 5.1 Pipeline TRAIN (treinamento completo)

```
1. train_embedding_ik.py     → treina Isolation Kernel embeddings
2. analyze_embedding.py      → analisa qualidade dos embeddings
3. set_embedding.py          → fixa dimensão ótima dos embeddings
4. [modelos em paralelo]     → treina os 16 modelos com painel de treino
5. analyze_contamination.py  → analisa taxas de contaminação ótimas
6. set_contamination.py      → atualiza taxas em config.py
7. [modelos em paralelo]     → retreina todos com novas taxas de contaminação
```

### 5.2 Execução dos modelos

- **Botão "Treinar todos"**: executa os 16 modelos em paralelo via ``subprocess.Popen``.
- **Opção avançada**: expander com checkbox por modelo para seleção individual.

Modelos:

| Modelo | Script |
|---|---|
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
|---|---|
| train_embedding_ik | ``input/processed/painel_train.parquet`` |
| set_embedding | Saída do analyze_embedding em ``model_artifacts/`` |
| Treino dos modelos | ``model_artifacts/dict_account_ik.json``, ``dict_unit_ik.json`` |
| set_contamination | Resultados de analyze_contamination em ``output/analyze/`` |

### 5.4 Métricas exibidas após treinamento

Cards ao final de cada etapa: tempo de execução, resultado do log, ``contamination`` utilizada, número de outliers detectados.

---

## 6. Aba 4 — Drift

### 6.1 Descrição

Script novo: ``src/dashboard/drift_monitor.py``.

Compara distribuições feature por feature entre ``painel_train.parquet`` e ``painel_fit.parquet`` usando:

- **KS Test**: p-valor e estatística D
- **PSI**: 0–0.1 estável | 0.1–0.2 atenção | >0.2 drift

### 6.2 Escopos de análise

O analista seleciona:

| Nível | Descrição |
|---|---|
| **Global** | Comparação sobre toda a base |
| **Por ``area_depto``** | Multiselect de departamentos disponíveis |
| **Por ``destino``** | Multiselect de destinatários disponíveis |

Features monitoradas: colunas numéricas de ``FIT_COLS`` em ``features.py`` (exceto ``id``, ``no_doc``).

### 6.3 Execução e alertas

- Executado **sob demanda**: botão **"Executar monitoramento de drift"**.
- Se PSI > 0.2 ou KS p-valor < 0.05: ``st.error`` com banner vermelho e lista de features com drift.
- Resultado persistido em ``log/drift_monitor.jsonl``.

### 6.4 Visualizações

1. **Gráfico de tendência**: PSI médio por execução ao longo do tempo (histórico do ``drift_monitor.jsonl``).
2. **Tabela comparativa**: feature | KS stat | KS p-valor | PSI | classificação.

### 6.5 Formato de saída em ``drift_monitor.jsonl``

```json
{
  "user": "USER",
  "timestamp": "YYYY-MM-DDTHH:MM:SS",
  "arquivo": "drift_monitor.py",
  "etapa": "1/1 - monitoramento de drift",
  "inicio": "YYYY-MM-DDTHH:MM:SS",
  "fim": "YYYY-MM-DDTHH:MM:SS",
  "resultado": "N features analisadas, M com drift (PSI>0.2), K com alerta",
  "detalhe": [
    {
      "feature": "mont_mi_z", "escopo": "global",
      "ks_stat": 0.045, "ks_pvalor": 0.12, "psi": 0.08, "classificacao": "estável"
    }
  ]
}
```

### 6.6 Pré-requisitos

- ``input/processed/painel_train.parquet``
- ``input/processed/painel_fit.parquet``

---

## 7. Aba 5 — Pontuação

### 7.1 Pipeline PREDICT

```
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
|---|---|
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

```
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

Script novo seguindo o padrão do projeto (``def main()``, ``log_execution_event``, ``pipeline_log.jsonl``).

Responsabilidades:

- Carregar ``painel_train.parquet`` e ``painel_fit.parquet``
- Iterar sobre features numéricas de ``FIT_COLS`` (exceto IDs)
- Para cada feature e escopo (global, por ``area_depto``, por ``destino``):
  - ``scipy.stats.ks_2samp`` → KS stat + p-valor
  - PSI com 10 bins baseados em quantis do treino
- Salvar em ``drift_monitor.jsonl``
- Retornar flag ``has_drift: bool``

---

## 14. Testes — ``tests/test_dashboard.py``

| Módulo | O que cobrir |
|---|---|
| ``prerequisites.py`` | Artefatos presentes e ausentes por etapa |
| ``config_editor.py`` | Leitura, escrita com backup, regex não encontrada |
| ``state.py`` | Leitura válida; ausente (defaults); escrita; transições |
| ``orchestrator.py`` | Mock subprocess: início, streaming, cancelamento, sucesso e erro |
| ``drift_monitor.py`` | KS/PSI com distribuições idênticas e divergentes; escopo por grupo |
| ``history_table.py`` | Parsing do ``pipeline_log.jsonl``; filtragem; top-N |

---

## 15. Documentação — ``src/docs/doc_dashboard.md``

A ser criado após revisão deste plano, seguindo o padrão dos demais ``doc_*.md``.

---

## 16. Dependências Python

Verificar em ``requirements.txt``:

| Biblioteca | Uso |
|---|---|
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
|---|---|
| Paralelismo de modelos | Definir número máximo de processos simultâneos (sugestão: ``min(8, cpu_count())``) |
| Drift por destino | Pode gerar grande volume — considerar paginação ou top-N destinos |
| Porta do dashboard analítico | Definir porta padrão (sugestão: 8502) |
| ``if __name__ == "__main__"`` nos modelos | Verificar se os ``_*.py`` dos modelos suportam invocação direta |
| Timeout de cancelamento | Sugestão: 10 segundos antes de ``process.kill()`` |
