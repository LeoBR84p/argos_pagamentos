# PLAN_DASHBOARD.MD

Versão: 2.0
Atualizado em: 01/04/2026

## 1. Objetivo do Novo Dashboard

Criar um dashboard de nova geração para supervisão integral do pipeline de detecção de atipicidades em pagamentos, com foco em:

- Monitoramento de saúde do projeto ponta a ponta.
- Priorização de investigação por risco e impacto financeiro, centrada em `score_r_pct`.
- Drill-down completo de no_doc analisados pela IA, incluindo contexto de embeddings e distância ao centroide.
- Navegação por grupos funcionais de modelos detectores (distribuição, distância, isolamento, reconstrução, faixa estatística).
- Consulta ad-hoc à IA com contexto visual estruturado por componente.
- Distribuição simples para outros usuários sem container.

## 2. Diretrizes de Produto e Design

- Interface orientada a decisão: cada visual deve responder uma pergunta analítica concreta.
- Layout temático por abas, com narrativa progressiva do macro para o micro.
- Design inovador: forte hierarquia visual, tipografia expressiva, painéis de contexto e trilhas de investigação.
- Transparência metodológica: sempre mostrar origem dos dados e regras de cálculo.
- Performance: pré-agregações e cache para abrir rápido mesmo com volume alto.
- Auditabilidade: filtros e exportações reproduzíveis por sessão.
- Contextualização IA: todo componente visual possui registro de contexto estruturado para envio à IA (ver Seção 11).

## 3. Arquitetura Alvo

### 3.1 Camadas

- Camada de ingestão analítica: consolida dados de input, output e model_artifacts.
- Camada de modelo de dados do dashboard: tabelas canônicas em DuckDB para consulta rápida.
- Camada de visualização: abas temáticas com componentes interativos, cada um com registro de contexto IA.
- Camada de empacotamento: geração de pacote zipável com índice HTML e assets.

### 3.2 Base de Consulta (gerada automaticamente na inicialização)

Na inicialização do dashboard, executar um job de preparação que:

- Lê parquets de `input/` e `input/processed/`.
- Lê parquets/csv de `output/` e `output/analyze/`.
- Lê metadados e artefatos de `model_artifacts/`.
- Lê logs de execução de `log/pipeline_log.jsonl` e `log/drift_log.jsonl`.
- Lê cobertura de testes de `tests/coverage_html/index.html`.
- Materializa base analítica local única em `data/dashboard.duckdb`.

Requisitos dessa geração automática:

- Idempotente: pode rodar várias vezes sem corromper estado. Usa hash SHA256 dos arquivos fonte como chave de versão no manifest; se o hash não mudou, não reprocessa.
- Incremental quando possível: para logs (pipeline_log.jsonl, drift_log.jsonl), mantém offset da última linha processada no manifest e lê apenas o delta.
- Com validação de esquema e relatório de qualidade de dados.
- Com trilha de execução em log próprio do dashboard.

### 3.3 Tabelas Canônicas

#### Tabelas de fato

| Tabela | Conteúdo | Fonte |
| --- | --- | --- |
| `fact_pagamentos` | Fatos por lançamento e documento (valor, datas, emp, unidade, destino, tipo_doc, area_depto, mont_mi, mont_mi_z) | painel_score.parquet |
| `fact_scores_modelos` | Flag binária (`atipico_{model}`), grau (`atipico_degree_{model}`) e peso Wi por modelo para cada registro | output/*.parquet + outcome_reader |
| `fact_ensemble` | Decisão final por no_doc: `n_modelos_sinalizado`, `n_grupos_sinalizado`, `grupos_detectaram`, `modelos_detectaram`, `score_r_pct`, `totally_atypical` | outcome_reader consolidado |
| `fact_ia` | Resultados do analyze_ia: `motivo_atipicidade`, `confianca_ia`, `embedding_context` (6 dicionários), `features_context`, textos de pagamento (`txt_hist_completo`, `txt_hist_padrao`, `txt_referencia`, `txt_cabecalho`) | analyze_ia_report_*.parquet |
| `fact_pipeline_log` | Execuções do pipeline parseadas do JSONL: user, arquivo, etapa, inicio, fim, resultado, métricas extraídas | log/pipeline_log.jsonl |
| `fact_drift` | Métricas de drift por feature e por modelo, parseadas do log de drift | log/drift_log.jsonl |
| `fact_model_health` | Métricas e parâmetros ativos extraídos de model_artifacts (meta JSONs) | model_artifacts/*_meta.json |
| `fact_test_coverage` | Cobertura pytest por módulo: % linhas, % branches, tendência | tests/coverage_html/ |

#### Tabelas de dimensão e referência

| Tabela | Conteúdo | Fonte |
| --- | --- | --- |
| `dim_destino_bp` | Cadastro consolidado (`cpf_cnpj`, `termo`, `nome`) com indicadores de completude por campo. Nota: nem todo destino tem match cadastral — ausência é regra de negócio, não anomalia. | base_bp.parquet |
| `dim_grupo_modelo` | Taxonomia funcional dos 15 modelos em 5 grupos (ver Seção 3.4) | Estática / config |
| `ref_ruler_scaler` | Referências de padronização do treino: mean/std por feature (ruler.json, tcnautoencoder_scaler.json) | model_artifacts/ |
| `ref_component_context` | Registro de contexto IA de cada componente visual do dashboard (ver Seção 11) | Estática / config |

#### Tabela futura (não implementar antes de módulo SARIMA existir)

| Tabela | Conteúdo | Status |
| --- | --- | --- |
| `fact_forecast` | Séries e previsões temporais (SARIMA e métricas de erro) | Futuro — aguarda módulo de forecast no pipeline |

### 3.4 Taxonomia de Grupos Funcionais de Modelos

| grupo_id | grupo_nome | modelos | padrao_deteccao |
| --- | --- | --- | --- |
| 1 | Distribuição / Probabilidade | ecod, hbos, copod, kdeadaptive, gmm, benfordregression | Caudas pesadas, densidade baixa, dependência incomum, conformidade numérica (Benford) |
| 2 | Distância / Vizinhança | lof, knn, fastabod, mcd | Densidade local, geometria angular atípica, distância robusta de Mahalanobis |
| 3 | Isolamento | isoforest, eif | Particionamento aleatório — pontos isoláveis com poucas divisões |
| 4 | Reconstrução Neural | autoencoder, tcnautoencoder | Erro de reconstrução alto (padrão geral e temporal) |
| 5 | Faixa Estatística | iqr | Desvio além de Q1 − 3×IQR / Q3 + 3×IQR por grupo (area_depto, destino) |

Cada registro atípico recebe `n_grupos_sinalizado` (1–5) e `grupos_detectaram` (lista de grupo_id). Filtro primário de navegação: "registros sinalizados por >= N grupos distintos".

### 3.5 Métricas Derivadas Centrais

| Métrica | Fórmula | Origem |
| --- | --- | --- |
| `score_r_pct` | R = (1 − ∏ P_err,i) × φ, onde P_err,i = 1 − wi, wi = min(1, pct_k≥2 / taxa_modelo) | outcome_reader.py |
| `valor_ponderado_risco` | score_r_pct × mont_mi | Calculada no dashboard |
| `embedding_distance` | ‖vector − centroid‖₂ por dicionário (6 distâncias: account/unit × ik/autoencoder/tcnautoencoder) | analyze_ia.py |
| `n_grupos_sinalizado` | count(distinct grupo_id onde pelo menos 1 modelo do grupo sinalizou) | Calculada no dashboard |

## 4. Navegação Proposta por Abas Temáticas

### 4.1 Aba "Comando" (Visão Executiva)

**ID:** `tab_comando`

**Contexto:** Acompanhamento macro do risco operacional e financeiro do período.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `cmd_kpi_total_pagamentos` | Card KPI | Total de pagamentos no período | Número com comparação vs período anterior |
| `cmd_kpi_valor_total` | Card KPI | Valor total em R$ | Número formatado BRL com delta % |
| `cmd_kpi_atipicos` | Card KPI | Total de registros atípicos (ensemble) | Número com taxa de atipicidade % |
| `cmd_kpi_valor_risco` | Card KPI | Σ(score_r_pct × mont_mi) — valor ponderado em risco | Número formatado BRL; principal KPI financeiro |
| `cmd_kpi_score_r_medio` | Card KPI | Média de score_r_pct dos no_doc sinalizados | Percentual com tendência |
| `cmd_chart_tendencia_temporal` | Gráfico de linha | Tendência temporal de atipicidades e valor em risco por mês/semana | Dual-axis: contagem + valor |
| `cmd_heatmap_temporal` | Heatmap | Concentração de atipicidades por dia da semana × semana do ano | Cores por intensidade |
| `cmd_rank_unidades` | Tabela ranking | Top unidades (area_depto) por valor_ponderado_risco | Tabela ordenada, clicável para drill-down |
| `cmd_rank_destinos` | Tabela ranking | Top destinos por valor_ponderado_risco | Tabela ordenada, clicável |
| `cmd_rank_no_doc` | Tabela ranking | Top 10 investigações do dia (no_doc por score_r_pct desc) | Tabela com semáforo de criticidade |

**Valor ao analista:** Direciona rapidamente para onde agir primeiro, priorizando por materialidade financeira ponderada pelo risco probabilístico.

### 4.2 Aba "Saúde do Pipeline"

**ID:** `tab_saude_pipeline`

**Contexto:** Supervisão de execução técnica, completude dos dados e qualidade dos testes.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `sp_matriz_status` | Matriz semáforo | Status dos artefatos esperados por etapa (ingestão, features, modelos, ensemble, IA) | Verde/amarelo/vermelho por célula |
| `sp_gantt_execucao` | Gantt chart | Cada arquivo como linha, etapas como barras horizontais com duração | Baseado em fact_pipeline_log |
| `sp_alerta_regressao` | Tabela alertas | Comparação de tempo da última execução vs benchmark (performance_benchmark.md) | Destaque de desvios > 20% |
| `sp_freshness` | Timeline | Freshness dos arquivos e inconsistências de schema | Data de modificação + validação |
| `sp_cobertura_etapas` | Barra empilhada | Cobertura por etapa (% de registros processados em cada fase) | Barras proporcionais |
| `sp_metricas_resultado` | Tabela | Métricas extraídas do campo `resultado` dos logs (ex: registros_gravados, registros_lidos) | Tendência por execução |
| `sp_coverage_pytest` | Card + tabela | Cobertura de testes pytest: % global e por módulo | Semáforo: verde (>80%), amarelo (50-80%), vermelho (<50%) |
| `sp_coverage_tendencia` | Gráfico de linha | Evolução da cobertura de testes ao longo do tempo | Se houver histórico disponível |

**Valor ao analista:** Evita análise em base incompleta, detecta regressão de performance e monitora qualidade do código.

### 4.3 Aba "Modelos e Ensemble"

**ID:** `tab_modelos_ensemble`

**Contexto:** Entender comportamento dos detectores, qualidade do consenso e concordância entre grupos funcionais.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `me_taxa_sinalizacao` | Barras agrupadas | Taxa de sinalização por modelo, agrupada por grupo funcional | Barras coloridas por grupo, com linha de referência da média |
| `me_upset_modelos` | UpSet plot | Interseção de modelos — quais combinações coocorrem | UpSet interativo com filtro por tamanho de interseção |
| `me_heatmap_concordancia_grupo` | Heatmap 4×4 (ou 5×5) | Concordância inter-grupo: Jaccard entre cada par de grupos funcionais | Cores por intensidade de concordância |
| `me_correlacao_intragrupo` | Heatmap por grupo | Correlação de votos entre modelos dentro do mesmo grupo | Identifica redundância intra-grupo |
| `me_consenso_curva` | Gráfico de linha | Distribuição de consenso: no_doc por >= k modelos e >= k grupos | Dual-axis: por modelo e por grupo |
| `me_wi_pesos` | Barras | Peso Wi de cada modelo no cálculo de score_r_pct | Barra horizontal ordenada por Wi desc |
| `me_filtro_grupo` | Controle de filtro | Filtrar registros por "sinalizado por >= N grupos distintos" | Slider ou dropdown, afeta todas as tabelas downstream |

**Valor ao analista:** Permite calibrar confiança da decisão, detectar redundância entre modelos e navegar por concordância de grupos funcionais.

### 4.4 Aba "Risco Financeiro"

**ID:** `tab_risco_financeiro`

**Contexto:** Medir exposição financeira associada a atipicidades ponderada pelo score de risco.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `rf_waterfall_impacto` | Waterfall chart | Valor ponderado em risco (score_r_pct × mont_mi) por período e unidade | Barras de contribuição incremental |
| `rf_pareto_destinos` | Pareto interativo | Concentração 80/20 por destino: quais destinos acumulam 80% do valor em risco | Curva Pareto com barra + linha |
| `rf_pareto_no_doc` | Pareto interativo | Concentração 80/20 por no_doc | Idem |
| `rf_tabela_criticidade` | Tabela priorizada | Registros ordenados por valor_ponderado_risco desc, com score_r_pct, n_grupos, mont_mi | Tabela com filtros e paginação |
| `rf_alto_valor_baixo_hist` | Tabela destaque | Casos de alto valor com baixo histórico (e_primeiro=1 ou dias_ultimo alto) | Filtro automático + semáforo |
| `rf_scatter_risco_valor` | Scatter plot | score_r_pct (eixo X) × mont_mi (eixo Y) — identifica quadrante de alto risco + alto valor | Quadrantes coloridos |

**Valor ao analista:** Prioriza investigação por materialidade financeira real, não apenas por contagem de modelos.

### 4.5 Aba "Drift e Estabilidade"

**ID:** `tab_drift_estabilidade`

**Contexto:** Monitorar mudanças de distribuição e possível degradação de regras/modelos.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `de_psi_por_feature` | Barras + semáforo | PSI (Population Stability Index) por feature crítica: score vs treino | Verde (<0.1), amarelo (0.1–0.25), vermelho (>0.25) |
| `de_ks_por_feature` | Barras | Estatística KS (Kolmogorov-Smirnov) por feature | Complementar ao PSI |
| `de_drift_temporal` | Linha temporal | Evolução de métricas de drift ao longo dos períodos de score | Baseado em fact_drift (drift_log.jsonl) |
| `de_taxa_modelo_temporal` | Linhas múltiplas | Taxa de sinalização por modelo ao longo do tempo | Detecta modelo que muda comportamento abruptamente |
| `de_radar_periodos` | Radar chart | Comparação de distribuição de features entre 2 períodos selecionados | Eixos por feature |
| `de_alertas_estabilidade` | Tabela alertas | Features/modelos com drift acima de threshold | Ordenado por severidade |
| `de_referencia_treino` | Tabela informativa | Exibe mean/std de ruler.json e tcnautoencoder_scaler.json para cada feature | Contextualiza z-scores observados |

**Valor ao analista:** Antecipação de perda de performance e necessidade de retreino. Contextualiza desvios usando as referências do treino.

### 4.6 Aba "Explicabilidade"

**ID:** `tab_explicabilidade`

**Contexto:** Justificar por que cada registro foi sinalizado, com transparência total.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `ex_contrib_features` | Barras horizontais | Features determinantes por registro/modelo (SHAP e equivalentes de features_context) | Top N features com contribuição positiva/negativa |
| `ex_desvio_referencia` | Tabela contextual | Para cada feature: valor observado, mean/std do treino (ruler), z-score, interpretação textual | Ex: "mont_mi_z = 5.2 → 5.2σ acima da média do treino (R$ 203M ± R$ 1.01B)" |
| `ex_regras_acionadas` | Lista estruturada | Regras estatísticas acionadas por registro (faixa IQR, distância, recência, novidade) | Linguagem de auditoria |
| `ex_radar_embedding` | Radar chart (6 eixos) | Distância ao centroide nos 6 dicionários de embedding (account/unit × ik/autoencoder/tcnautoencoder) | Eixos normalizados; destaque quando is_oov=true |
| `ex_scatter_embedding_2d` | Scatter plot | Projeção 2D (UMAP) dos embeddings por categoria, com registro destacado | Clusters visuais; ponto do registro em cor contrastante |
| `ex_texto_explicacao` | Bloco textual | Explicação textual estruturada combinando features_context + heurísticas do pipeline | Linguagem de auditoria formatada |

**Valor ao analista:** Facilita documentação de achados, contextualiza z-scores com referências reais do treino e mostra posição do registro no espaço de embeddings.

### 4.7 Aba "IA - Casos no_doc"

**ID:** `tab_ia_casos`

**Contexto:** Investigação aprofundada dos no_doc processados por IA.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `ia_tabela_mestre` | Tabela mestre | Lista de no_doc analisados pela IA com: score_r_pct, n_modelos_sinalizado, n_grupos_sinalizado, grupos_detectaram, valor_ponderado_risco, confianca_ia | Tabela com filtros avançados, ordenação padrão por score_r_pct desc |
| `ia_filtro_grupo` | Controle de filtro | Filtrar por grupo funcional, por número mínimo de grupos, por faixa de score_r_pct | Dropdowns + sliders |
| `ia_dossie_lateral` | Painel lateral | Dossiê completo do no_doc selecionado: motivo_atipicidade, modelos detectores, features_context, embedding_context | Painel fixo à direita com scroll |
| `ia_textos_pagamento` | Bloco textual | txt_hist_completo, txt_hist_padrao, txt_referencia, txt_cabecalho | Fallback "encontra-se em branco na base" quando vazio |
| `ia_cadastro_destino` | Bloco informativo | cpf_cnpj, termo, nome do destino + indicador de completude cadastral | Semáforo de completude por campo |
| `ia_timeline_caso` | Timeline | Trilha temporal do no_doc: lançamentos históricos e posição do registro atípico | Eixo temporal com marcadores |
| `ia_navegacao_caso` | Controle | Navegação "caso anterior/próximo" para revisão em lote | Botões + atalho de teclado |
| `ia_consulta_ia_caso` | Botão + formulário | Enviar caso com contexto para IA ad-hoc com pergunta do usuário (ver Seção 11) | Botão contextual + campo de pergunta |

**Valor ao analista:** Reduz tempo de investigação por caso e melhora qualidade do parecer.

### 4.8 Aba "Qualidade Cadastral e Relacionamentos"

**ID:** `tab_qualidade_cadastral`

**Contexto:** Avaliar confiabilidade cadastral e vínculos entre documentos/destinos.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `qc_completude_campos` | Barras | Completude de base_bp por campo (cpf_cnpj, termo, nome) | % preenchido por campo |
| `qc_sem_match` | Tabela | Registros/destinos sem match cadastral | Com flag de reconciliação automática |
| `qc_conflitos` | Tabela | Conflitos de cadastro (mesmo destino com dados divergentes) | Destaque de divergências |
| `qc_grafo_rede` | Grafo interativo | Rede no_doc → destino → entidade (cpf_cnpj) | Nodes clicáveis; destaque de padrões suspeitos |
| `qc_destinos_oov` | Tabela | Destinos com is_oov=true em qualquer dicionário de embedding | Categorias novas/raras |

**Valor ao analista:** Evita decisões com informação cadastral incompleta e identifica padrões ocultos de relacionamento.

### 4.9 Aba "Pesquisa e Score"

**ID:** `tab_pesquisa_score`

**Contexto:** Busca e exploração livre na base de score e nos resultados dos modelos.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `ps_busca` | Campo de busca | Busca por no_doc, destino, emp, area_depto com autocomplete | Input com sugestões |
| `ps_filtros_avancados` | Painel de filtros | Faixa de mont_mi, período, tipo_doc, area_depto, faixa de score_r_pct | Sliders + dropdowns |
| `ps_resultado_busca` | Tabela | Registros encontrados com todas as flags de modelos, score_r_pct, grupo funcional | Tabela paginada |
| `ps_detalhe_registro` | Painel expandível | Dado um no_doc: todos os registros no score + flags + posição no ranking | Expansão por clique |
| `ps_contexto_ruler` | Tabela informativa | Para o registro selecionado: valor de cada feature vs mean/std do ruler, z-score derivado | Contextualiza desvio |
| `ps_embedding_distancia` | Mini radar | Distância ao centroide nos 6 dicionários para o registro selecionado | Radar compacto inline |

**Valor ao analista:** Permite investigação livre, sem depender da fila priorizada.

### 4.10 Aba "Exportação e Evidências"

**ID:** `tab_exportacao`

**Contexto:** Entregar evidência auditável para atuação e governança.

**Componentes:**

| ID do componente | Tipo | Apresenta | Como mostra |
| --- | --- | --- | --- |
| `exp_gerador_relatorio` | Formulário + botão | Gerador de relatório por lote/no_doc com filtros aplicados | Seleção de casos + formato |
| `exp_formatos` | Seleção | Exportação em CSV, XLSX e PDF de sumário | Botões por formato |
| `exp_pacote_caso` | Gerador | Pacote de caso com histórico, justificativas, gráficos e registro de consultas IA | ZIP por caso |
| `exp_log_sessao` | Tabela | Registro de filtros e exportações da sessão atual para auditoria | Automaticamente preenchida |

**Valor ao analista:** Acelera comunicação com auditoria, conformidade e áreas demandantes.

## 5. Experiência de Investigação de no_doc (Fluxo recomendado)

- Passo 1: Selecionar no_doc na aba "IA - Casos no_doc" (`ia_tabela_mestre`), priorizando por score_r_pct.
- Passo 2: Revisar motivo IA + consenso de modelos + número de grupos funcionais concordantes + criticidade financeira (valor_ponderado_risco).
- Passo 3: Consultar distância ao centroide nos embeddings (`ia_dossie_lateral` → `ex_radar_embedding`).
- Passo 4: Validar textos de pagamento e cadastro de destino (`ia_textos_pagamento`, `ia_cadastro_destino`).
- Passo 5: Consultar explicabilidade e histórico temporal do caso (`tab_explicabilidade`).
- Passo 6: Se necessário, submeter pergunta ad-hoc à IA com contexto do componente atual (`ia_consulta_ia_caso`).
- Passo 7: Concluir parecer e exportar evidência (`tab_exportacao`).

## 6. Empacotamento Sem Container (Pasta zipável)

### 6.1 Estrutura de Entrega

```text
Dashboard_Pagamentos_Package/
  index.html                        # Navegação estática + links para modos de uso
  README_EXECUCAO.md
  launch_local.bat                  # Windows: verifica Python, instala deps, abre browser
  launch_local.sh                   # Linux: idem
  requirements.txt                  # Dependências Python pinadas
  app/
    main.py                         # Entry point (streamlit run)
    build_db.py                     # Construtor do DuckDB (idempotente por hash)
    bedrock_client.py               # Módulo extraído do analyze_ia.py (proxy + auth)
    component_context.py            # Registro de contexto IA por componente (Seção 11)
    pages/
      01_comando.py
      02_saude_pipeline.py
      03_modelos_ensemble.py
      04_risco_financeiro.py
      05_drift_estabilidade.py
      06_explicabilidade.py
      07_ia_casos.py
      08_qualidade_cadastral.py
      09_pesquisa_score.py
      10_exportacao.py
  data/
    dashboard.duckdb                # Base analítica construída
    manifests/
      data_manifest.json            # Hashes SHA256 dos fontes + offsets de logs
      model_manifest.json
  static_reports/                   # HTMLs pré-gerados para modo offline
  assets/
    css/
    js/
    img/
```

### 6.2 Papel do index.html

Página inicial de navegação e operação. Dois modos independentes:

- **Modo Interativo Local:** executa app Python localmente (`launch_local.sh` → `pip install` → `build_db.py` → `streamlit run app/main.py`). Requer Python 3.10+.
- **Modo Relatórios Estáticos:** HTMLs pré-gerados em `static_reports/` para consulta offline sem Python. Funciona em qualquer browser.

Os dois modos são independentes e ambos funcionais sem o outro.

### 6.3 Princípios de Portabilidade

- Sem dependência de container.
- Scripts de inicialização para Windows e Linux.
- Dependências Python definidas em `requirements.txt` com versões pinadas.
- Verificação automática de ambiente e mensagem guiada de instalação.
- Primeira execução demora (build do DuckDB); subsequentes são rápidas (idempotência por hash).

## 7. Inicialização Automática da Base Analítica

Ao iniciar o dashboard (ou ao abrir o package), executar pipeline:

- Etapa 1: Detectar arquivos fonte em `input`, `output`, `model_artifacts`, `log`, `tests`.
- Etapa 2: Calcular SHA256 de cada arquivo e comparar com `data_manifest.json`. Pular arquivos sem alteração.
- Etapa 3: Validar esquema mínimo e qualidade dos campos críticos.
- Etapa 4: Consolidar e normalizar chaves (`emp`, `no_doc`, `data_lancto`, `id`, `destino`).
- Etapa 5: Gerar tabelas canônicas, incluindo `dim_grupo_modelo` e `n_grupos_sinalizado` por registro.
- Etapa 6: Calcular agregados pré-computados (totais por unidade, período, modelo, grupo).
- Etapa 7: Salvar em `data/dashboard.duckdb` + atualizar manifest com hashes e offsets.
- Etapa 8: Publicar sumário de saúde dos dados.

Saídas da inicialização:

- `data/dashboard.duckdb`
- `data/manifests/data_manifest.json`
- `static_reports/health_check.html`

## 8. Segurança, Governança e Auditoria

- Mascaramento de campos sensíveis (cpf_cnpj parcialmente oculto) em visualização padrão.
- Níveis de detalhe por perfil de usuário (quando aplicável).
- Rastreabilidade de filtros e exportações para auditoria (`exp_log_sessao`).
- Proibição de exposição de credenciais e dados pessoais completos no pacote final.
- Registro de todas as consultas ad-hoc à IA em `dashboard_ia_queries.jsonl` (timestamp, usuário, pergunta, contexto enviado, resposta).

## 9. Stack Tecnológica Recomendada

| Camada | Tecnologia | Justificativa |
| --- | --- | --- |
| Banco analítico | DuckDB | Queries OLAP em arquivo local, sem servidor. Lê parquet nativamente. Window functions, CTEs, agregações. |
| Backend / servidor local | Streamlit | Prototipagem rápida, multipage nativo, cache de dados. Alternativa: Dash (mais controle de layout). |
| Visualização interativa | Plotly | Drill-down, hover, zoom. Suporta UpSet, Sankey, Waterfall, Radar. |
| Visualização declarativa | Altair / Vega-Lite | Gráficos compostos declarativos (facet, layer) para heatmaps e small multiples. |
| Grafos | pyvis ou Dash Cytoscape | Aba Qualidade Cadastral: rede no_doc → destino → entidade. |
| Projeção 2D de embeddings | UMAP (umap-learn) | Mais estável que t-SNE para scatter de categorias. |
| Relatórios estáticos | Jinja2 + HTML/CSS | Modo offline: HTMLs pré-renderizados com dados congelados. |
| Cliente IA (Bedrock) | boto3 + proxy.py existente | Reutiliza _build_bedrock_client e_prepare_token do analyze_ia.py. Extrair para bedrock_client.py. |
| Empacotamento | zipfile nativo | Pacote distribuível. Opcional: PyInstaller para executável sem Python. |

## 10. Roadmap de Implementação

### Fase 1 — Fundação de Dados

- Criar `build_db.py`: pipeline de consolidação automática em DuckDB com idempotência por hash.
- Definir esquema canônico completo (todas as tabelas da Seção 3.3).
- Implementar `dim_grupo_modelo` e cálculo de `n_grupos_sinalizado`.
- Testes de qualidade de dados e validação de esquema.
- Extrair `bedrock_client.py` do `analyze_ia.py`.
- Implementar `component_context.py` com registro de contexto de todos os componentes (Seção 11).

### Fase 2 — Novo Front-end Temático (abas primárias)

- Shell de navegação e design system.
- Aba Comando (`tab_comando`) com KPIs centrados em score_r_pct.
- Aba Saúde do Pipeline (`tab_saude_pipeline`) incluindo Gantt, cobertura pytest e consumo de drift_log.jsonl.
- Aba Modelos e Ensemble (`tab_modelos_ensemble`) com navegação por grupo funcional.
- Aba IA - Casos no_doc (`tab_ia_casos`) com dossiê completo e consulta ad-hoc à IA.

### Fase 3 — Profundidade Analítica

- Aba Explicabilidade (`tab_explicabilidade`) com radar de embeddings e scatter UMAP.
- Aba Drift e Estabilidade (`tab_drift_estabilidade`) com cálculo de PSI/KS.
- Aba Risco Financeiro (`tab_risco_financeiro`).
- Aba Qualidade Cadastral (`tab_qualidade_cadastral`) com grafo de rede.
- Aba Pesquisa e Score (`tab_pesquisa_score`).
- Fechar fluxo de investigação ponta a ponta por no_doc.

### Fase 4 — Empacotamento e Distribuição

- Gerar package zipável com index.html e scripts de execução.
- Publicar modo estático de consulta e guia de uso.
- Aba Exportação e Evidências (`tab_exportacao`).
- Documentação de usuário final.

## 11. Sistema de Contexto IA por Componente

### 11.1 Conceito

Todo componente visual do dashboard (aba, card, gráfico, tabela interativa) possui um **registro de contexto IA** (`component_context`). Esse registro é um metadado estruturado que descreve:

- **O que o componente representa** (semântica).
- **Como foi construído** (fonte de dados, cálculos, filtros aplicados).
- **Como deve ser analisado** (o que procurar, o que é normal, o que indica problema).

O registro de contexto IA é a base para que a funcionalidade de consulta ad-hoc à IA envie contexto suficiente e preciso, sem depender da qualidade da pergunta do usuário.

### 11.2 Estrutura do Registro de Contexto

Cada componente é identificado por um `component_id` único (ex: `cmd_kpi_valor_risco`) e possui:

{
  "component_id": "cmd_kpi_valor_risco",
  "component_type": "card_kpi",
  "tab_id": "tab_comando",
  "display_name": "Valor Ponderado em Risco",
  "description": "Soma de (score_r_pct × mont_mi) para todos os no_doc sinalizados no período. Representa a exposição financeira ajustada pela probabilidade de atipicidade real.",
  "data_source": "fact_ensemble JOIN fact_pagamentos ON keys; WHERE n_modelos_sinalizado >= ENSEMBLER_MIN_MODELS",
  "calculation": "SUM(score_r_pct * mont_mi) agrupado por período. score_r_pct = (1 − ∏ P_err,i) × φ conforme outcome_reader.py. mont_mi é o valor original em moeda interna.",
  "analysis_guide": "Valores altos indicam concentração de risco. Comparar com período anterior para identificar tendência. Se o valor crescer sem aumento proporcional de registros atípicos, indica que os novos sinalizados têm valores unitários mais altos. Investigar no_doc com maior contribuição individual via tab_risco_financeiro.rf_pareto_no_doc.",
  "related_components": ["cmd_kpi_atipicos", "cmd_kpi_score_r_medio", "rf_waterfall_impacto"],
  "filters_applicable": ["período", "area_depto", "destino"],
  "caveats": "score_r_pct depende do parâmetro φ (padrão 0.25) e das taxas de sinalização dos modelos. Se um modelo for adicionado/removido do ensemble, os scores mudam retroativamente."
}

### 11.3 Campos do Registro

| Campo | Tipo | Obrigatório | Descrição |
| --- | --- | --- | --- |
| `component_id` | string | Sim | Identificador único do componente (snake_case, prefixo da aba) |
| `component_type` | enum | Sim | card_kpi, chart_line, chart_bar, chart_scatter, chart_heatmap, chart_radar, chart_waterfall, chart_pareto, chart_upset, chart_gantt, chart_sankey, table_ranking, table_detail, table_alert, graph_network, timeline, filter_control, text_block, form_input |
| `tab_id` | string | Sim | ID da aba que contém o componente |
| `display_name` | string | Sim | Nome legível exibido na interface |
| `description` | string | Sim | O que o componente representa — semântica de negócio |
| `data_source` | string | Sim | Tabelas canônicas e JOINs usados, com filtros de base |
| `calculation` | string | Sim | Fórmulas e agregações aplicadas; referência ao módulo Python de origem |
| `analysis_guide` | string | Sim | Como interpretar os dados: o que é normal, o que indica problema, quais ações tomar |
| `related_components` | list[string] | Sim | IDs de componentes correlacionados para navegação cruzada |
| `filters_applicable` | list[string] | Sim | Filtros que afetam este componente |
| `caveats` | string | Não | Limitações, premissas ou condições que alteram a interpretação |

### 11.4 Registro de Contexto para Abas

Cada aba também possui registro de contexto, descrevendo a narrativa analítica da aba como um todo:

{
  "component_id": "tab_comando",
  "component_type": "tab",
  "tab_id": "tab_comando",
  "display_name": "Comando (Visão Executiva)",
  "description": "Aba de visão executiva para acompanhamento macro do risco operacional e financeiro do período. Responde às perguntas: Qual a exposição total? Onde está concentrado o risco? Quais casos investigar primeiro?",
  "data_source": "fact_ensemble, fact_pagamentos, dim_grupo_modelo",
  "calculation": "Agregações de valor_ponderado_risco e contagens por unidade/destino/no_doc. KPIs com comparação vs período anterior.",
  "analysis_guide": "Começar pelos KPIs de topo. Se valor_ponderado_risco cresceu, verificar se é por volume ou por intensidade. Usar rankings para direcionar drill-down. Os Top 10 no_doc geralmente concentram >50% do valor em risco.",
  "related_components": ["tab_risco_financeiro", "tab_ia_casos"],
  "filters_applicable": ["período", "area_depto"],
  "caveats": "KPIs refletem apenas registros com n_modelos_sinalizado >= ENSEMBLER_MIN_MODELS (atualmente 4)."
}

### 11.5 Fluxo de Consulta Ad-Hoc à IA

1. Usuário clica "Consultar IA" em qualquer componente do dashboard.
2. Frontend captura automaticamente:
   - `component_context` do componente clicado (incluindo description, calculation, analysis_guide).
   - `component_context` da aba pai.
   - Filtros ativos no momento.
   - Dados visíveis no componente (tabela/gráfico serializado como JSON resumido).
   - Se gráfico: SVG ou dados de plotagem.
3. Usuário escreve pergunta no formulário aberto.
4. Backend monta payload:
   - System prompt: reutiliza base do analyze_ia.py (analista contábil-financeiro com foco em explicabilidade).
   - User prompt: contexto do componente + dados capturados + pergunta do usuário.
   - Limitação de tamanho: truncar dados visíveis se exceder limite de tokens.
5. Envia via `bedrock_client.py` (reutiliza proxy.py, _build_bedrock_client,_prepare_token).
6. Resposta exibida em painel lateral inline no dashboard.
7. Toda interação logada em `dashboard_ia_queries.jsonl`:

   {
     "timestamp": "2026-04-01T15:30:00",
     "user": "LEOBR",
     "component_id": "cmd_kpi_valor_risco",
     "tab_id": "tab_comando",
     "question": "Por que o valor em risco cresceu 40% neste mês?",
     "context_sent": { ... },
     "response": "...",
     "model_id": "mistral.mistral-large-3-675b-instruct"
   }

### 11.6 Benefícios do Sistema de Contexto

- **Qualidade da resposta IA**: a IA recebe descrição precisa do que está vendo, como foi calculado e como interpretar. A pergunta do usuário complementa, mas não é a única fonte de contexto.
- **Consistência**: mesmo analistas menos experientes obtêm respostas com fundamento, pois o contexto estruturado garante que a IA entenda o componente.
- **Auditabilidade**: o registro de contexto enviado fica logado, permitindo reproduzir a consulta.
- **Manutenção**: quando um cálculo muda, atualizar o `component_context` correspondente garante que as consultas IA reflitam a mudança.
- **Documentação viva**: os registros de contexto funcionam como documentação inline de cada componente do dashboard.

### 11.7 Inventário Completo de Componentes com Contexto

Total: 10 abas + ~60 componentes individuais. A lista completa com IDs está distribuída nas Seções 4.1 a 4.10. A implementação em `component_context.py` deve conter o registro de todos os componentes listados nessas seções, mantidos em sincronia com o código de cada página.

## 12. Critérios de Sucesso

- Dashboard abre com base pronta sem etapas manuais de preparação.
- Analista identifica Top 10 casos críticos em menos de 5 minutos, priorizando por score_r_pct.
- Investigação completa de um no_doc (incluindo embeddings e consulta IA) em menos de 3 minutos.
- Navegação por grupo funcional permite identificar concordância inter-grupo em 1 clique.
- Consulta ad-hoc à IA retorna resposta contextualizada em < 30 segundos.
- Pacote zipável funciona em outra máquina sem container.
- Evidências exportadas reproduzem exatamente filtros e dados exibidos.
- Todo componente possui registro de contexto IA completo e atualizado.
