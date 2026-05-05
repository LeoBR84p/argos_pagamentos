# doc_dashboard.md

Ultima versao em: 25/04/2026

## 1. Objetivo

Implementar o dashboard Argos em src/dashboard para orquestrar o pipeline em cinco abas:

- Setup
- ETL
- Treinamento
- Drift
- Pontuacao

A implementacao prioriza execucao guiada das etapas existentes do projeto, mantendo rastreabilidade via logs padronizados.

## 2. Arquivos

- src/dashboard/main.py
- src/dashboard/__init__.py
- tests/test_dashboard.py

## 3. Funcionalidades

### 3.1 Faixa de Status

No topo, o dashboard exibe cinco badges de estado com status:

- nao_executado
- em_execucao
- concluido
- erro

Os dados sao persistidos em log/dashboard_state.json.

### 3.2 Aba Setup

- Edicao de periodos: START_TRAIN, END_TRAIN, START_FIT, END_FIT.
- Edicao de parametros: VARIANTE, MIN_MODELS_FOR_ANALYZE_IA, EMBEDDING_DIM, C_REAL.
- Edicao das taxas de contamination por modelo.
- Preview do src/config.py.
- Salvamento com backup automatico em audit/config.py.bak_YYYYMMDD_HHMMSS.

### 3.3 Aba ETL

- Execucao individual de ingestion.py, base_users.py, base_bp.py e features.py.
- Execucao sequencial do ETL completo.
- Verificacao de SAP GUI via COM quando disponivel.
- Cancelamento emergencial por PID usando taskkill.

### 3.4 Aba Treinamento

- Etapas opcionais de embedding: train_embedding_ik.py, analyze_embedding.py, set_embedding.py.
- Treino da primeira rodada dos modelos.
- Ciclo de contamination: analyze_contamination.py e set_contamination.py.
- Treino da segunda rodada dos modelos com contamination.
- Botoes dedicados para autoencoder e tcnautoencoder.

### 3.5 Aba Drift

- Execucao de script dedicado de drift quando existir em src/dashboard/drift_monitor.py.
- Visualizacao das ultimas linhas de log/drift_monitor.jsonl.

### 3.6 Aba Pontuacao

- Execucao de probability.py, outcome_reader.py e analyze_ia.py.
- Lista dos artefatos mais recentes em output e output/analyze.

## 4. Logging

Cada execucao de etapa registra evento em log/pipeline_log.jsonl usando:

- helpers.get_general_logger
- helpers.log_execution_event

Formato segue o padrao JSONL do projeto com user, arquivo, etapa, inicio, fim e resultado.

## 5. Execucao

Com ambiente ativo:

```bash
streamlit run src/dashboard/main.py
```

## 6. Testes

Teste unitario dedicado:

```bash
pytest tests/test_dashboard.py
```

Cobre:

- serializacao de literais Python para escrita em config.py;
- substituicao controlada de chaves com apply_config_updates.
