# doc_dashboard2.md

Ultima versao em: 01/04/2026

## 1. Objetivo

Implementar o dashboard de segunda geracao em `src/dashboard2`, alinhado ao `PLAN_DASHBOARD.MD`, com:

- geracao automatica de base analitica em DuckDB;
- abas tematicas para operacao analitica;
- registro de contexto de componentes para consultas IA;
- empacotamento sem dependencia de container.

## 2. Arquitetura Implementada

- `src/dashboard2/build_db.py`:
  - monta `data/dashboard.duckdb`;
  - calcula hash SHA256 dos arquivos fonte;
  - persiste `data/manifests/data_manifest.json`;
  - processa logs JSONL com offset incremental para `fact_pipeline_log` e `fact_drift`;
  - gera `static_reports/health_check.html`.
- `src/dashboard2/component_context.py`:
  - catalogo `ComponentContext` por aba/componente para contexto IA.
- `src/dashboard2/app/main.py`:
  - app Streamlit modular com 10 abas do plano;
  - KPIs executivos, filtros, tabelas e graficos essenciais;
  - registro de consultas ad-hoc em `log/dashboard_ia_queries.jsonl`.
- `src/dashboard2/app/pages/01..10_*.py`:
  - módulos temáticos separados por aba para facilitar evolução incremental.
- `src/dashboard2/build_package.py`:
  - gerador da estrutura zipável `Dashboard_Pagamentos_Package/`.

## 2.1 Pacote Distribuível

Estrutura criada em `Dashboard_Pagamentos_Package/`:

- `index.html`
- `README_EXECUCAO.md`
- `launch_local.bat`
- `launch_local.sh`
- `requirements.txt`
- `app/main.py`
- `app/build_db.py`
- `app/pages/`
- `data/manifests/`
- `static_reports/`
- `assets/css`, `assets/js`, `assets/img`

## 3. Tabelas Canonicas Geradas

- `fact_pagamentos`
- `fact_scores_modelos`
- `fact_ensemble`
- `fact_ia`
- `fact_pipeline_log`
- `fact_drift`
- `fact_model_health`
- `fact_test_coverage`
- `dim_destino_bp`
- `dim_grupo_modelo`
- `ref_component_context`
- `ref_ruler_scaler`

## 4. Execucao

Exemplo local:

```bash
uv run streamlit run src/dashboard2/main.py
```

Ou para rebuild forçado da base:

```bash
uv run python -c "from dashboard2.build_db import ensure_dashboard_db; ensure_dashboard_db(force_rebuild=True)"
```

## 5. Dependencias

Adicionadas ao `pyproject.toml`:

- `duckdb`
- `streamlit`
- `plotly`

## 6. Observacoes

- A leitura de logs e incremental por offset, com fallback para rebuild completo quando o arquivo reduz de tamanho.
- Em ausencia de fontes, as tabelas canonicas sao criadas vazias para manter o app operavel.
