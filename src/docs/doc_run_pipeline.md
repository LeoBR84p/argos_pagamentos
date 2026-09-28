# doc_run_pipeline.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/run_pipeline.py
- **Tipo:** Orquestrador (executa os scripts do pipeline em processos separados, com paralelismo entre modelos)
- **Tempo de execução (benchmark):** depende das etapas; os custos relativos em `MODEL_SCRIPTS` (minutos, ex.: tcnautoencoder 1500, autoencoder 61, lof 38) vêm de log/pipeline_log.jsonl e performance_benchmark.md e servem só para ordenar o escalonamento

## 2. Objetivo

Encadear as etapas do pipeline (modo `full`) ou executar os 15 modelos em paralelo (modo `models`), controlando dependências, decisões humanas, threads por processo e logs por script, sem alterar os artefatos que cada script gera quando executado manualmente.

## 3. Posição no pipeline completo

```text
[manual, fora do full] ingestion.py -> base_pagamentos_raw.parquet
                       base_users.py -> base_users.parquet
                       base_bp.py    -> base_bp.parquet
full (STAGE_ORDER):
features -> analyze_embedding -> set_embedding -> train_embedding_ik -> benford (--train-only)
-> models (--train-only) -> analyze_contamination -> set_contamination -> recalibrate
-> score (modelos --score-only + benford --score-only) -> probability -> outcome_reader -> export_xlsx (--skip-if-stale)
[manual] proxy.py --run "python src/analyze_ia.py" -> export_xlsx.py
```

A ingestão fica fora do `full` porque depende do SAP GUI (Windows) e de planilhas Excel. analyze_ia.py também não é etapa do `full`; o export_xlsx do `full` é pulado (exit 0) quando o relatório do analyze_ia é anterior ao CSV atual do outcome_reader.

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/base_pagamentos_raw.parquet (RAW_PAYMENTS_PATH) | exigido pelas etapas `features`, `benford` e `score` |
| input/processed/base_users.parquet (BASE_USERS) | exigido pela etapa `features` (area_depto via user2) |
| painéis, dicts IK, dict_iqr.json, ruler.json | exigidos pelas etapas seguintes (`Stage.requires`) |
| `--decisions-embedding`, `--decisions-contamination` (JSON) | decisões humanas para set_embedding.py e set_contamination.py |

BASE_BP_PATH não é exigido pelo orquestrador (é lido por analyze_ia/export_xlsx).

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| `log/run/<timestamp>/<script>.log` | saída de cada script executado |
| `log/run/<timestamp>/summary.json` | parâmetros da execução e resultado de cada script (gravado também em falha) |
| log/pipeline_log.jsonl | evento de resumo da execução |
| artefatos de cada script | os mesmos da execução manual (model_artifacts/, output/, input/processed/) |

## 6. Funcionamento

1. **Modos**: `models` (modelos em paralelo; `--train-only`, `--score-only` ou `--recalibrate`), `full` (etapas encadeadas; `--from`/`--to` fatiam `STAGE_ORDER`) e `plan` (mostra o plano). `--dry-run` também só mostra o plano.
2. **Paralelismo**: `--workers` (padrão 2) processos x `--threads-per-worker` (padrão 2) threads; cada filho recebe `CONTABIL_N_JOBS`, `OMP_NUM_THREADS`, OPENBLAS/MKL/NUMEXPR e `LOKY_MAX_CPU_COUNT` iguais ao número de threads. Modelos ordenados do mais caro para o mais barato.
3. **Modelos exclusivos**: nos modos com score, `lof` e `knn` rodam depois do pool, um por vez, com todas as threads (workers x threads); no treino entram no pool normal.
4. **Recalibração**: `CONTAMINATION_MODELS` (12 modelos) recalculam o limite com a contamination atual, sem retreino.
5. **Decisões humanas**: `set_embedding` e `set_contamination` só rodam com o arquivo de decisão; sem ele, o `full` para antes com instruções. `--decisions-contamination` com analyze_contamination e set_contamination na mesma execução é recusado na partida (a decisão precisa citar a análise da mesma execução).
6. **`--score-only`** no `full`: pula embeddings, benford/models de treino, analyze/set_contamination e recalibrate (com aviso); features roda só o build_score. **`--train-only`**: vai até recalibrate e pula score, probability, outcome_reader e export_xlsx.
7. **Falhas**: sem `--continue-on-error`, a falha de um modelo cancela os demais (checagem a cada `CANCEL_POLL_SECONDS = 0.5`; `terminate()` e, após `TERMINATE_GRACE_SECONDS = 10`, `kill()`). Código de saída: 0 ok, 1 falha de script, 2 erro do orquestrador.

## 7. Parâmetros relevantes

Não lê parâmetros de modelo de src/config.py; define `CONTABIL_N_JOBS` lido por `config._resolve_n_jobs()` em cada filho (ver doc_config_global.md). Constantes: `PHYSICAL_CORES_DEFAULT = 4`, `DEFAULT_WORKERS = 2`, `DEFAULT_THREADS_PER_WORKER = 2`, `EXCLUSIVE_MODELS = ("lof", "knn")`, `MODEL_SCRIPTS`, `IK_MODELS`, `CONTAMINATION_MODELS`, `STAGE_ORDER`, `HUMAN_DECISION_STAGES`, `SCORE_ONLY_SKIPPED_STAGES`, `TRAIN_ONLY_SKIPPED_STAGES`.

```bash
python src/run_pipeline.py models
python src/run_pipeline.py models --recalibrate
python src/run_pipeline.py full --from set_contamination --decisions-contamination Y.json
python src/run_pipeline.py full --score-only
python src/run_pipeline.py plan
```

## 8. Premissas e limitações

- Máquina alvo: 4 núcleos físicos / 8 threads, 16 GB (docstring do módulo).
- Diferença para o projeto contábil de referência: as etapas `ingestion` e `general_ledger` foram removidas do `full`; `export_xlsx` foi acrescentada ao final.

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_run_pipeline.py | 48 | plano e fatiamento de etapas, entradas exigidas, decisões humanas, modos score-only/train-only/recalibrate, ambiente de threads, cancelamento em falha, summary.json |
