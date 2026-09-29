# doc_export_xlsx.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/export_xlsx.py
- **Tipo:** Utilitário de exportação (relatório xlsx para revisão humana)
- **Tempo de execução (benchmark):** não identificado no pipeline_log.jsonl atual [VERIFICAR COM AUTOR]

## 2. Objetivo

Gerar um xlsx com os pagamentos analisados pelo analyze_ia (uma linha por pagamento `id`), acrescentando campos da base de pagamentos (RAW_PAYMENTS_PATH) e o nome/CPF-CNPJ do destino a partir do cadastro de parceiros (base_bp). Não recalcula motivos nem sinais: isso pertence ao analyze_ia.

## 3. Posição no pipeline completo

```text
ingestion.py -> features.py -> _modelos.py -> outcome_reader.py -> analyze_ia.py -> export_xlsx.py
                                                        base_bp.py ------------------^
```

Dependências: `output/analyze/analyze_ia_report_<periodo>.parquet` (analyze_ia.py), `input/base_pagamentos_raw.parquet` (ingestion.py) e, opcionalmente, `input/processed/base_bp.parquet` (base_bp.py).

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| `output/analyze/analyze_ia_report_<periodo>.parquet` (mais recente por mtime, ou `--input`) | Linhas a exportar; colunas obrigatórias `id`, `emp`, `no_doc`, `unidade`, `destino`, `mont_mi`, `motivo_atipicidade`, `modelos_detectaram` |
| input/base_pagamentos_raw.parquet (`--payments`, padrão RAW_PAYMENTS_PATH) | `PAYMENT_COLUMNS` = `id`, `data_lancto`, `tipo_doc`, `user2`, `destino`, `txt_hist_completo`, lidas só para os ids do relatório (filtro pyarrow `id in ids`) |
| input/processed/base_bp.parquet (via `analyze_ia._load_base_bp_by_destino`) | `nome` e `cpf_cnpj` por destino; ausente -> campos vazios (nota no log, comportamento do analyze_ia) |
| output/analyze_ia_*.csv | Só com `--skip-if-stale`: referência de data para detectar relatório desatualizado |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| `output/relatorio_<periodo>.xlsx` (ou `--output`) | Aba `lancamentos` (ou `lancamentos_1..N` acima de 1.048.575 linhas) com as colunas abaixo |

Colunas (`OUTPUT_COLUMNS`), na ordem:

| Coluna | Origem |
| --- | --- |
| id | relatório (canonicalizado: `"123.0"` -> `"123"`) |
| emp | relatório |
| no_doc | relatório (canonicalizado) |
| data_lancto | base de pagamentos (formato `DD/MM/YYYY`) |
| unidade | relatório |
| tipo_doc | base de pagamentos |
| mont_mi | relatório (valor com sinal por natureza, calculado em features.py; formato `#,##0.00`) |
| motivo_atipicidade_LLM | relatório (`motivo_atipicidade`) |
| user | base de pagamentos (`user2`) |
| destino | base de pagamentos; sem correspondência do id, o do relatório |
| nome_destino | base_bp (`nome`; vazio se o destino não estiver no cadastro) |
| cpf_cnpj | base_bp (`cpf_cnpj`; vazio se ausente) |
| txt_hist_completo | base de pagamentos |
| modelos_detectaram | relatório |

## 6. Funcionamento

Quatro etapas monitoradas com `tqdm` e registradas em `log/pipeline_log.jsonl` (`_log_step` -> `log_execution_event`):

1. **resolver relatorio**: `--input` ou o `analyze_ia_report_*.parquet` mais recente em `output/analyze/`. Sem relatório -> erro em stderr e retorno 1. Com `--skip-if-stale`, se não houver relatório ou se ele for anterior ao `analyze_ia_*.csv` mais recente (outcome_reader rodou depois), registra "pulado" e retorna 0.
2. **ler relatorio, pagamentos e base_bp**: `_read_report` valida colunas (`ValueError`) e canonicaliza `id`/`destino`; `_fetch_payment_fields` exige a base (`FileNotFoundError`) e as colunas (`ValueError`), converte textos para `string` e mantém a primeira ocorrência por `id`; `_load_base_bp_by_destino` recebe os destinos da base e do relatório.
3. **montar colunas do xlsx**: `build_export_frame` faz merge `many_to_one` por `id`; imprime AVISO para ids sem pagamento e linhas sem `nome_destino`.
4. **gravar xlsx**: `write_xlsx` em modo write-only do openpyxl, cabeçalho em negrito congelado, autofiltro, larguras em `COLUMN_WIDTHS`; escrita atômica (`<arquivo>.xlsx.tmp` renomeado ao final). O período do nome vem de `analyze_ia_report_<periodo>`.

## 7. Parâmetros relevantes

Não usa src/config.py. Constantes do módulo: `REPORT_GLOB`, `INPUT_CSV_GLOB`, `PAYMENT_COLUMNS`, `OUTPUT_COLUMNS`, `EXCEL_MAX_ROWS = 1_048_575`, `COLUMN_WIDTHS`. CLI: `--input`, `--payments`, `--output`, `--skip-if-stale`.

## 8. Premissas e limitações

- A base de pagamentos deve conter os mesmos `id` gravados nos painéis por features.py.
- Ids repetidos na base de pagamentos: vale a primeira ocorrência.
- Substitui a exportação baseada em `general_ledger` do projeto contábil de referência (não se aplica a pagamentos).

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_export_xlsx.py | 9 | colunas e valores do xlsx, coluna ausente na base ou no relatório, base ausente, `--skip-if-stale`, ausência de relatório, divisão em abas acima do limite do Excel, `--input`/`--output` explícitos, período a partir do nome |
