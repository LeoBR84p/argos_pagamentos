# doc_base_bp.md

Última versão em: 29/09/2026

## 1. Identificação

- **Arquivo:** src/base_bp.py
- **Tipo:** Pipeline de cadastro (base de parceiros de negócio por destino), com atualização opcional via SAP GUI Scripting (transação BP)
- **Tempo de execução (benchmark):** depende da sessão SAP e do número de destinos pendentes; não identificado no pipeline_log.jsonl atual [VERIFICAR COM AUTOR]

## 2. Objetivo

Manter `input/processed/base_bp.parquet` com um registro por `destino` (fornecedor/beneficiário do pagamento) e os campos cadastrais `nome`, `termo` e `cpf_cnpj`, consumidos por analyze_ia.py (payload e relatório) e export_xlsx.py (`nome_destino`, `cpf_cnpj`).

## 3. Posição no pipeline completo

```text
ingestion.py -> base_pagamentos_raw.parquet -> base_bp.py -> base_bp.parquet
                                                     |--updatesap (SAP BP)--^
base_bp.parquet -> analyze_ia.py -> export_xlsx.py
```

Execução manual, fora do `full` de src/run_pipeline.py (depende do SAP GUI no Windows: `win32com`, `pywintypes`). Não é pré-requisito de features.py nem dos modelos.

## 4. Dados de entrada

| Arquivo/Fonte | Motivo |
| --- | --- |
| input/base_pagamentos_raw.parquet (RAW_PAYMENTS_PATH) | modo padrão: lê só a coluna `destino`; ausente -> `FileNotFoundError` |
| input/processed/base_bp.parquet (BASE_BP_PATH) | base existente (incremental) e entrada do modo `--updatesap` |
| Sessão SAP GUI ativa (`--updatesap`) | consulta da transação BP por intervalos de destino |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/processed/base_bp.parquet | `destino` (category), `nome` (string), `termo` (category), `cpf_cnpj` (string); snappy; ordenado por `destino` |
| input/processed/sap_bp_update_batch_NNN.txt | TXT exportado do SAP por batch (`--updatesap`); removidos ao final, inclusive em falha (`finally`) |

## 6. Funcionamento

### 6.1 Modo padrão (`python src/base_bp.py`)

Duas etapas registradas em `log/pipeline_log.jsonl` (`1/2 - preparar diretorios`, `2/2 - extrair destinos unicos e gravar parquet`):

1. Garante `input/` e `input/processed/` (`helpers.ensure_project_dirs`).
2. `build_base_bp_from_parquet`: lê `destino` da base de pagamentos, normaliza (`_canonical_destino`: strip e `"123.0"` -> `"123"`), remove vazios e duplicados e ordena.
3. Incremental: carrega a base_bp existente (sem coluna `destino` -> `KeyError`) e adiciona **somente destinos novos**, com `nome`/`termo`/`cpf_cnpj` vazios; cadastros existentes não são sobrescritos.
4. Grava o parquet (snappy) e imprime o total e os novos destinos.

### 6.2 Modo `--updatesap`

Etapas `1/4` a `4/4` registradas no pipeline_log:

1. Carrega base_bp (ausente -> `FileNotFoundError`) e identifica destinos com `nome`, `termo` ou `cpf_cnpj` vazios; sem pendências, encerra.
2. `_build_optimal_ranges`: agrupa destinos numéricos pendentes em intervalos `[início, fim]` com `fim <= início + --max-distance`. Acima de `SAP_MISSING_BATCH_TRIGGER` (5000) pendências, informa que haverá batches.
3. Conecta ao SAP, abre a seleção da transação BP (até 3 tentativas), detecta as linhas editáveis da grade de intervalos (nenhuma -> `RuntimeError`) e ajusta `--batch-size` para no máximo esse número.
4. Por batch: preenche os intervalos, executa, exporta TXT (codepage `SAP_TXT_CPCODEPAGE = "4110"`) e lê com `_read_sap_bp_txt` (ignora 3 linhas, tenta utf-8, utf-8-sig, cp1252, latin-1 e utf-16; usa as 6 últimas colunas úteis `nome`, `nome2`, `termo`, `cpf_cnpj`, `ctpn`, `destino`; layout com menos de 6 colunas -> `RuntimeError`).
5. `_merge_bp_updates`: preenche apenas campos vazios por `destino` (primeira ocorrência do SAP) e regrava a base.

## 7. Parâmetros relevantes

Não usa src/config.py. CLI e constantes do módulo:

| Parâmetro | Padrão | Impacto |
| --- | --- | --- |
| `--updatesap` | desligado | ativa a atualização via SAP |
| `--max-distance` | `SAP_MAX_INTERVAL_DISTANCE = 1000` | amplitude máxima de cada intervalo de destinos |
| `--batch-size` | `SAP_BATCH_SIZE = 15` | intervalos por consulta (limitado às linhas editáveis; `SAP_INTERVAL_VISIBLE_ROWS = 15`) |

## 8. Premissas e limitações

- Só destinos numéricos entram nos intervalos da consulta SAP.
- `_parse_args` usa `parse_known_args` (argumentos desconhecidos são ignorados).
- As sondas de controles SAP (`_try_press`, `_try_select`, `_try_set_field_text`) capturam exceções genéricas e registram só em nível `debug`.

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_base_bp.py | 31 | normalização de destino, construção incremental, intervalos ótimos, batches, leitura do TXT SAP, merge de campos faltantes, modo `--updatesap` com SAP simulado, docstrings sem mojibake |
