# doc_ingestion.md

Última versão em: 29/09/2026

## 1. Identificação

- **Arquivo:** src/ingestion.py
- **Tipo:** Pipeline ETL de extração SAP (FBL1N) e consolidação da base de pagamentos
- **Tempo de execução (benchmark):** dependente da latência da sessão SAP GUI e do volume do período; não identificado no pipeline_log.jsonl atual [VERIFICAR COM AUTOR]

## 2. Objetivo

Extrair o relatório FBL1N via SAP GUI Scripting, exportá-lo em XLSX, convertê-lo para parquet tipado e consolidá-lo na base acumulada `input/base_pagamentos_raw.parquet` (RAW_PAYMENTS_PATH), fonte única de features.py, do Benford, de base_bp.py, analyze_ia.py e export_xlsx.py.

## 3. Posição no pipeline completo

```text
ingestion.py -> base_pagamentos_raw.parquet -> features.py -> _modelos.py -> outcome_reader.py -> analyze_ia.py -> export_xlsx.py
base_users.py -> base_users.parquet --------------^
base_pagamentos_raw.parquet -> base_bp.py -> base_bp.parquet -> analyze_ia.py / export_xlsx.py
```

Execução manual, fora do `full` de src/run_pipeline.py. Dependências: sessão SAP GUI ativa (Windows, `win32com`) com permissão na FBL1N e a variante configurada.

## 4. Dados de entrada

| Arquivo/Fonte | Motivo |
| --- | --- |
| Sessão SAP GUI ativa | fonte operacional (transação FBL1N) |
| config.py (`VARIANTE`, `DATA_DE`, `DATA_ATE`) | variante e período da extração |
| input/sap_fbl1n_*.parquet (`--import-parquet`) | extração já existente a consolidar sem SAP |
| input/*.xlsx corrigido (`--fix`) | planilha corrigida manualmente para append |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| `input/sap_fbl1n_<DATA_DE>_<DATA_ATE>.xlsx` | exportação do SAP (ETL_PATH = INPUT_DIR) |
| `input/sap_fbl1n_<DATA_DE>_<DATA_ATE>.parquet` | extração normalizada e tipada (zstd nível 15) |
| `input/<nome>_skipped.xlsx` | linhas ignoradas na leitura de spool textual (cabeçalho, separador, segmentos diferentes de 23) |
| input/base_pagamentos_raw.parquet | base consolidada (zstd nível 15), escrita atômica via `.tmp.parquet` + `os.replace` |

### 5.1 Mapeamento de campos e schema

| Campo SAP | Campo final | Tipo Arrow |
| --- | --- | --- |
| (gerado) | id | string (inteiro único e estável na base consolidada) |
| (gerado) | record_hash | string (SHA-256) |
| Empr | emp | `dictionary<string>` |
| Nº doc. | no_doc | string |
| Ti | tipo_doc | `dictionary<string>` |
| Data lçto. | data_lancto | date64 |
| Mont.em MI | mont_mi | float64 (valor absoluto) |
| (derivado) | natureza | `dictionary<int8>` (1 = negativo) |
| Moe | mi | `dictionary<string>` |
| Fornecedor | destino | `dictionary<string>` |
| Pré-ed | user1 | `dictionary<string>` |
| Usuári | user2 | `dictionary<string>` |
| DocCompens | doc_comp | string |
| Tp. | tp_pagto | `dictionary<string>` |
| C | camara | `dictionary<string>` |
| M | modalidade | `dictionary<string>` |
| Referência | txt_referencia | string |
| Atribuição | txt_atribuicao | string |
| Histórico Padrão | txt_hist_padrao | string |
| Estorno c/ | estorno | `dictionary<string>` |
| Razão | no_conta | `dictionary<string>` |
| Histórico | txt_hist_completo | string |
| Ref.fatura | txt_fatura | string |
| Texto cabeçalho documento | txt_cabecalho | string |

Colunas categóricas recebem strip e maiúsculas; textuais, strip. As colunas `Unnamed: 0`, `Unnamed: 5`, vazias e `nan` são removidas; coluna esperada ausente -> `ValueError`.

## 6. Funcionamento

### 6.1 Modo padrão (`python src/ingestion.py [--overwrite]`)

Oito etapas monitoradas com `tqdm` e registradas via `helpers.log_pipeline_step`:

1. **conexão sap**: obtém a sessão SAP GUI; falha -> `RuntimeError` (evento de erro registrado).
2. **abrir fbl1n**.
3. **carregar variante** (`VARIANTE`).
4. **preencher filtros** (datas `DATA_DE`/`DATA_ATE` em dd.mm.aaaa e documentos normais).
5. **executar relatório**.
6. **exportar arquivo** (XLSX em ETL_PATH).
7. **converter parquet**: lê XLSX real (assinatura ZIP) ou spool textual `|` (streaming; exige 23 segmentos por linha), normaliza e grava o parquet da extração. `mont_mi` é lido no formato BR e o sinal `-` à direita vira `natureza = 1`.
8. **consolidar base**: `_merge_into_base` usa `record_hash` = SHA-256 de `emp|no_doc|ano(data_lancto)|doc_comp`. Sem `--overwrite`, insere só hashes ausentes; com `--overwrite`, substitui os coincidentes (upsert). Base sem `record_hash` -> `KeyError`.
   O `id` da extração (provisório, de 1 a n) é reatribuído por `_assign_stable_ids`: cada linha é pareada com a base por (`record_hash`, ordem de ocorrência do hash); linhas pareadas (upsert) herdam o `id` existente e as demais recebem ids a partir de `max(id) + 1` (ou 1 sem base). Assim o `id` não colide entre extrações e junções por `id` (ex.: analyze_ia.py com RAW_PAYMENTS_PATH) continuam válidas.

Ao final imprime registros extraídos, adicionados, atualizados e duplicatas ignoradas. Arquivos residuais de spool de teste são removidos em qualquer modo (`finally`).

### 6.2 Modo `--import-parquet [--overwrite]`

Cria os mesmos diretórios do modo padrão (`ensure_project_dirs`), seleciona interativamente um `sap_fbl1n_*.parquet` de ETL_PATH, pede confirmação e consolida na base. Com `record_hash`, a tabela é convertida para `_OUTPUT_SCHEMA` por `_cast_to_output_schema` (reencoda como dicionário colunas que o Parquet devolve sem dicionário, como `natureza` em int8). Sem `record_hash`, recalcula o hash (ou normaliza o layout bruto SAP). Os ids definitivos são atribuídos por `_merge_into_base`.

### 6.3 Modo `--fix`

Seleciona um XLSX corrigido e um parquet de destino em ETL_PATH, exige 23 colunas no XLSX, pede confirmação e faz append (ids continuam do maior existente); cria o parquet se não existir.

## 7. Parâmetros relevantes

- `VARIANTE`, `DATA_DE`, `DATA_ATE` (config.py; ver doc_config_periodos.md).
- `ETL_PATH`, `RAW_PAYMENTS_PATH`, `TESTS_DIR` e demais diretórios criados por `ensure_project_dirs` (paths.py).
- Constantes: `EXPECTED_PIPE_SEGMENTS = 23`, `MAX_TRACKED_LINE_SAMPLES = 20`, esperas SAP `_SAP_SLEEP_*` (0,3 s a 5 s).

## 8. Padrão de serialização e compressão

- Parquet da extração e base consolidada: zstd nível 15 (não snappy).
- XLSX de linhas ignoradas: openpyxl via pandas.

## 9. Premissas e limitações

- A base de pagamentos grava `mont_mi` em valor absoluto; o sinal é aplicado por features.py a partir de `natureza`.
- O `id` do parquet da extração (`sap_fbl1n_*.parquet`) começa em 1 a cada extração; só o `id` da base consolidada é único e estável. O modo `--fix` numera a partir do maior `id` do parquet de destino escolhido.
- Risco conhecido de colisão de `record_hash`: a chave `emp|no_doc|ano|doc_comp` não distingue partidas distintas de um mesmo documento (ex.: linhas com mesmo documento e compensação mas `no_conta`, `mont_mi` ou `txt_*` diferentes). Na base, linhas repetidas de um mesmo hash entram juntas quando o hash é novo, mas em reimportações sem `--overwrite` são descartadas e com `--overwrite` substituem todas as linhas antigas do hash [VERIFICAR COM AUTOR: ampliar a chave exige recriar a base consolidada].
- Execução restrita a Windows com SAP GUI (import de `win32com` no topo do módulo).

## 10. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_ingestion.py | 38 | parser de spool textual, normalização e tipagem, montante e natureza, record_hash, consolidação com e sem overwrite, ids estáveis (`_assign_stable_ids`), execução principal com SAP GUI simulado, modos `--fix` e `--import-parquet` (diretórios, conversão de schema, layout bruto SAP) |
