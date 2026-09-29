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
| input/base_pagamentos_raw.parquet | base consolidada (zstd nível 15), escrita atômica via `.tmp.parquet` + `os.replace`; metadata do schema `record_hash_version` = `RECORD_HASH_VERSION` (2) |

### 5.1 Mapeamento de campos e schema

| Campo SAP | Campo final | Tipo Arrow |
| --- | --- | --- |
| (gerado) | id | string (inteiro único e estável na base consolidada) |
| (gerado) | record_hash | string (SHA-256, chave v2; ver 6.4) |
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
8. **consolidar base**: `_merge_into_base` usa `record_hash` (chave v2, ver 6.4) como chave. Sem `--overwrite`, insere só hashes ausentes; com `--overwrite`, substitui os coincidentes (upsert). Base sem a metadata `record_hash_version` igual a `RECORD_HASH_VERSION` -> `ValueError` com instrução de migração (6.5); base sem coluna `record_hash` -> `KeyError`. Toda escrita da base passa por `_write_base_atomically`, que grava a metadata de versão.
   O `id` da extração (provisório, de 1 a n) é reatribuído por `_assign_stable_ids`: cada linha é pareada com a base por (`record_hash`, ordem de ocorrência do hash); linhas pareadas (upsert) herdam o `id` existente e as demais recebem ids a partir de `max(id) + 1` (ou 1 sem base). Assim o `id` não colide entre extrações e junções por `id` (ex.: analyze_ia.py com RAW_PAYMENTS_PATH) continuam válidas.

Ao final imprime registros extraídos, adicionados, atualizados e duplicatas ignoradas. Arquivos residuais de spool de teste são removidos em qualquer modo (`finally`).

### 6.2 Modo `--import-parquet [--overwrite]`

Cria os mesmos diretórios do modo padrão (`ensure_project_dirs`), seleciona interativamente um `sap_fbl1n_*.parquet` de ETL_PATH, pede confirmação e consolida na base. O `record_hash` é sempre recalculado com a chave atual, mesmo que o parquet já traga a coluna (extrações antigas têm hash v1). Parquet já normalizado (todas as colunas finais de `COL_MAP`) passa por `_rehash_normalized_table`: descarta `id`/`record_hash`, calcula o hash convertendo para pandas só as colunas da chave, atribui ids provisórios 1..n e converte para `_OUTPUT_SCHEMA` por `_cast_to_output_schema` (reencoda como dicionário colunas que o Parquet devolve sem dicionário, como `natureza` em int8). Parquet no layout bruto SAP é normalizado por `_normalize_and_type_df`. Os ids definitivos são atribuídos por `_merge_into_base`.

### 6.3 Modo `--fix`

Seleciona um XLSX corrigido e um parquet de destino em ETL_PATH, exige 23 colunas no XLSX, pede confirmação e faz append (ids continuam do maior existente); cria o parquet se não existir.

### 6.4 Chave do `record_hash` (versão 2)

`_build_record_hash` calcula SHA-256 de `emp|no_doc|ano(data_lancto)|doc_comp|destino|no_conta|mont_mi|natureza|txt_atribuicao`, com normalização estável:

- textos e categorias com `strip`; nulo -> "";
- ano como inteiro; `data_lancto` nula -> "";
- `mont_mi` com duas casas fixas (`f"{v:.2f}"`; 100.0 e 100.00001 -> `100.00`); NaN -> "";
- `natureza` como inteiro 0/1; nulo -> "".

O hash é calculado em `_normalize_and_type_df`, portanto os `sap_fbl1n_*.parquet` do modo padrão e do `--fix` já saem com a chave v2. A v1 (`emp|no_doc|ano|doc_comp`) fazia partidas distintas de um mesmo documento colidirem.

Partidas idênticas em todos os campos da chave continuam com o mesmo hash. Nesse caso: numa base nova ou hash novo, todas as ocorrências entram (cada uma com `id` próprio); em reimportação sem `--overwrite` são todas descartadas por já existir o hash; com `--overwrite` todas as linhas antigas do hash são substituídas pelas novas e `_assign_stable_ids` pareia os `id` pela ordem de ocorrência (ocorrências excedentes recebem ids novos).

### 6.5 Migração de base gerada com a chave v1

1. Renomear (backup) ou remover `input/base_pagamentos_raw.parquet`.
2. Executar `python src/ingestion.py --import-parquet` uma vez para cada `input/sap_fbl1n_*.parquet`, selecionando um arquivo por execução (o hash é recalculado na importação).
3. Conferir o total de linhas da nova base contra a soma das extrações.

Os `id` da base recriada são renumerados a partir de 1 na ordem de importação; saídas anteriores que fazem junção por `id` com RAW_PAYMENTS_PATH devem ser regeneradas [VERIFICAR COM AUTOR].

## 7. Parâmetros relevantes

- `VARIANTE`, `DATA_DE`, `DATA_ATE` (config.py; ver doc_config_periodos.md).
- `ETL_PATH`, `RAW_PAYMENTS_PATH`, `TESTS_DIR` e demais diretórios criados por `ensure_project_dirs` (paths.py).
- Constantes: `RECORD_HASH_VERSION = 2`, `EXPECTED_PIPE_SEGMENTS = 23`, `MAX_TRACKED_LINE_SAMPLES = 20`, esperas SAP `_SAP_SLEEP_*` (0,3 s a 5 s).

## 8. Padrão de serialização e compressão

- Parquet da extração e base consolidada: zstd nível 15 (não snappy).
- XLSX de linhas ignoradas: openpyxl via pandas.

## 9. Premissas e limitações

- A base de pagamentos grava `mont_mi` em valor absoluto; o sinal é aplicado por features.py a partir de `natureza`.
- O `id` do parquet da extração (`sap_fbl1n_*.parquet`) começa em 1 a cada extração; só o `id` da base consolidada é único e estável. O modo `--fix` numera a partir do maior `id` do parquet de destino escolhido.
- Partidas idênticas em todos os campos da chave v2 compartilham o `record_hash` (comportamento em 6.4).
- Execução restrita a Windows com SAP GUI (import de `win32com` no topo do módulo).

## 10. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_ingestion.py | 44 | parser de spool textual, normalização e tipagem, montante e natureza, record_hash v2 (chave, distinção de partidas, estabilidade), metadata de versão e erro de base legada, recálculo de hash no `--import-parquet`, consolidação com e sem overwrite, ids estáveis (`_assign_stable_ids`), execução principal com SAP GUI simulado, modos `--fix` e `--import-parquet` (diretórios, conversão de schema, layout bruto SAP) |
