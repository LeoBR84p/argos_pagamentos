# doc_ingestion.md

Última versão em: 31/03/2026

## 1. Identificação

- **Arquivo:** src/ingestion.py
- **Tipo:** Pipeline ETL de extração SAP (FBL1N)
- **Tempo de execução (benchmark):** Dependente da latência da sessão SAP GUI e do volume retornado no período

## 2. Objetivo

Automatizar a extração do relatório FBL1N via SAP GUI Scripting, exportar o resultado em planilha XLSX e converter para parquet tipado com schema padronizado para ingestão no pipeline analítico.

## 3. Posição no pipeline completo

ingestion.py -> features.py -> models/_*.py -> outcome_reader.py/probability.py/analyze_ia.py

Dependências anteriores: sessão SAP GUI ativa com permissões para executar FBL1N e variante configurada.

## 4. Dados de entrada

| Arquivo/Fonte | Motivo |
| --- | --- |
| Sessão SAP GUI ativa | Fonte operacional para execução da transação FBL1N |
| config.py (VARIANTE, DATA_DE, DATA_ATE) | Parametrização da variante e janela temporal |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/sap_fbl1n_<DATA_DE>_<DATA_ATE>.xlsx | Exportação em planilha gerada pela funcionalidade de exportação do SAP |
| input/sap_fbl1n_<DATA_DE>_<DATA_ATE>.parquet | Base normalizada, renomeada e tipada (categorias, strings, float64 e date64) |

### 5.1 Mapeamento de campos (origem para destino no parquet)

| Campo original (SAP/TXT) | Campo final (parquet) | Doctype final |
| --- | --- | --- |
| Empr | emp | category |
| Nº doc. | no_doc | string |
| Ti | tipo_doc | category |
| Data lçto. | data_lancto | date64 |
| Mont.em MI | mont_mi | float64 |
| Moe | mi | category |
| Fornecedor | destino | category |
| Pré-ed | user1 | category |
| Usuári | user2 | category |
| DocCompens | doc_comp | string |
| Tp. | tp_pagto | category |
| C | camara | category |
| M | modalidade | category |
| Referência | txt_referencia | string |
| Atribuição | txt_atribuicao | string |
| Histórico Padrão | txt_hist_padrao | string |
| Estorno c/ | estorno | category |
| Razão | no_conta | category |
| Histórico | txt_hist_completo | string |
| Ref.fatura | txt_fatura | string |
| Texto cabeçalho documento | txt_cabecalho | string |

Observação: as colunas Unnamed: 0 e Unnamed: 5 são removidas antes da gravação do parquet.

## 6. Funcionamento

1. Converte DATA_DE e DATA_ATE (ISO) para formato SAP DD.MM.AAAA.
2. Conecta na sessão SAP GUI ativa e abre a transação FBL1N.
3. Carrega a VARIANTE definida em config.py.
4. Preenche filtros de período e flags da tela.
5. Executa o relatório (F8).
6. Exporta para XLSX (modo planilha).
7. Lê o arquivo exportado (xlsx real ou spool textual), valida estrutura e contabiliza linhas ignoradas.
8. Renomeia colunas para o padrão do projeto, aplica casting por tipo e converte data_lancto para date64.
9. Persiste parquet com compressão snappy e schema Arrow explícito.
10. Registra eventos por etapa no pipeline_log.jsonl e imprime resumo final.

## 7. Parâmetros relevantes

- VARIANTE (config.py): variante carregada na tela FBL1N.
- DATA_DE, DATA_ATE (config.py): janela temporal da extração.
- ETL_PATH (paths.py): diretório base de saída para xlsx e parquet.

## 8. Padrão de serialização e compressão

- Parquet: compressão snappy.
- CSV: não aplicável neste script.
- joblib: não aplicável neste script.

## 9. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_ingestion.py | Parser de spool textual, normalização e tipagem, execução principal com mocks de SAP GUI e modo --fix |

