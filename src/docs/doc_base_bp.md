# base_bp.py

## Objetivo

Gerar a base de destinos unicos (base_bp) a partir do parquet SAP consolidado no recorte do projeto.

## Entrada

- Arquivo: `input/sap_fbl1n_{START_TRAIN}_{END_SCORE}.parquet`
- Coluna obrigatoria: `destino`

## Regras de Transformacao

1. Ler apenas a coluna `destino` para reduzir I/O e memoria.
2. Normalizar `destino`:
   - trim de espacos;
   - remover sufixo `.0` quando o valor for numerico textual.
3. Remover nulos e strings vazias.
4. Manter valores unicos de `destino`.
5. Ordenar alfabeticamente para reprodutibilidade.
6. Incluir colunas vazias para enriquecimento posterior:

- `nome` (string)
- `termo` (category)
- `cpf_cnpj` (string)

## Modo de Atualizacao SAP (`--updatesap`)

Quando executado com `--updatesap`, o script:

1. Carrega `input/processed/base_bp.parquet`.
1. Identifica destinos com falta em `nome`, `termo` e/ou `cpf_cnpj`.
1. Monta ranges numericos otimizados com distancia maxima configuravel (`--max-distance`, padrao 1000).
1. Divide ranges em batches (`--batch-size`) para consulta SAP.
1. Exporta retorno SAP em TXT tabulado por batch.
1. Ignora as 3 primeiras linhas do TXT e converte em DataFrame tipado com:

- `nome` (string)
- `nome2` (string)
- `termo` (category)
- `cpf_cnpj` (string)
- `ctpn` (int32)
- `destino` (category)

1. Faz merge por `destino` e preenche apenas campos faltantes.
1. Regrava `base_bp.parquet` com compressao snappy.

## Saida

- Arquivo: `input/processed/base_bp.parquet`
- Compressao: `snappy`
- Schema final:
  - `destino` (category/string)
  - `nome` (string)
  - `termo` (category)
  - `cpf_cnpj` (string)

## Execucao

```bash
uv run src/base_bp.py

# Atualizacao dos campos BP via SAP
uv run src/base_bp.py --updatesap
```

## Observabilidade

- Registra eventos de execucao via logger padrao do projeto.
- Emite contagem final de destinos gravados.

## Falhas Esperadas

- `FileNotFoundError` se o parquet de entrada nao existir.
- `KeyError` se a coluna `destino` estiver ausente.
