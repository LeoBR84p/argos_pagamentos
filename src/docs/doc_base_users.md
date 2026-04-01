# doc_base_users.md

Última versão em: 31/03/2026

## 1. Identificação

- Arquivo: src/base_users.py
- Tipo: Pipeline de consolidação de base de usuários
- Execução: Interativa via terminal (seleção por índice único ou intervalo)

## 2. Objetivo

Consolidar registros de usuários vindos de arquivos Excel em input/users no arquivo input/processed/base_users.parquet, com append, deduplicação integral, ordenação final e compressão snappy.

## 3. Entradas

- Pasta: input/users
- Arquivos aceitos: .xls e .xlsx
- Colunas obrigatórias no Excel:
  - User ID
  - Lotação Completa
  - Segmento
  - Função Operacional

## 4. Regras de transformação

- userid: mapeado de User ID (category)
- area_depto: mapeado de Lotação Completa (category)
  - Se houver duas barras '/', mantém apenas até a segunda seção.
  - Exemplo: DIR/DEP/AREA -> DIR/DEP
  - Sem barra ou com uma barra: mantém valor completo.
- segmento: mapeado de Segmento (category)
- funcao: mapeado de Função Operacional (category)
- valid_until: date64 extraído do nome do arquivo no formato dd.mm.aaaa

## 5. Saída

- Arquivo: input/processed/base_users.parquet
- Formato: parquet
- Compressão: snappy
- Encoding de strings: UTF-8 (nativo do Arrow para pa.string)

### 5.1 Migração automática de legado

- Se existir input/users/base_users.parquet e ainda não existir input/processed/base_users.parquet, o arquivo legado é movido automaticamente para input/processed antes do processamento.

## 6. Regras de consolidação

- Se o parquet não existir, é criado na primeira execução.
- Append lógico dos dados selecionados.
- Remoção de duplicidade integral por todos os campos da base:
  - userid, area_depto, segmento, funcao, valid_until
- Ordenação final crescente por:
  - valid_until, area_depto, segmento, funcao, userid

### 6.1 Seleção por índice/intervalo

- Índice único: exemplo `3`
- Intervalo inclusivo: exemplo `1 - 20`

### 6.2 Modo --squash

- Quando acionado, não há seleção por índice e não ocorre append de novos arquivos.
- O processamento atua apenas sobre a base existente (input/processed/base_users.parquet).
- Remove duplicidades integrais por todos os campos.
- Em seguida, remove versões históricas onde os campos de negócio são idênticos.
- Chave de squash: userid, area_depto, segmento, funcao.
- Para cada chave, mantém apenas a linha com valid_until mais recente.

## 7. Observabilidade

Cada etapa registra print e log_execution_event em pipeline_log.jsonl, com:

- listagem de arquivos
- seleção de arquivo
- leitura e transformação
- consolidação e deduplicação
- gravação do parquet

## 8. Testes relacionados

- tests/test_base_users.py
  - extração de data do nome do arquivo
  - truncamento de área/departamento
  - transformação de Excel
  - deduplicação e ordenação
  - schema de escrita parquet
