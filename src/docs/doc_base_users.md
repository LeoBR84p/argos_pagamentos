# doc_base_users.md

Última versão em: 29/09/2026

## 1. Identificação

- Arquivo: src/base_users.py
- Tipo: Pipeline de consolidação de base de usuários
- Execução: Interativa via terminal (seleção por índice único ou intervalo); manual, fora do `full` de src/run_pipeline.py
- Tempo de execução (benchmark): não identificado no pipeline_log.jsonl atual [VERIFICAR COM AUTOR]

## 2. Objetivo

Consolidar registros de usuários vindos de arquivos Excel em input/users no arquivo input/processed/base_users.parquet, com append, deduplicação integral, ordenação final e compressão snappy. A base fornece a vigência `userid -> area_depto` usada por src/features.py para derivar `area_depto` de `user2` (a base de pagamentos não traz a lotação).

Posição no pipeline:

```text
input/users/*.xls(x) -> base_users.py -> input/processed/base_users.parquet (BASE_USERS) -> features.py
```

## 3. Entradas

- Pasta: input/users (criada se não existir), arquivos listados do mais recente para o mais antigo (data de criação, depois nome)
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
- valid_until: date64 extraído do nome do arquivo no formato dd.mm.aaaa (nome sem data -> `ValueError`)
- Linhas com os 4 campos de negócio vazios são descartadas; coluna obrigatória ausente -> `ValueError`.

## 5. Saída

- Arquivo: input/processed/base_users.parquet (`paths.BASE_USERS`)
- Schema: `userid`, `area_depto`, `segmento`, `funcao` (dictionary<int32, string>) e `valid_until` (date64)
- Formato: parquet
- Compressão: snappy
- Encoding de strings: UTF-8 (nativo do Arrow para pa.string)

### 5.1 Migração automática de legado

- Se existir input/users/base_users.parquet e ainda não existir input/processed/base_users.parquet, o arquivo legado é movido automaticamente para input/processed antes do processamento.

## 6. Regras de consolidação

- Se o parquet não existir, é criado na primeira execução.
- Append lógico dos dados selecionados.
- Antes da deduplicação, `_normalize_dedup_keys` uniformiza os tipos das chaves (texto em `string`; `valid_until` em datetime normalizado à meia-noite), pois a base relida do parquet traz `valid_until` como data (date64) e a planilha nova como Timestamp; sem isso, reimportar a mesma planilha duplicava linhas.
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
- Remove duplicidades integrais por todos os campos (após a mesma uniformização de tipos das chaves).
- Em seguida, remove versões históricas onde os campos de negócio são idênticos.
- Chave de squash: userid, area_depto, segmento, funcao.
- Para cada chave, mantém apenas a linha com valid_until mais recente.

### 6.3 Consumo em features.py

Para cada lançamento, `area_depto` é a da primeira vigência do `user2` com `valid_until >= data_lancto` (merge_asof forward); sem vigência posterior, usa a última anterior (backward); nulo/vazio vira `AUTO`. Detalhes em doc_features.md.

## 7. Observabilidade

Cada etapa registra print e log_execution_event em pipeline_log.jsonl (6 etapas no modo normal; 3 no modo `--squash`: carregar base, eliminar duplicidades e squash, gravar base limpa), com:

- preparação de diretórios e migração do legado
- listagem de arquivos
- seleção de arquivo
- leitura e transformação
- consolidação e deduplicação
- gravação do parquet

## 8. Testes relacionados

- tests/test_base_users.py (22 testes)
  - extração de data do nome do arquivo
  - truncamento de área/departamento
  - transformação de Excel
  - deduplicação e ordenação (inclusive contra a base relida do parquet)
  - schema de escrita parquet
