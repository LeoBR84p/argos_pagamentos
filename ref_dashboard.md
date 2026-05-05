# Plano de Migração — Novo Dashboard (NiceGUI)

> Documento vivo — atualizado por acréscimo a cada sessão de planejamento.
> Criado em: 2026-05-04 | Não editar retroativamente — apenas acrescentar.

---

## SESSÃO 2026-05-04 — Levantamento de requisitos e decisões de arquitetura

### Contexto

Migração do dashboard atual (Streamlit, `dashboard.py`) para NiceGUI, com substituição
simultânea do backend Parquet/DuckDB por PostgreSQL Portátil. O Streamlit permanece em
produção durante a migração; os dois sistemas rodam em paralelo até o cutover final.

---

### 1. Decisões de Stack

| Componente | Tecnologia | Motivo |
| --- | --- | --- |
| UI Framework | **NiceGUI** (FastAPI + Vue.js + Socket.IO) | WebSocket real, `ui.right_drawer()` nativo, async nativo |
| Banco principal | **PostgreSQL Portátil** (Windows, binários sem instalador) | Substitui Parquet+DuckDB; ACID, LISTEN/NOTIFY, concurrent writes |
| ORM / Async | SQLAlchemy 2.x + asyncpg | Ecosistema Python padrão; compatível com NiceGUI async |
| Migrações de schema | **Alembic** | Autogenerate, versionado em git, suporte asyncio |
| Pool de conexões | min=5 / max=20 | Suporta até 10 workers simultâneos com headroom |
| Notificações real-time | **LISTEN/NOTIFY** PostgreSQL → asyncpg → WebSocket | <100ms latência; trigger na tabela `jobs` |
| Markdowns em disco | Arquivos SHA256 em `data/markdowns/<2chars>/<sha256>.md` | Blobs grandes fora do PG; subdir por prefixo evita dir com muitos arquivos |
| Migrações schema | Alembic + SQLAlchemy (asyncpg) | Padrão Python; autogenerate; versionado em git |
| Grafo de relacionamentos | Cytoscape.js via componente NiceGUI custom | A confirmar — ver questão aberta Q-GRAFO |
| Dashboard legado | Streamlit permanece em Parquet até cutover | Zero risco de perda de dados durante transição |

---

### 2. Layout e Navegação

#### 2.1 Estrutura geral de telas

```text
┌──────┬─────────────────────────────────────────────────┬───────────┐
│      │  TOP BAR: indicadores da página + sino + toggle  │           │
│  SB  ├─────────────────────────────────────────────────│  PAINEL   │
│  L   │                                                  │  JOBS     │
│  E   │           CONTEÚDO PRINCIPAL                    │  (retrat) │
│  F   │     (tabs por etapa quando NI ou NE)            │           │
│  T   │                                                  │           │
└──────┴─────────────────────────────────────────────────┴───────────┘
```

#### 2.2 Sidebar esquerda — ícones retrátil (ordem top→bottom)

| Pos | Ícone | Destino |
| --- | --- | --- |
| 1 | 🏠 Home | Visão Geral (fluxos paralelos NI + NE) |
| 2 | 📋 Norma Interna | Overview com tabs NI1–NI6 |
| 3 | 🌐 Norma Externa | Overview com tabs NE1–NE6 |
| 4 | 🌳 Relacionamentos | Editor visual de árvore de normas |
| 5 | 📊 Registros | Visualização de Registros + Auditoria |
| 6 | ⚙️ Jobs | Página de monitoramento de jobs |

Badge no ícone de Jobs: tri-cor

- 🟢 Verde: jobs concluídos (não limpos)
- 🟡 Amarelo: jobs em andamento
- 🔴 Vermelho: jobs com falha

#### 2.3 Painel direito de Jobs (retrátil)

- **Abre automaticamente** quando um job é disparado
- Botão de ocultar/recolher disponível
- Cada card exibe: tipo do job + norma + barra de progresso (%)
- Cores dos cards: verde=concluído, amarelo=em andamento, vermelho=falha
- Clicar no card → navega para página Jobs (detalhe do job)
- Botão **"Clear finished"**: remove concluídos e falhas da lista
- Botão **"Cancelar"** no card: SIGTERM direto no PID (sem confirmação)

#### 2.4 Barra superior (persistente em todas as páginas)

- Indicadores de status da página atual (contadores próprios — não globais)
- Sino 🔔 com badge: notificações de falhas e conclusões de jobs
- "Atualizado há Xs" + botão "Atualizar Agora"
- Toggle 🌙/☀️ dark/light (dark por default; preferência salva na sessão)

#### 2.5 Comportamento dos filtros

- Cards de etapa (ex.: NI3: 64%) são **clicáveis** → navegam para lista filtrada
- Filtro **não persiste** entre navegações (reseta ao mudar de página)
- Contadores: apenas da fila própria da página (NI mostra só NI, NE mostra só NE)

---

### 3. Funcionalidades por Página

#### 3.1 Home — Visão Geral

- Dois blocos lado a lado: NORMAS INTERNAS (NI1–NI6) e NORMAS EXTERNAS (NE1–NE6)
- Card por etapa: nome, count de normas, barra de progresso
- Clique no card → lista filtrada por etapa

#### 3.2 Norma Interna / Norma Externa

- Overview com tabs: NI1–NI6 / NE1–NE6
- Cada tab: listagem das normas naquela etapa
- **Opção A confirmada**: cada tab NI/NE tem botão "Executar lote" embutido na mesma tela da listagem (seleção de normas + botão de ação na mesma view)

Colunas da tabela de listagem:

- **Norma Externa**: id | emissor | tipo | número | ano | título | link
- **Norma Interna**: id | gestor (area_depto quando existir; area quando não) | tipo | número | ano | título | link docspider
- Largura de colunas **ajustável** pelo usuário

#### 3.3 Visualização de Registros

Listagem central com filtro avançado e busca por norma.

**Painel lateral esquerdo do registro** (histórico completo):

- Timeline desde a ingestão: qual etapa, quando, por qual worker/batch

**Edição atômica de campo** (ao clicar no campo):

- Histórico de alterações do campo específico
- Validação antes de salvar
- Salvo com registro em tabela de auditoria (`_auditoria`)

**Botões contextuais por registro**:

- Exibir markdown atual
- Comparar com qualquer versão anterior (diff visual)
- Inserir markdown (quando campo vazio)
- Alterar link da norma
- Processar link (quando novo link inserido — dispara NE2)
- Associar arquivo PDF
- Processar PDF (quando novo PDF associado — dispara NE3)
- Vincular norma-norma (NI↔NE ou NI↔NI; bidirecional; persistido em `relacoes_normativas`)

**Visualização de segmentos**:

- Markdown exibido por artigo / item / alínea / parágrafo demarcados
- Por segmento: marcar como revogado ou alterado
- Vincular segmento de uma norma a segmento de outra (bidirecional; `relacoes_atomicas`)

**Auditoria do campo** (painel dentro da mesma página, não painel direito):

- Mostra log completo de alterações do item de registro selecionado
- Ao focar num campo específico, mostra histórico só daquele campo

#### 3.4 Editor de Relacionamentos (Árvore)

Nova funcionalidade — não existe no Streamlit atual.

Três abas:

1. **Árvore de Normas**: grafo interativo NI↔NE
2. **Árvore de Palavras-chave**: taxonomia hierárquica associada às normas
3. **Regras e Configurações**: parâmetros de relacionamento

Layout da aba "Árvore de Normas":

- Painel esquerdo: lista de fontes NI e NE (drag para área central)
- Área central: grafo com nós draggable; arestas tipadas com legenda
- Painel direito central: árvore de palavras-chave
- Painel direito: propriedades do nó selecionado + normas associadas + estatísticas

Tipos de relação no grafo: `Fundamenta | Regulamenta | Implementa | Relacionada | Depende de`

Persistência: relacionamentos criados aqui gravam em `relacoes_normativas` e,
quando segmento-a-segmento, em `relacoes_atomicas`. Sempre bidirecionais.

**Biblioteca confirmada: Cytoscape.js** via wrapper NiceGUI custom (~50 linhas).
Plugins necessários: `cytoscape-edgehandles` (criar arestas por arrastar) + `cytoscape-cxtmenu` (menu de contexto no nó).
Integração: `ui.element('div')` como container + `ui.run_javascript()` para comandos Python→JS + callbacks JS→Python via `app.storage`.

#### 3.5 Jobs em Andamento (página dedicada)

- Header com métricas: jobs em andamento | concluídos hoje | falhas hoje | fila de espera | tempo médio
- Filtros: Status | Fluxo/Origem | Período (date range)
- Tabela de jobs ativos: job | tipo | fluxo/origem | etapa atual | progresso | tempo decorrido | início | disparado por | status
- Botão **"Cancelar"** por linha (direto, sem confirmação)
- **Log de execução ao vivo** (WebSocket) ao lado da tabela:
  - Filtro: INFO / WARN / ERROR
  - Exibição estática (usuário rola livremente)
  - Busca no log
- Seção **"Execuções Anteriores"**:
  - Default: últimos 10 registros
  - Paginação: 10 / 50 / 100
  - Filtro por data (date range picker)
  - Colunas: job | fluxo/origem | início | fim | duração | resultado | disparado por | tentativas | ações (Detalhes)
- Jobs com erro: ficam na lista até "Clear finished"
- Sem retry automático: falha = marcar como falha; reprocessamento é manual

---

### 4. Schema PostgreSQL

#### 4.1 Tabela central `jobs`

```sql
CREATE TABLE jobs (
    job_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    batch_id      TEXT UNIQUE,
    tipo          TEXT NOT NULL,          -- 'NE2', 'NI3', 'NE4', etc.
    comando       TEXT NOT NULL,
    status        TEXT NOT NULL
                  CHECK (status IN ('queued','running','completed','failed')),
    pid           INTEGER,
    progresso     FLOAT DEFAULT 0,
    log_path      TEXT,                   -- path do arquivo de log em disco
    disparado_por TEXT DEFAULT 'sistema',
    iniciado_em   TIMESTAMPTZ,
    concluido_em  TIMESTAMPTZ,
    criado_em     TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX idx_jobs_status ON jobs(status);
CREATE INDEX idx_jobs_criado_em ON jobs(criado_em DESC);

-- Trigger LISTEN/NOTIFY para atualizações em tempo real
CREATE OR REPLACE FUNCTION notify_job_update() RETURNS trigger AS $$
BEGIN
    PERFORM pg_notify('job_updates', row_to_json(NEW)::text);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_job_update
AFTER INSERT OR UPDATE ON jobs
FOR EACH ROW EXECUTE FUNCTION notify_job_update();
```

#### 4.2 Tabelas do histórico (Base B) — 10 tabelas

Migrar de Parquet append-only para PostgreSQL com UPDATE/DELETE reais.
Tabela de auditoria separada por tabela principal (trigger BEFORE UPDATE/DELETE).

Colunas JSON → **JSONB** com índice GIN:

- `resumo_payload` (eventos_etapa)
- `resultados_json` (interacoes_brave)
- `grupos` (regex_matches)
- `artigos_afetados` (relacoes_normativas)
- `payload_antes`, `payload_depois` (acoes_manuais)
- `metadados_extra` (normas_internas, normas_externas)

`batch_id` nas 10 tabelas: FK lógica para `jobs.batch_id`
(sem constraint forçada — workers inserem antes do job ser registrado).

#### 4.3 Markdowns em disco (fora do PostgreSQL)

- `markdowns_intermediarios.conteudo` → **removido da tabela PG**
- Substituído por `conteudo_path TEXT` (path relativo ao arquivo SHA256)
- Flag `validado BOOLEAN DEFAULT false`
- **Regra inviolável**: nunca deletar arquivo com `validado = true`
- Caminho: `data/markdowns/<sha256[:2]>/<sha256>.md`

#### 4.4 Auditoria de campos

```sql
-- Padrão por tabela (exemplo para normas_externas)
CREATE TABLE normas_externas_auditoria (
    auditoria_id  UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    norma_id      TEXT NOT NULL,
    campo         TEXT NOT NULL,
    valor_antes   TEXT,
    valor_depois  TEXT,
    alterado_por  TEXT DEFAULT 'sistema',
    alterado_em   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_ne_auditoria_norma ON normas_externas_auditoria(norma_id, alterado_em DESC);
```

Trigger `BEFORE UPDATE` nas tabelas principais popula a tabela `_auditoria` correspondente.

#### 4.5 Base A — normas_externas versionada

- Tabela principal: `ON CONFLICT (norma_id) DO UPDATE` (last-wins)
- Trigger `BEFORE UPDATE` insere snapshot em `normas_externas_versoes`
- `norma_id_anterior` preservado para linhagem de stubs (como hoje)

#### 4.6 Campos vazios — auditoria e estratégia de backfill

| Campo | Tabela | Estratégia |
| --- | --- | --- |
| `data_publicacao` | normas_externas | Regex no link (data na URL) + LLM do 1º parágrafo do markdown |
| `data_vigencia` | normas_externas | LLM extraction com prompt dedicado do markdown_raw |
| `emissor` | normas_externas | Parse do `chave_canonica_id` (ex: `IN.SGD.94.2022` → SGD) |
| `area_depto` | normas_internas | Base não disponível localmente — planejar após acesso |

Backfill registrado em `eventos_etapa` com `sub_etapa='BACKFILL_<CAMPO>'`.
Backfill LLM usa carrossel de modelos NE4 (já autorizado em CLAUDE.md).

#### 4.7 Backup

- `pg_dump` diário via cron (retenção 30 dias)
- `pg_basebackup` semanal
- Parquet original mantido como arquivo frio (cold archive) após migração

---

### 5. Migração de Dados (Plano de Execução)

#### Pré-condições

- [ ] PostgreSQL Portátil instalado e `pg_ctl start` funcional
- [ ] Schema criado via Alembic (`alembic upgrade head`)
- [ ] `.env` com `DATABASE_URL=postgresql+asyncpg://...` configurado

#### Fase 0 — Migração one-shot (script dedicado)

```code
uv run python -m src.cli.migrar_para_postgresql --all
```

Ordem de execução do script:

1. Exportar todos os markdowns com `validado=true` para `data/markdowns/`
2. Migrar `normas_externas` (Base A) → tabela PG com UPSERT
3. Migrar `normas_internas` (quando base estiver acessível)
4. Migrar 10 tabelas do histórico (Base B) Parquet → PG
5. Validar contagem de registros por tabela (Parquet vs PG)
6. Validar que zero markdowns validados foram perdidos
7. Marcar migração como concluída em tabela `_migracoes`

Streamlit continua lendo Parquet durante e após esta fase (sem risco).

#### Fases de desenvolvimento NiceGUI

| Fase | Escopo | Dependência |
| --- | --- | --- |
| **F1 — Esqueleto** | Layout base, sidebar, painel jobs, toggle dark/light, LISTEN/NOTIFY | PostgreSQL pronto |
| **F2 — Jobs** | Página Jobs completa, WebSocket log, execuções anteriores | F1 |
| **F3 — Conteúdo** | Home overview, NE tabs NE1–NE6, NI tabs NI1–NI6 | F1 |
| **F4 — Registros** | Visualização de Registros + edição atômica + auditoria de campo | F3 |
| **F5 — Relacionamentos** | Editor de árvore de grafos (Cytoscape.js) | F4 |
| **F6 — Features avançadas** | Comparador de markdown, vinculação segmento-a-segmento | F4 |
| **F7 — Cutover** | Testes lado a lado, deprecar Streamlit, remover Parquet do código prod | F1–F6 |

---

### 6. Questões em Aberto

| ID | Questão | Impacta |
| --- | --- | --- |
| **Q6** | ~~Tabs NI/NE: botão "Executar lote" embutido na listagem (Opção A) ou em área separada (Opção B)?~~ → **RESOLVIDO**: Opção A — botão embutido na tab | F3 |
| **Q-GRAFO** | ~~Confirmar biblioteca de grafo~~ → **RESOLVIDO**: Cytoscape.js + plugins edgehandles + cxtmenu | F5 |
| **Q-NI-DB** | Base normas_internas não está disponível localmente — avisar antes de inspecionar schema | F3, F4, Fase 0 |

---

### 7. Configuração PostgreSQL Portátil (Windows)

PostgreSQL Portátil: binários sem instalador, rodando via `pg_ctl.exe`.
Conexão local: `localhost:5432` (porta padrão, configurável).

Estrutura de diretórios sugerida:

```text
norma-ai/
├── pgsql/               # binários PostgreSQL Portátil
│   ├── bin/
│   └── lib/
├── pgdata/              # PGDATA (cluster de dados)
└── .env                 # DATABASE_URL + credenciais
```

Comandos de operação:

```powershell
# Inicializar cluster (apenas uma vez)
.\pgsql\bin\initdb.exe -D .\pgdata -E UTF8 --locale=C

# Iniciar
.\pgsql\bin\pg_ctl.exe -D .\pgdata start

# Parar
.\pgsql\bin\pg_ctl.exe -D .\pgdata stop
```

---

<!-- fim sessão 2026-05-04 -->

---

## SESSÃO 2026-05-04 (continuação) — Schema de normas e segmentos

### Decisões das Q1–Q10 (schema de normas)

| Q | Decisão |
| --- | --- |
| Q1 | Manter `norma_id` atual em ambos os tipos. NI ganha geração SHA256-like para novos registros. **UUID próprio por segmento** (artigo/alínea/item/§) na tabela `segmentos`. |
| Q2 | NI ganha `etapas_pipeline JSONB` NI1–NI6 idêntico ao NE. |
| Q3 | Sem campo de revogação hoje. Criar `data_revogacao DATE` (trigger AFTER UPDATE quando status→revogado). Separar de `vigencia_fim` (expiração planejada). |
| Q4 | `numero` e `ano` extraídos do `titulo` via helper `chave_canonica.py` (lógica já existe). |
| Q5 | Status por tipo sem mistura. Solução: CHECK constraint cruzado com `tipo_base` em tabela unificada. |
| Q6 | Configs são caches. Classificação NI-only / NE-only / compartilhado — refinamento em sessão futura. |
| Q7 | Única tabela `segmentos` com `tipo_base` marker. |
| Q8 | **Tabela única `normas`** (Opção C) resolve FK das 10 tabelas de histórico. `(norma_id, tipo_base)` como chave composta evita colisão sem renomear IDs. |
| Q9 | Unificar `aderencia_pre/pos` (NI) + `relevancia_norma` (NE) em **`qualidade_markdown JSONB`**. |
| Q10 | Única tabela `normas_versoes` com `tipo_base` (consequência da tabela unificada). |

---

### Schema final — tabela `normas` (unificada NI + NE)

```sql
CREATE TABLE normas (
    -- Identidade (PK composta elimina colisão sem renomear IDs existentes)
    norma_id        TEXT NOT NULL,
    tipo_base       TEXT NOT NULL CHECK (tipo_base IN ('interna','externa')),
    PRIMARY KEY (norma_id, tipo_base),

    -- Campos comuns normalizados
    titulo          TEXT,
    tipo_documento  TEXT,      -- tipo_documento (NI) / tipo_canonico (NE)
    numero          TEXT,      -- extraído do título (NI) / numero_canonico (NE)
    ano             INTEGER,   -- extraído do título (NI) / ano_canonico (NE)
    status          TEXT NOT NULL,
    data_publicacao DATE,
    vigencia_inicio DATE,
    vigencia_fim    DATE,      -- data_validade (NI) / vigencia_fim (NE)
    data_revogacao  DATE,      -- setada por trigger quando status→revogado/revogada

    -- Pipeline unificado (NI1-NI6 ou NE1-NE6)
    etapas_pipeline JSONB NOT NULL DEFAULT '{}',

    -- Markdown em disco
    markdown_path       TEXT,          -- data/markdowns/<2chars>/<sha256>.md
    markdown_validado   BOOLEAN NOT NULL DEFAULT false,
    hash_conteudo       TEXT,
    char_count          INTEGER,
    token_count         INTEGER,

    -- Qualidade (unifica aderencia_pre/pos de NI + relevancia_norma de NE)
    -- NI: {"aderencia_pre": 0.82, "aderencia_pos": 0.95}
    -- NE: {"nivel": "alta", "justificativa": "...", "origem": "llm", "flag_revisao_humana": false}
    qualidade_markdown  JSONB,

    -- Operacional
    flag_revisao_humana BOOLEAN NOT NULL DEFAULT false,
    erro_processamento  TEXT,
    versao_pipeline     TEXT NOT NULL,
    metadados_extra     JSONB NOT NULL DEFAULT '{}',
    criado_em           TIMESTAMPTZ NOT NULL DEFAULT now(),
    atualizado_em       TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- NI-específico (NULL quando tipo_base='externa')
    area_gestora         TEXT,
    unidade_gestora      TEXT,
    link_docspider       TEXT,
    link_unico_docspider TEXT,

    -- NE-específico (NULL quando tipo_base='interna')
    norma_id_anterior         TEXT,
    emissor                   TEXT,
    emissor_canonico          TEXT,
    chave_canonica_id         TEXT,
    assunto                   TEXT,
    url                       TEXT,
    hash_url                  TEXT,
    origem_ingestao           TEXT DEFAULT 'regtech',
    data_consulta_web         TIMESTAMPTZ,
    hash_arquivo_web          TEXT,
    formato_arquivo_web       TEXT,
    caminho_arquivo_local     TEXT,
    hash_conteudo_consolidado TEXT,

    -- Constraint de status por tipo (não permite mistura)
    CONSTRAINT chk_status_por_tipo CHECK (
        (tipo_base = 'interna' AND status IN (
            'vigente','vigencia_futura','expirado','obsoleto','revogado','erro_processamento'
        )) OR
        (tipo_base = 'externa' AND status IN (
            'pendente_coleta','coletado','markdown_extraido','segmentado',
            'vigente','vigencia_futura','revogada','erro_coleta','erro_markdown',
            'erro_processamento','pdf_sem_ocr','markdown_revisado_ne','revisao_humana_ne'
        ))
    )
);

-- Índices
CREATE INDEX idx_normas_tipo     ON normas(tipo_base);
CREATE INDEX idx_normas_status   ON normas(status);
CREATE INDEX idx_normas_emissor  ON normas(emissor_canonico) WHERE tipo_base='externa';
CREATE INDEX idx_normas_area     ON normas(area_gestora)     WHERE tipo_base='interna';
CREATE INDEX idx_normas_chave    ON normas(chave_canonica_id) WHERE chave_canonica_id IS NOT NULL;
CREATE INDEX idx_normas_extra    ON normas USING GIN (metadados_extra);
CREATE INDEX idx_normas_pipeline ON normas USING GIN (etapas_pipeline);

-- Trigger: preencher data_revogacao + atualizado_em automaticamente
CREATE OR REPLACE FUNCTION trg_normas_revogacao() RETURNS trigger AS $$
BEGIN
    IF NEW.status IN ('revogado','revogada') AND OLD.status NOT IN ('revogado','revogada') THEN
        NEW.data_revogacao = now();
    END IF;
    NEW.atualizado_em = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_normas_before_update
BEFORE UPDATE ON normas
FOR EACH ROW EXECUTE FUNCTION trg_normas_revogacao();
```

---

### Schema — `normas_versoes` (histórico de alterações)

```sql
CREATE TABLE normas_versoes (
    versao_id      UUID        DEFAULT gen_random_uuid() PRIMARY KEY,
    norma_id       TEXT        NOT NULL,
    tipo_base      TEXT        NOT NULL,
    campo_alterado TEXT,                -- campo específico alterado
    valor_antes    TEXT,                -- valor serializado antes
    valor_depois   TEXT,                -- valor serializado depois
    snapshot       JSONB,               -- snapshot completo do registro (sob demanda)
    alterado_por   TEXT        NOT NULL DEFAULT 'sistema',
    alterado_em    TIMESTAMPTZ NOT NULL DEFAULT now(),
    motivo         TEXT                 -- 'pipeline' | 'manual' | 'backfill'
);
CREATE INDEX idx_nv_norma ON normas_versoes(norma_id, alterado_em DESC);
```

Trigger `AFTER UPDATE ON normas` popula automaticamente.

---

### Schema — `segmentos` (UUID por elemento, NI + NE unificado)

Decisão fundamental: cada artigo/parágrafo/alínea/item/inciso recebe um **UUID estável** como PK,
independente de reprocessamento. O `segmento_id` (path canônico como `art.5.par.2.alinea.b`) é
legível mas pode mudar; o `segmento_uuid` nunca muda.

```sql
CREATE TABLE segmentos (
    segmento_uuid  UUID    DEFAULT gen_random_uuid() PRIMARY KEY,

    -- Referência à norma (FK composta espelha PK de normas)
    norma_id       TEXT    NOT NULL,
    tipo_base      TEXT    NOT NULL,
    FOREIGN KEY (norma_id, tipo_base) REFERENCES normas(norma_id, tipo_base),

    -- Identificação canônica (path legível)
    segmento_id    TEXT    NOT NULL,  -- ex: "art.5.par.2.alinea.b"

    -- Hierarquia
    tipo_segmento  TEXT    NOT NULL
                   CHECK (tipo_segmento IN ('artigo','paragrafo','alinea','item','inciso','cabecalho','preambulo')),
    nivel          INTEGER NOT NULL,
    numero         TEXT,
    pai_uuid       UUID    REFERENCES segmentos(segmento_uuid),

    -- Conteúdo
    texto          TEXT    NOT NULL,
    hash_texto     TEXT    NOT NULL,

    -- Estado
    status         TEXT    NOT NULL DEFAULT 'vigente'
                   CHECK (status IN ('vigente','revogado','alterado','suspenso')),
    versao_n       INTEGER NOT NULL DEFAULT 1,

    criado_em      TIMESTAMPTZ NOT NULL DEFAULT now(),
    atualizado_em  TIMESTAMPTZ NOT NULL DEFAULT now(),

    UNIQUE (norma_id, tipo_base, segmento_id, versao_n)
);

CREATE INDEX idx_seg_norma  ON segmentos(norma_id, tipo_base);
CREATE INDEX idx_seg_tipo   ON segmentos(tipo_segmento);
CREATE INDEX idx_seg_status ON segmentos(status);
CREATE INDEX idx_seg_pai    ON segmentos(pai_uuid);
```

---

### View unificada para o dashboard

```sql
CREATE VIEW v_normas AS
SELECT
    norma_id, tipo_base, titulo,
    tipo_documento AS tipo, numero, ano,
    CASE WHEN tipo_base = 'interna'
         THEN COALESCE(unidade_gestora, area_gestora)
         ELSE emissor_canonico END AS gestor,
    CASE WHEN tipo_base = 'interna' THEN area_gestora ELSE NULL END AS area,
    CASE WHEN tipo_base = 'interna' THEN link_docspider ELSE url END AS link,
    status, data_publicacao, vigencia_fim, data_revogacao,
    etapas_pipeline, markdown_path, markdown_validado,
    flag_revisao_humana, qualidade_markdown,
    criado_em, atualizado_em
FROM normas;
```

---

### Pendências desta sessão para Fase 0

- [ ] Verificar se algum `norma_id` de NI colide com `norma_id` de NE antes da migração (`SELECT COUNT(*) FROM normas_internas_parquet ni JOIN normas_externas_parquet ne ON ni.norma_id = ne.norma_id`)
- [ ] Criar script `migrar_para_postgresql.py` com ordem: normas → normas_versoes (vazio) → segmentos → 10 tabelas histórico → jobs
- [ ] Classificar arquivos de config: NI-only / NE-only / compartilhado
- [ ] Criar Alembic migration inicial com todos os schemas acima
- [ ] Validar extração de `numero` e `ano` do `titulo` de NI via `chave_canonica.py`

<!-- fim sessão 2026-05-04 continuação -->

---

## SESSÃO 2026-05-04 (Fase 0) — Setup PostgreSQL Portátil

### O que foi feito

| Artefato | Descrição |
| --- | --- |
| `.gitignore` | Adicionado `pgsql/` e `pgdata/` (binários e dados nunca versionados) |
| `scripts/pg_init.ps1` | Setup completo: initdb → configura → inicia → cria DB/user |
| `scripts/pg_start.ps1` | Inicia o servidor (uso diário) |
| `scripts/pg_stop.ps1` | Para o servidor (fast shutdown) |
| `scripts/pg_status.ps1` | Status e conexões ativas |
| `alembic/` | Estrutura Alembic inicializada (`alembic init`) |
| `alembic/env.py` | Configurado para ler `DATABASE_URL_SYNC` do `.env`; suporte a auto-derivação de asyncpg→psycopg2 |
| `alembic.ini` | `sqlalchemy.url` removido (lido do `.env`); `file_template` com timestamp |
| `.env` | Adicionado `DATABASE_URL` (asyncpg) e `DATABASE_URL_SYNC` (psycopg2) |
| `pyproject.toml` | Adicionado: `asyncpg`, `sqlalchemy[asyncio]>=2.0`, `alembic`, `psycopg2-binary` |

### Configurações do cluster

```text
Host:     127.0.0.1:5432
Database: norma_ai
User:     norma_ai
Password: norma_ai_dev
Encoding: UTF8
Locale:   C (performance, sem colação PT)
max_connections: 30 (pool 5-20 + overhead)
shared_buffers:  128MB
timezone:        America/Sao_Paulo
```

### Binários instalados

PostgreSQL 18.3 Windows x86-64 extraído em `.\pgsql\`. Setup executado com sucesso em 2026-05-04.

Testes de verificação aprovados:

- psql: conecta como `norma_ai` no banco `norma_ai`
- asyncpg: driver Python conecta (confirmado via `asyncpg.connect`)
- Alembic: reconhece `PostgresqlImpl`, DDL transacional ativo

### Uso diário

```powershell
# Iniciar (antes de trabalhar no projeto)
.\scripts\pg_start.ps1

# Parar (ao final do dia)
.\scripts\pg_stop.ps1

# Verificar status e conexões
.\scripts\pg_status.ps1

# Rodar migrações Alembic
uv run alembic upgrade head

# Gerar nova migração (após alterar modelos)
uv run alembic revision --autogenerate -m "descricao"
```

### Próximos passos (Fase 0 continuação)

- [x] **Binários instalados e cluster inicializado** (PostgreSQL 18.3, 2026-05-04)
- [ ] Verificar colisão de norma_id entre NI e NE (query Parquet antes de migrar)
- [x] Criar `src/db/connection.py` (engine async, pool 5-20, get_session context manager)
- [x] Criar `src/db/models.py` (14 modelos: normas, normas_versoes, segmentos, jobs + 9 tabelas historico)
- [x] Criar migration `f8cf2adbcc91_schema_inicial.py` com triggers e GIN indexes — aplicada em 2026-05-04
- [x] Verificado: 15 tabelas/views, LISTEN/NOTIFY, trigger data_revogacao, view v_normas
- [ ] Criar `src/cli/migrar_para_postgresql.py` (script de migração one-shot Parquet→PG)

<!-- fim sessão 2026-05-04 Fase 0 -->

---

## SESSÃO 2026-05-05 — F1 visual + F3 + F4 implementados

### Correções visuais F1

- Root cause dos ícones como texto: `* { font-family: 'Inter' !important }` sobrescrevia `material-icons`
- Fix: removido `!important` do seletor universal; `.material-icons` e `.q-icon` herdados corretamente
- `ui.colors()` movido para `app.on_startup` (fora de `@ui.page`)
- Drawer largura via `.props("width=220")` (não `.style()`)
- CSS adicionado: `.q-card { background: #131728 !important }` para cards não-brancos

### F3 — Conteúdo NI/NE implementado

**`src/dashboard_ng/executor.py`** (novo):

- `disparar_job(tipo, comando)` — insere no banco, inicia subprocess async, monitora conclusão
- `asyncio.create_subprocess_exec` com log em `logs/job_<batch_id>.log`
- Trigger `trg_jobs_after_change` notifica LISTEN/NOTIFY automaticamente

**`src/dashboard_ng/pages/ne.py`**:

- Tabs NE1–NE6 com tabela AG Grid (colunas redimensionáveis)
- Filtra normas pendentes por etapa via `etapas_pipeline` JSONB
- Botão "Executar NEx" abre dialog com parâmetros (limite, norma_id, reprocess)
- NE1 pede caminho XLSX; NE2–NE6 têm form genérico
- Integrado com `src.dashboard.comandos` (builders existentes reaproveitados)

**`src/dashboard_ng/pages/ni.py`**:

- Mesma estrutura que NE com tabs NI1–NI5
- Aviso visual quando base NI não está disponível localmente (flag `_NI_DB_DISPONIVEL`)
- Botões de execução funcionais mesmo sem dados locais

### F4 — Inspector de Registros implementado

**`src/dashboard_ng/pages/registros.py`**:

- Busca fulltext por titulo/ID/emissor/area
- Filtro por tipo_base (NI/NE/Todos)
- AG Grid com paginação 25/50/100/200
- Painel lateral de detalhe ao clicar na linha:
  - Campos editáveis inline com botão salvar
  - Badge tipo_base + status
  - Timeline do pipeline NE1–NE6/NI1–NI6 com status por sub-etapa

### Queries adicionadas a db.py

Novas funções em `src/dashboard_ng/db.py`:

- `listar_normas_por_tipo(tipo_base, etapa, limite)` — com filtro JSONB por etapa
- `listar_normas_inspector(busca, tipo_base, limite, offset)` — busca via v_normas
- `atualizar_campo_norma(norma_id, tipo_base, campo, valor)` — whitelist de campos

### Pendências

- [ ] F5 — Editor de Relacionamentos (Cytoscape.js)
- [ ] F6 — Comparador de markdown, vinculação segmento-a-segmento
- [ ] F7 — Cutover (deprecar Streamlit)
- [ ] Verificar comportamento de ícones após correção CSS (restart necessário)
- [ ] Base NI: quando disponível, definir `_NI_DB_DISPONIVEL = True` em `ni.py`

<!-- fim sessão 2026-05-05 -->
