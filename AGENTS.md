# AGENTS.md — Instruções para Agentes de IA

Última versão em: 26/04/2026

Este documento define as regras obrigatórias para qualquer agente de IA que opere neste repositório.
Leia este arquivo na íntegra antes de criar, editar ou executar qualquer artefato do projeto.

---

## 1. Ambiguidade e dúvidas — regra prioritária

Antes de qualquer ação que envolva decisão arquitetural, alteração de lógica existente ou escolha entre abordagens alternativas, o agente **deve parar e perguntar ao usuário com no mínimo 3 perguntas objetivas**.

- Não tome decisões de design sozinho.
- Não assuma intenção a partir de contexto incompleto.
- Prefira fazer mais perguntas do que desfazer trabalho errado.

---

## 2. Estrutura obrigatória de arquivos `.py`

Todo arquivo `.py` criado ou modificado deve seguir exatamente esta ordem:

```python
# 1. Imports de bibliotecas gerais (stdlib)
import json
from datetime import datetime
from pathlib import Path

# 2. Imports de bibliotecas específicas (third-party)
import numpy as np
import pandas as pd
from tqdm import tqdm

# 3. Imports do projeto: paths.py, config.py, helpers.py
from config import PARAM_A, PARAM_B
from helpers import get_general_logger, log_execution_event
from paths import INPUT_DIR, OUTPUT_DIR

# 4. Constantes de módulo (se necessário)
LOGGER = get_general_logger(__file__)

# 5. Definição completa de main()
def main() -> None:
    """..."""
    ...

# 6. Funções auxiliares (na ordem em que são chamadas por main)
def _funcao_auxiliar(...) -> ...:
    """..."""
    ...

# 7. Ponto de entrada
if __name__ == "__main__":
    main()
```

**Regras adicionais de estrutura:**

- `main()` deve ser definida **completa**, sem wrappers externos.
- Funções auxiliares privadas usam prefixo `_`.
- Não criar helpers ou abstrações para operações de uso único.
- Remover código não utilizado. Evitar fallbacks desnecessários e complexidade excessiva.
- **Nunca usar `except Exception: pass` ou blocos `except` que suprimam silenciosamente erros** — toda exceção capturada deve ser relançada ou registrada com nível `ERROR` no logger.

---

## 3. Docstrings — formato Google, alta qualidade

Todas as funções e classes devem ter docstrings no formato **Google Style**, escritas em **português (pt-BR)**, com conteúdo específico à implementação — nunca genérico.

### Exemplo de docstring de alta qualidade

```python
def _build_days_since_last_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói lookup de dias desde o último lançamento por (area_depto, destino).

    Ordena os registros por data_lancto dentro de cada grupo (area_depto, destino)
    e calcula a diferença em dias entre lançamentos consecutivos. O primeiro
    lançamento de cada grupo recebe dias_ultimo=0 e e_primeiro=1.

    Args:
        df: DataFrame com colunas obrigatórias `area_depto`, `destino`,
            `data_lancto` (datetime) e `id`.

    Returns:
        DataFrame original com as colunas `dias_ultimo` (float32) e
        `e_primeiro` (float32) adicionadas.

    Raises:
        KeyError: Se qualquer coluna obrigatória estiver ausente em `df`.
    """
```

### O que **não** é aceitável

```python
def funcao(x):
    """Processa os dados."""  # genérico demais — rejeitado
```

- Não usar `type: ignore` sem autorização explícita do usuário.
- **Todo erro Pylance em arquivos `.py` deve ser corrigido antes de entregar o trabalho** — zero erros tolerados.
- **Todo erro Markdownlint em arquivos `.md` deve ser corrigido antes de entregar o trabalho** — zero erros tolerados.

---

## 4. Monitoramento de etapas com `tqdm` e `pipeline_log.jsonl`

Todo script `.py` executável deve monitorar cada etapa do pipeline com `tqdm` e registrar eventos em `log/pipeline_log.jsonl`.

### Padrão de `tqdm` (referência: `src/features.py`)

```python
total_steps = 4
with tqdm(total=total_steps, desc="Pipeline nome_script", unit="etapa") as pbar:
    step_start = datetime.now()
    # ... lógica da etapa ...
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"1/{total_steps} - descrição da etapa",
        start_time=step_start,
        end_time=step_end,
        result="registros_processados=1234, artefatos_gerados=2",
    )
    pbar.set_postfix_str("resumo legível da etapa")
    pbar.update(1)
```

### Formato obrigatório de entrada em `pipeline_log.jsonl`

```json
{
  "user": "USER",
  "timestamp": "YYYY-MM-DDTHH:MM:SS",
  "arquivo": "NOME.py",
  "etapa": "X/Y - NOME CONFORME PIPELINE",
  "inicio": "YYYY-MM-DDTHH:MM:SS",
  "fim": "YYYY-MM-DDTHH:MM:SS",
  "resultado": "AÇÃO REALIZADA, REGISTROS CRIADOS, REGISTROS ATUALIZADOS, ETC"
}
```

Use `helpers.log_execution_event()` — nunca construir o JSON manualmente.

---

## 5. Documentação em `src/docs/`

Todo arquivo `.py` criado ou alterado deve ter um arquivo `doc_*.md` correspondente em `src/docs/`.

### Convenção de nomenclatura

| Arquivo-fonte | Documento gerado |
| --- | --- |
| `features.py` | `src/docs/doc_features.md` |
| `src/models/_isoforest.py` | `src/docs/doc_model_isoforest.md` |
| `analyze_contamination.py` | `src/docs/doc_analyze_contamination.md` |
| `paths.py` | `src/docs/doc_paths.md` |
| `helpers.py` | `src/docs/doc_helpers.md` |

Regra geral: `doc_[nome_sem_.py].md` para não-modelos; `doc_model_[nome_sem_underscore_inicial].md` para arquivos `_*.py` em `models/`.

### Antes de gerar ou atualizar a documentação

1. Ler o arquivo-fonte **completo**.
2. Ler `src/config.py` quando o script depende de parâmetros.
3. Ler `src/paths.py` e `src/helpers.py` quando o script depende de I/O ou log.
4. Seguir o template aplicável salvo em `src/docs/template_doc_spec.md`.
5. Não inventar informações — usar apenas o que está no código.
6. Quando uma informação não puder ser inferida do código, escrever `[VERIFICAR COM AUTOR]`.

### Templates disponíveis em `src/docs/`

| Template | Aplicação |
| --- | --- |
| `template_doc_spec.md` | Instrução mestre e critérios de revisão |
| `template_doc_checklist.md` | Checklist de preparação, geração e revisão |
| `template_doc_artifacts_catalogo.md` | Catálogo de artefatos |
| `template_doc_artifacts_schemas_operacionais.md` | Schemas operacionais |
| `template_doc_artifacts_transversais.md` | Artefatos transversais |
| `template_spec_doc_artifacts.md` | Spec de artefatos |

---

## 6. Testes com pytest — cobertura mínima de 70%

Todo arquivo `.py` deve ter um arquivo `tests/test_*.py` correspondente com testes unitários e smoke.

### Estrutura de nomenclatura

| Arquivo-fonte | Arquivo de teste |
| --- | --- |
| `src/features.py` | `tests/test_features.py` |
| `src/models/_isoforest.py` | `tests/test_isoforest.py` |

### Requisitos mínimos por arquivo de teste

- **Cobertura de branches**: testar caminhos `if/else`, exceções explícitas e retornos alternativos.
- **Cobertura mínima**: 70% de linhas e branches por módulo.
- **Testes smoke**: ao menos um teste marcado `@pytest.mark.smoke` que valide o fluxo principal sem I/O real.
- **Sem I/O real**: usar `unittest.mock.patch`, `MagicMock` e `tempfile` para isolar leitura/escrita de arquivos.
- Registrar o smoke test no dicionário `SMOKE_TEST_BY_FILE` em `tests/_config_tests.py`.

### Exemplo de teste smoke

```python
import pytest
import unittest
from unittest.mock import patch, MagicMock

class TestFeatures(unittest.TestCase):

    @pytest.mark.smoke
    def test_main_executa_sem_erros(self):
        """Smoke: main() completa sem exceções com dados mínimos mockados."""
        with patch("features._resolve_source_path", return_value=MagicMock()), \
             patch("features.load_data", return_value=pd.DataFrame(...)), \
             patch("features.log_execution_event"):
            features.main()
```

### Execução dos testes

```bash
# Rodar todos os testes com cobertura
pytest tests/ --cov=src --cov-report=term-missing

# Rodar apenas smoke tests
python tests/run_smoke_tests.py

# Rodar apenas unit tests
python tests/run_unit_tests.py
```

> **Regra:** É permitido executar `test_*.py`. **Não** é permitido executar outros arquivos `.py` sem autorização expressa do usuário.

---

## 7. Impacto no dashboard

Alterações em qualquer arquivo listado abaixo ou que modifique estrutura de dados, nomes de colunas, artefatos lidos em tempo real ou APIs do Streamlit devem ser **analisadas para impacto no dashboard antes de serem aplicadas**:

- `src/config.py`, `src/paths.py`, `src/helpers.py`
- `src/features.py`, `src/ingestion.py`, `src/probability.py`
- `src/outcome_reader.py`, `src/analyze_ia.py`
- `src/dashboard/`, `dashboard.py`
- Qualquer arquivo que gere ou modifique artefatos em `model_artifacts/` ou `data/`

### Checklist de impacto no dashboard

- [ ] Nomes de colunas no DataFrame de score permanecem inalterados.
- [ ] Artefatos lidos pelo dashboard (`.joblib`, `.json`, `.parquet`) têm schemas compatíveis.
- [ ] Funções expostas via `src/proxy.py` mantêm assinaturas idênticas.
- [ ] `src/dashboard/` não referencia símbolos renomeados ou removidos.
- [ ] Rodar `tests/test_dashboard.py` e `tests/test_dashboard2.py` após a alteração.

---

## 8. Segurança e dados

- Nunca expor senhas, chaves de API, dados pessoais ou registros de bases de dados.
- Não gerar ou adivinhar URLs de sistemas internos.
- Não usar `--no-verify` nem contornar verificações de segurança.

---

## 9. Qualidade de código — erros silenciosos, fallbacks e código morto

- **Proibido suprimir erros silenciosamente**: nunca usar `except Exception: pass`, retornos de valor padrão em blocos `except` sem log em nível `ERROR`, ou flags booleanas que escondam falhas de etapas obrigatórias.
- **Fallbacks devem ser justificados**: toda lógica de fallback precisa de comentário explícito no código indicando o motivo. Fallbacks que mascaram erros de dados ou de modelo são proibidos.
- **Código morto**: ao identificar funções, imports ou branches não alcançáveis no arquivo sendo lido ou editado, alertar o usuário imediatamente antes de prosseguir com qualquer outra alteração.
- **Erros de lógica**: ao identificar bug ou comportamento incorreto em código existente (ex: divisão por zero não tratada, comparação de tipos incompatíveis, resultado sempre constante), alertar o usuário imediatamente e aguardar instrução antes de corrigir.

---

## 10. Integridade matemática

- **Nunca simplificar métodos matemáticos sem autorização explícita do usuário.** Isso inclui: substituir distribuições, trocar métricas de distância, aproximar integrais, reduzir graus de liberdade ou descartar termos de regularização.
- **Implementar a formulação exata** descrita na literatura ou no código existente. Se houver ambiguidade entre variantes, parar e perguntar ao usuário qual aplicar.
- **Robustez numérica é obrigatória**: usar estabilização logarítmica, clipping de gradientes, normalização de denominadores e tratamento de casos degenerados (variância zero, matriz singular, divisão por zero) sem alterar a semântica do método.
- **Não adaptar a matemática ao dado**: se os dados causarem instabilidade numérica, reportar ao usuário em vez de modificar o método para contornar o problema.

---

## 11. Limpeza de arquivos temporários

Qualquer arquivo criado para teste, diagnóstico ou apoio temporário deve ser eliminado imediatamente após o uso.

---

## 12. Otimização de desempenho e memória

Priorizar soluções que garantam:

- **Economia de memória**: dtypes mínimos (`float32` no lugar de `float64` quando possível), leitura seletiva de colunas.
- **Redução de I/O**: evitar releituras desnecessárias de arquivos já carregados em memória.
- **Cálculos vetorizados**: usar operações pandas/numpy; minimizar loops Python explícitos.
- **Compressão Parquet**: usar `snappy` como padrão para arquivos intermediários do pipeline.
- **Liberação explícita de memória**: usar `del` em objetos grandes (DataFrames, arrays) assim que não forem mais necessários, seguido de `gc.collect()` quando o contexto de memória for crítico. Importar `gc` nos módulos onde isso for aplicado.
- **Evitar cópias desnecessárias**: preferir operações `inplace` ou reatribuição direta; nunca encadear transformações que gerem cópias intermediárias descartáveis.

---

## Princípios Canônicos para Agentes de IA

**Escopo:** Codificação Python corporativa | Projetos >20k linhas | Times múltiplos | Troca recorrente de agentes de código.

**Convenção linguística:** nomes de funções, classes, variáveis, módulos e argumentos de CLI em **inglês**; docstrings, comentários e mensagens de log/erro em **português pt-BR**.

---

### Categoria A — Comunicação e Tomada de Decisão

#### P1 — Nunca decidir sob ambiguidade

Se faltar informação, especificação ou houver mais de uma interpretação razoável, **pare e pergunte**. Não infira intenção, não escolha "o caminho mais comum", não invente defaults plausíveis.

- **Do:** "A coluna `user_id` aparece como `int` no schema A e `str` no schema B. Qual é a fonte de verdade?"
- **Don't:** assumir `int` porque "geralmente IDs são inteiros" e seguir.

#### P2 — Refatoração só com autorização

Ao encontrar código existente fora do padrão, **alerte e proponha**, mas só altere após confirmação explícita. Mantenha o escopo da tarefa.

- **Do:** "Detectei `except Exception` em `payments.py:42` violando P18. Sugiro substituir por `except DatabaseTimeout`. Autoriza?"
- **Don't:** corrigir silenciosamente junto da feature pedida.

#### P3 — Reportar desvios obrigatoriamente

Toda decisão técnica não trivial (uso de fallback autorizado, dependência nova, alteração de assinatura pública, schema migration) deve ser **listada na resposta** com justificativa.

#### P4 — Ler todo código gerado antes de entregar

Saída de IA não é código revisado. Releia integralmente o que foi gerado, com foco em caminhos de erro, edge cases, autenticação, dinheiro e dados de usuário. Nunca entregue trecho que você mesmo não conseguiria explicar linha a linha.

- **Do:** revisar e justificar cada bloco antes do `git add`.
- **Don't:** colar saída direto no arquivo e abrir PR.

---

### Categoria B — Anti-Slop e Higiene de Código

#### P5 — Proibido dead code

Não deixe imports não usados, variáveis atribuídas e nunca lidas, branches inalcançáveis, funções privadas sem chamadas, parâmetros ignorados ou código comentado "para o caso de". Apague.

- **Do:** remover `_legacy_handler` se não há referências.
- **Don't:** manter `# old logic, keeping just in case` no fim do arquivo.

#### P6 — Nomes precisos, sem sufixos genéricos

Proibido: `data`, `data2`, `temp`, `final`, `final_v2`, `result_new`, `helper`, `utils_extra`, `process_stuff`, `do_thing`, `MyClass`. Nomes devem revelar **propósito e tipo de saída**.

- **Do:** `normalized_invoice_lines`, `parse_iso_timestamp`, `RetryableHttpClient`.
- **Don't:** `df2 = process(df)`.

#### P7 — Comentários explicam *porquê*, nunca *o quê*

O código já diz o que faz. Comentário só justifica decisões não óbvias, trade-offs, referências a tickets/RFCs ou avisos de armadilha.

- **Do:** `# Usamos busca linear pois len(items) <= 8 (ver ADR-014).`
- **Don't:** `# Incrementa contador` antes de `counter += 1`.

#### P8 — YAGNI estrito

Não crie abstração, classe-base, interface, parâmetro opcional ou ponto de extensão para uso futuro hipotético. Implemente apenas o que está no requisito atual.

- **Do:** uma função concreta que resolve o caso pedido.
- **Don't:** `AbstractProcessorFactoryBuilder` para "facilitar quando surgirem outros tipos".

#### P9 — DRY com julgamento e helpers centralizados

Duplicação semântica (mesma regra de negócio em dois lugares) é proibida. Aplique a regra de três: extraia na terceira ocorrência real. **Helpers vivem em locais centralizados e descobríveis** (`app/utils/`, `app/<dominio>/helpers.py`), nunca espalhados em arquivos aleatórios ou copiados entre módulos. Antes de criar um helper novo, **busque** se já existe equivalente — duplicar utilitário é violação grave.

- **Do:** `from app.utils.dates import to_business_day` em todo lugar que precisa.
- **Don't:** redefinir `to_business_day` dentro de `reports.py` e de `billing.py`.

#### P10 — KISS — função faz uma coisa, ≤60 linhas

Cada função tem **um propósito**, **um nível de abstração** e ≤60 linhas executáveis (idealmente ≤40). Se precisar de "e" para descrever o que ela faz, divida. Função longa é decomposição não terminada.

#### P11 — Substitua `if/elif` longos por dispatch

Cadeia de `if/elif` por tipo/categoria com 3+ ramos vira **dicionário de dispatch** ou polimorfismo. Cada handler é unidade testável independente.

- **Do:**

  ```python
  HANDLERS = {"admin": handle_admin, "editor": handle_editor, "viewer": handle_viewer}
  return HANDLERS[user_type](user)
  ```

- **Don't:** seis ramos `elif user_type == ...` em produção.

#### P12 — Dataclasses para dados, funções para comportamento sem estado

Se a entidade carrega apenas dados → `@dataclass(frozen=True)` ou `pydantic.BaseModel`. Se a operação não tem estado entre chamadas → função de módulo, **não** classe com método único. Classe sem estado é função disfarçada.

#### P13 — Composição em vez de herança

Hierarquias profundas (`AdminUser(User)` → `SuperAdminUser(AdminUser)`) são proibidas. Componha por atributos/protocolos. Herança aceita apenas com 1 nível e justificativa.

#### P14 — Comprehensions e expressões pythônicas sobre laços manuais

Loops manuais com `append` condicional viram comprehensions quando legíveis. `dict`/`set` para lookup. `enumerate`, `zip`, `itertools` no lugar de manipulação de índice. Não reescreva o que já existe na stdlib.

---

### Categoria C — Controle de Fluxo e Erros

#### P15 — Linearidade obrigatória — early return

Aninhamento máximo 2 níveis. Use *guard clauses* no topo. Código deve ler de cima para baixo como argumento: premissa → raciocínio → conclusão.

- **Do:** validar e retornar cedo, deixando o "trabalho real" no nível raso.
- **Don't:** `if user: if user.active: if user.has_permission: ...`

#### P16 — Todo loop tem teto explícito

Iteração sem máximo declarado é proibida. Polling, retry, crawler, consumo de fila — todos com `max_iterations`, `max_attempts`, `timeout` explícitos e tratamento definido ao atingir o limite.

- **Do:** `for attempt in range(MAX_RETRIES): ...` com break por sucesso e raise por esgotamento.
- **Don't:** `while True: ...` sem condição de saída testada.

#### P17 — Falhe rápido e alto, deixe Python falhar

Validação de entrada no início. Não programe defensivamente para mascarar bugs. `KeyError`, `AttributeError`, `TypeError` em desenvolvimento são informação, não inimigo. Fallbacks sobre dados ausentes mascaram bugs estruturais.

- **Do:** `value = data["key"]` quando a chave deve existir por contrato.
- **Don't:** `value = data.get("key", None)` sem motivo de domínio claro, só por reflexo defensivo.

#### P18 — Proibido erro silencioso

**Nunca** escreva `except: pass`, `except Exception: pass`, `except Exception as e: logger.debug(e)`, nem engula exceções. Toda exceção é tratada, logada **e** propagada, ou virou exceção de domínio.

- **Don't:** `try: risky() except: pass`.

#### P19 — Captura de exceção sempre específica

`except` nomeia a classe exata esperada. Captura genérica só no boundary externo do processo (entrypoint do worker, handler HTTP raiz) com log estruturado e re-raise ou resposta de erro tipada.

#### P20 — Fallback exige justificativa explícita e autorização

Fallback não é estratégia padrão. Cada fallback precisa de:

1. Justificativa em comentário (`# Fallback: <motivo de negócio>, aprovado em <ref>`).
2. Log `WARNING` quando acionado.
3. Métrica/contador associado.
4. **Autorização prévia do usuário.** Nunca implemente fallback porque "faltou informação no enunciado". Pergunte.

#### P21 — Erros tipados de domínio

Hierarquia própria do projeto (`AppError` → `ValidationError`, `IntegrityError`, `ExternalServiceError`). Nunca levante `Exception` ou `RuntimeError` genérico em código de aplicação.

#### P22 — Asserts para invariantes, não para fluxo

Use `assert` (ou validação dedicada) para pré-condições, pós-condições e invariantes que devem ser **impossíveis** se o código estiver correto. Mínimo recomendado: invariantes críticas explícitas em funções de domínio. Asserts não substituem validação de input externo (P37).

---

### Categoria D — Estrutura, Estado e Side Effects

#### P23 — Tipagem estática obrigatória, zero erros de Pylance

Todo parâmetro e retorno público com type hint. `Any` exige comentário justificando. Rode `mypy --strict` ou `pyright` no CI. Tipos de domínio via `NewType`, `dataclass(frozen=True)` ou `pydantic`. **Nenhum erro ou warning de Pylance/Pyright pode ser entregue** — corrija na origem; supressão (`# type: ignore`) só com comentário justificando o motivo e referência à limitação real.

#### P24 — Imutabilidade por padrão

Prefira `tuple` a `list`, `frozenset` a `set`, `@dataclass(frozen=True)` a classe mutável. **Proibido** usar mutáveis como default de argumento (`def f(x=[]):`).

#### P25 — Estado no menor escopo possível

Variáveis locais > atributos de instância > variáveis de módulo > globais. Globais mutáveis são proibidos. Singletons disfarçados (cache em escopo de módulo sem contrato) são proibidos. Dependências entram por **injeção** (parâmetro de função/construtor), tornando o fluxo de dados visível em cada call site.

#### P26 — Side effects são explícitos no nome e na assinatura

IO, mutação persistente, chamada de rede, escrita em disco/DB devem ser óbvios pelo nome da função e pela camada onde vivem. Funções aparentemente puras com efeitos colaterais escondidos são proibidas.

- **Do:** `write_invoice_to_db(invoice)`, `fetch_user_from_api(user_id)`.
- **Don't:** `process(invoice)` que silenciosamente grava no banco.

#### P27 — Separe computação pura de IO

Estruture o código em camadas: pura no centro (regras de negócio testáveis sem mocks), efeitos colaterais nas bordas (adapters, repositories, clients). Funções puras são triviais de testar e refatorar.

#### P28 — Uma camada de mágica

Cada chamada deve permitir responder rapidamente: "o que executa quando isto roda?". Decoradores empilhados, dispatch dinâmico em múltiplos níveis, metaclasses, monkey-patching e middleware encadeado são proibidos sem justificativa registrada. Prefira composição linear legível.

---

### Categoria E — Docstrings (Google Style obrigatório, pt-BR)

#### P29 — Toda função/classe pública tem docstring Google em pt-BR

Funções privadas (`_nome`) só precisam de docstring se a lógica não for evidente pelo nome e tipos. Mini-template:

```python
def transfer_funds(source_id: AccountId, target_id: AccountId, amount: Decimal) -> TransferReceipt:
    """Transfere valor entre duas contas em uma transação atômica.

    A operação é idempotente quando chamada com o mesmo `idempotency_key`
    no contexto da request. Em caso de saldo insuficiente na origem,
    nenhuma alteração é persistida.

    Args:
        source_id: Identificador da conta de origem. Deve existir e estar ativa.
        target_id: Identificador da conta de destino. Deve existir e estar ativa.
        amount: Valor a transferir em BRL. Precisa ser estritamente positivo.

    Returns:
        Recibo da transferência contendo `transaction_id` e timestamp UTC
        do commit no banco.

    Raises:
        AccountNotFoundError: Se `source_id` ou `target_id` não existirem.
        InsufficientFundsError: Se o saldo de origem for menor que `amount`.
        AccountInactiveError: Se qualquer das contas estiver suspensa.

    Example:
        >>> receipt = transfer_funds(AccountId(1), AccountId(2), Decimal("100.00"))
        >>> receipt.transaction_id
        UUID('...')
    """
```

Regras:

- Seções aceitas: `Args`, `Returns`, `Yields`, `Raises`, `Example`, `Note`.
- Primeira linha: imperativo, ≤80 caracteres, descreve o efeito.
- Documentar **toda** exceção levantada diretamente.
- Não repita tipos já presentes no type hint — descreva semântica.

#### P30 — Docstring de módulo

Todo módulo público começa com docstring de 1–3 linhas explicando responsabilidade do arquivo e o que **não** pertence a ele.

---

### Categoria F — Testes

#### P31 — Testes simultâneos à implementação

Código novo entra no repositório acompanhado de testes na mesma PR. Sem teste = sem merge. "Testo depois" é proibido. Quando viável, escreva o teste **antes** (TDD): se você não consegue expressar o comportamento correto como teste, o requisito não está claro o bastante.

#### P32 — Proibido fake test

**Nunca** altere um teste para fazê-lo passar quando a falha indica bug real. Proibido: `assert True`, `assert result is not None` quando o contrato exige valor específico, `pytest.skip` sem justificativa rastreável, mocks que retornam exatamente o que o código sob teste produz sem validar comportamento, afrouxar `assertEqual` para `assertIn` para passar.

- **Do:** se o teste falha, investigue o código de produção primeiro.
- **Don't:** trocar `assert x == 42` por `assert x in (41, 42, 43)` para "passar".

#### P33 — Testes determinísticos e isolados

Sem dependência de rede, relógio real (`datetime.now`), ordem de execução, filesystem global ou estado compartilhado. Use `freezegun`, `tmp_path`, fixtures isoladas. Cada teste passa sozinho e em paralelo.

#### P34 — Cobertura de caminhos de erro e fronteiras

Cobertura de linhas é métrica fraca. Garanta cobertura dos **branches**, dos **caminhos de exceção** e das **fronteiras de domínio** (valores limite, listas vazias, opcionais nulos, unicode, timezone).

#### P35 — Pirâmide respeitada

Maioria de unitários puros (rápidos, sem IO). Camada média de integração com dependências reais em containers. Topo fino de end-to-end. Não inverta.

---

### Categoria G — Segurança

#### P36 — Zero secrets em código

Nenhuma credencial, token, chave privada, connection string com senha, ou URL com `user:pass@` no repositório. Variáveis de ambiente validadas no startup ou cofre (Vault/KMS/Secrets Manager). Pre-commit hook com `detect-secrets`.

#### P37 — Validação no boundary

Toda entrada externa (HTTP, fila, arquivo, CLI, env var) é validada e tipada na borda usando `pydantic` ou equivalente. Dentro do domínio, trabalha-se com tipos já confiáveis.

#### P38 — Sem injection, sempre parametrizar

Proibido construir SQL, shell, LDAP, XPath ou regex via concatenação/`f-string` com input externo. Use *prepared statements*, `subprocess` com lista de args (nunca `shell=True` com input do usuário), bibliotecas que escapam por padrão.

#### P39 — Logs sem PII nem segredos

Nunca logue senhas, tokens, CPF, cartão, e-mails completos, payloads de auth. Use redação automática (`structlog` processors). Log estruturado em JSON, nível apropriado, com `correlation_id`.

#### P40 — Dependências auditadas e fixadas

Toda nova dependência exige justificativa em PR. Pin de versão exato em `requirements.txt`/`uv.lock`. Rode `pip-audit`/`safety` no CI. Prefira biblioteca padrão quando possível.

---

### Categoria H — Performance, Memória e IO

#### P41 — Mensure antes de otimizar

Otimização sem profile (`cProfile`, `py-spy`, `memray`) é proibida. Apresente número antes e depois em qualquer PR de performance.

#### P42 — Streaming sobre carga total

Para coleções potencialmente grandes (>10k itens, arquivos, queries SQL, respostas HTTP), use **geradores**, `yield`, cursores server-side, `iter_content`, leitura linha a linha. Carregar tudo em memória exige justificativa.

- **Do:** `for row in cursor: process(row)`.
- **Don't:** `rows = cursor.fetchall()` em tabela de 5M de registros.

#### P43 — IO em batch e concorrência controlada

Loops com `n` chamadas de rede/disco devem virar batch (`executemany`, bulk endpoints) ou concorrência controlada (`asyncio.gather` com semáforo, `concurrent.futures` com pool dimensionado). Sem N+1 queries.

#### P44 — Recursos sempre fechados (em qualquer caminho de saída)

Arquivos, conexões, locks, sockets, sessões HTTP, processos filhos — sempre via `with` (context manager). Nunca `open()` sem `with`. Confirme fechamento também no caminho de exceção. Para recursos próprios, implemente `__enter__`/`__exit__` ou use `contextlib`.

#### P45 — Estruturas de dados adequadas

Lookup por chave: `dict`/`set` (O(1)), não `list` com `in` (O(n)). Concatenação repetida de strings em loop: `"".join(parts)`. Cópia desnecessária de DataFrames/arrays é proibida — use views/operações in-place quando seguro e documentado.

---

### Categoria I — Resiliência de Execuções Longas (checkpointing)

#### P46 — Toda execução longa é resumível

Qualquer script/job com tempo estimado > 5 minutos, processamento de muitos itens, ou consumo significativo de IO **deve** ser projetado para sobreviver a interrupções (kill, OOM, queda de rede, falha em etapa posterior, reboot). O agente, antes de implementar, **alerta o usuário** sobre o risco e propõe estratégia de checkpoint.

- **Do:** "Esse pipeline processa 2M de linhas. Sugiro checkpoint a cada 10k linhas em `state/run_<id>.json`. Confirma?"
- **Don't:** entregar script de 4h sem retomada e descobrir o problema na primeira queda.

#### P47 — Processamento idempotente por item

Cada unidade de trabalho (linha, arquivo, requisição) deve ser identificável por chave única e marcada como concluída em armazenamento durável (DB, arquivo de estado, fila com ack). Reexecução pula o que já foi feito. Sem dupla escrita, sem dupla cobrança.

#### P48 — Persistir progresso incremental, não só ao final

Resultados parciais são gravados conforme o processamento avança (append em arquivo, commit periódico em DB, `flush` explícito), não acumulados em memória até o final. **Falha 95% do caminho não pode perder 95% do trabalho.**

- **Do:** escrever em `output.parquet` em chunks, fazer `fsync`/`commit` a cada N itens.
- **Don't:** acumular tudo numa lista e gravar num `to_parquet` único no fim.

#### P49 — Saída atômica

Escrita final usa padrão *write-temp-then-rename*: escreva em `output.tmp`, faça `flush`/`fsync`, depois `os.replace` para o nome final. Nunca deixe o consumidor ler arquivo parcial.

#### P50 — Shutdown gracioso e signal handling

Capture `SIGTERM`/`SIGINT` e `KeyboardInterrupt`, finalize a unidade de trabalho corrente, persista checkpoint, libere recursos, então saia com código apropriado. Sem `kill -9` necessário em operação normal.

#### P51 — Retry com backoff exponencial e jitter, com teto

Falhas transientes de rede/IO usam retry com backoff exponencial + jitter, número máximo de tentativas (P16) e timeout total. Falhas permanentes (4xx, validação) não são reprocessadas — são roteadas para *dead letter*/log estruturado.

#### P52 — Limite de memória explícito e proteção

Para jobs com risco de OOM: limite de batch dimensionado, monitoramento de RSS (`resource`/`psutil`), liberação ativa de referências (`del`, `gc.collect()` em pontos definidos), uso de `__slots__` em estruturas hot. Falha por OOM é falha de design — preveja e corte o batch antes.

#### P53 — Reportar plano de resiliência ao usuário

Antes de iniciar implementação de execução longa, o agente apresenta: estimativa de duração, pontos de checkpoint, formato do estado persistido, comportamento em retomada, comportamento sob `Ctrl+C`. Espera confirmação antes de codificar.

---

### Categoria J — Correção Matemática e Numérica

#### P54 — Dinheiro nunca em float

Valores monetários: `decimal.Decimal` com contexto de precisão definido. Nunca `float`. Nunca multiplicar por 100 e usar `int` "para resolver". Defina arredondamento explicitamente (`ROUND_HALF_EVEN` para contábil).

#### P55 — Comparação numérica com tolerância

Para floats, use `math.isclose(a, b, rel_tol=..., abs_tol=...)`. Nunca `a == b` entre floats. Nunca `==` com `NaN`.

#### P56 — Sem simplificação matemática indevida

Não substitua fórmula correta por aproximação "que dá quase o mesmo" sem documentar erro máximo, domínio de validade e impacto. Não troque algoritmo numericamente estável (ex.: `logsumexp`, soma de Kahan) por versão ingênua que dá overflow/underflow.

#### P57 — Unidades e dimensões explícitas

Se a variável tem unidade física/financeira, isso aparece no nome (`amount_brl`, `duration_seconds`, `weight_kg`) ou em tipo (`NewType('Seconds', float)`). Nunca misture unidades implicitamente. Conversões explícitas e isoladas em funções nomeadas.

#### P58 — Aleatoriedade com seed controlável

Qualquer código que use `random`, `numpy.random`, amostragem ou ML deve aceitar `seed` como parâmetro e usá-lo. Reprodutibilidade é requisito, não opcional.

---

### Categoria K — Tooling, Lint e Qualidade Estática

#### P59 — Warnings são erros, lint é gate de merge

Zero warnings desde o primeiro commit. `ruff`, `mypy`/`pyright` (Pylance), `bandit`, `markdownlint` configurados, rodando no pre-commit e no CI, **bloqueando merge** em violação. Configuração entra no scaffold antes da primeira linha de feature.

#### P60 — Pylance/Pyright sem erros nem warnings

Antes de entregar qualquer código, **rode Pylance/Pyright e resolva 100% dos diagnósticos**: `reportMissingTypeStubs`, `reportUnknownMemberType`, `reportGeneralTypeIssues`, `reportOptionalMemberAccess`, parâmetros sem anotação, retornos implícitos, `Optional` mal tratado. Supressão (`# type: ignore[<código>]`, `# pyright: ignore[<código>]`) só com:

1. Código específico da regra (nunca genérico).
2. Comentário em pt-BR explicando o motivo real.
3. Referência a issue/biblioteca quando for limitação externa.

- **Do:** `result = legacy_lib.call()  # type: ignore[no-untyped-call]  # lib sem stubs, ver issue #42`
- **Don't:** `# type: ignore` no fim da linha sem código nem motivo.

#### P61 — Markdownlint sem erros em toda documentação

Todo arquivo `.md` do repositório (`README.md`, `AGENTS.md`, ADRs, docs internas) passa em `markdownlint` sem erros. Regras canônicas obrigatórias: linha em branco antes/depois de headings e listas, fences de código com linguagem declarada (` ```python `, não ` ``` `), sem trailing whitespace, sem múltiplas linhas em branco consecutivas, links válidos. Configuração (`.markdownlint.json`) versionada na raiz e rodando em pre-commit.

#### P62 — Helpers descobríveis e índice de utilitários

Mantenha em `AGENTS.md` (ou doc equivalente) a localização canônica de utilitários por domínio (datas, dinheiro, IO, validação, retry, logging). Antes de criar helper novo, o agente consulta o índice. Helper duplicado em local errado é débito técnico imediato.

---

## Checklist de Auto-Revisão (rodar antes de entregar)

1. Toda ambiguidade foi resolvida com pergunta, não com suposição? (P1)
2. Mudanças fora do escopo pedido foram autorizadas? (P2, P3)
3. Li integralmente o que estou entregando? (P4)
4. Há `except` genérico, `pass` em exceção ou fallback não autorizado? (P18, P20)
5. Helpers foram buscados antes de criados? Estão centralizados? (P9, P62)
6. Nomes revelam propósito e unidade? Há `data2`, `temp`, `final`? (P6, P57)
7. Toda função pública tem docstring Google em pt-BR com `Args`/`Returns`/`Raises`? (P29)
8. Tipagem completa, Pylance/Pyright **zerados**, supressões justificadas? (P23, P60)
9. Tests novos cobrem caminhos de erro, foram escritos junto, sem mock-truques nem afrouxamento de asserts? (P31, P32)
10. Algum secret, PII em log, SQL concatenado ou input não validado escapou? (P36–P39)
11. Coleções grandes carregadas inteiras? IO em N+1? Recursos sem `with` no caminho de exceção? (P42–P44)
12. Execução longa: alertei o usuário sobre risco e propus checkpoint, idempotência, escrita atômica e retomada? (P46–P53)
13. `float` para dinheiro, `==` entre floats, simplificação matemática silenciosa, ou aleatoriedade sem seed? (P54–P58)
14. `markdownlint` passou em todo `.md` alterado? (P61)
15. Decisões não triviais e desvios estão listados na resposta ao usuário? (P3)
