# doc_phi_estimator.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/phi_estimator.py
- **Tipo:** Utilitário de estimativa (biblioteca importada por probability.py e outcome_reader.py, com CLI própria)
- **Tempo de execução (benchmark):** não identificado no pipeline_log.jsonl atual; o script não registra eventos em `log/pipeline_log.jsonl` [VERIFICAR COM AUTOR]

## 2. Objetivo

Estimar phi = P(erro | documento sinalizado), a fração dos documentos `(emp, no_doc)` enviados à revisão humana que se confirmam como erro real, a partir do registro de revisões do piloto. O valor alimenta o k cego dinâmico de `probability.py` e o ScoreR de `outcome_reader.py`.

## 3. Posição no pipeline completo

```text
_modelos.py -> outcome_reader.py / probability.py (resolve_phi) -> analyze_ia.py
                     ^
       input/revisoes/revisoes_piloto.csv (revisão humana) -> phi_estimator.py
```

Dependências: nenhuma etapa anterior obrigatória. Sem registro de revisões, phi = média do prior.

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/revisoes/revisoes_piloto.csv (`paths.REVIEWS_PATH`) | Registro de revisões: CSV `;`, UTF-8 (BOM aceito), cabeçalho `emp;no_doc;erro;data_revisao;analista;observacao` |
| config.py | `PHI_PRIOR_ERRORS`, `PHI_PRIOR_NON_ERRORS`, `PHI_CREDIBLE_LEVEL` |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/revisoes/revisoes_piloto.csv | Criado vazio (só cabeçalho) por `--init`; nunca sobrescreve um existente |
| stdout | Descrição da estimativa (`PhiEstimate.describe()`): phi, fonte, erros/revisados, intervalo de credibilidade, prior, pendências e caminho do registro |

## 6. Funcionamento

### 6.1 Leitura do registro (`load_reviews`)

1. Registro ausente -> nenhuma revisão (phi do prior).
2. Colunas normalizadas (strip/lower). Sem `no_doc` ou `erro` -> `ValueError`.
3. Sem a coluna `emp` (registro antigo): imprime AVISO e usa `emp` vazio em todas as linhas (chave passa a ser só `no_doc`).
4. `erro` aceita `1/0`, `sim/nao`, `s/n`, `true/false`, `t/f`, `erro/legitimo`, `yes/no`, `y` (maiúsculas e acentos ignorados). Vazio = revisão pendente. Valor não reconhecido -> `ValueError` listando até 20 linhas inválidas.
5. `no_doc` canonicalizado como em `outcome_reader` (`"123.0"` -> `"123"`); linhas com `no_doc` vazio são descartadas.
6. `data_revisao` detectada por linha: ISO `AAAA-MM-DD[ HH:MM:SS]` ou `dd/mm/aaaa` (dayfirst só para dd/mm).
7. Documento repetido: vale a última revisão decidida, ordenando por `data_revisao` (datas ausentes primeiro) e depois pela ordem no arquivo.
8. Pendentes = documentos só com revisões pendentes (sem nenhuma decidida).

### 6.2 Estimativa (`estimate_phi`)

Com `n` documentos revisados e `e` erros, prior Beta(a, b):

```text
a_post = e + a
b_post = (n - e) + b
phi    = a_post / (a_post + b_post)
intervalo = quantis [(1 - nivel)/2, 1 - (1 - nivel)/2] de Beta(a_post, b_post)
```

- `a <= 0` ou `b <= 0` -> `ValueError`.
- `source = "revisoes"` quando `n > 0`; senão `"prior"` (phi = a / (a + b) = 0,25 com Beta(1, 3)).

### 6.3 Precedência (`resolve_phi`)

`resolve_phi(cli_phi)` retorna `source = "cli"` com `cli_phi` limitado a [0, 1] quando informado (`--phi` de probability.py/outcome_reader.py); caso contrário lê o registro e estima.

### 6.4 CLI

```bash
python src/phi_estimator.py            # imprime a estimativa atual
python src/phi_estimator.py --init     # cria o registro vazio (não sobrescreve)
python src/phi_estimator.py --path <csv>
```

## 7. Parâmetros relevantes

| Parâmetro | Valor | Impacto |
| --- | --- | --- |
| PHI_PRIOR_ERRORS (a) | 1.0 | pseudo-contagem de erros do prior |
| PHI_PRIOR_NON_ERRORS (b) | 3.0 | pseudo-contagem de legítimos; Beta(1, 3) tem média 0,25 e peso de 4 revisões |
| PHI_CREDIBLE_LEVEL | 0.90 | nível do intervalo de credibilidade impresso |

Detalhes e justificativas em `doc_config_global.md`. Uso de phi no k cego: `doc_probability.md` (seção 4.9 e "Estimativa de phi").

## 8. Premissas e limitações

- A chave do documento é `(emp, no_doc)`, a mesma de `outcome_reader.DOC_KEY_COLUMNS`.
- O prior Beta(1, 3) reproduz o resultado inicial do piloto do projeto de referência contábil; aderência à base de pagamentos: [VERIFICAR COM AUTOR].
- Revisões pendentes não entram na estimativa; apenas são contadas.

## 9. Testes relacionados

| Arquivo de teste | Número de testes | Cobertura principal |
| --- | --- | --- |
| tests/test_phi_estimator.py | 14 | prior sem registro, parsing de `erro`, chave (emp, no_doc), registro sem `emp`, última revisão por data, datas ISO e dd/mm misturadas, `--init`, precedência do `--phi` |
