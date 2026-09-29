<!-- Tabelas de comandos: MD013 (80 colunas) desativado neste arquivo. -->
<!-- markdownlint-disable MD013 -->

# Argos Pagamentos: passo a passo de execução (v2)

Fluxo com treino e score separados, e contamination ajustada sem retreino:

```text
ingestão manual (SAP FBL1N, base de usuários, base de parceiros)
-> features -> embeddings -> Benford (treino)
-> treino dos 15 modelos (sem score) -> análise de contamination -> decisão de contamination
-> recalibração (sem retreino) -> score (15 modelos + Benford) -> probability -> outcome_reader
-> análise com IA -> planilha para a equipe
```

Princípios:

- A **ingestão** é manual: depende do SAP GUI aberto (Windows) e de planilhas Excel. Ela fica fora do `run_pipeline`.
- O **treino** lê só `painel_train` e `painel_test`. Ele nunca lê o `painel_score` e não grava output.
- O **score** lê só os artefatos do treino (`model_artifacts/`) e o `painel_score`. Ele nunca altera `model_artifacts/`.
- A **contamination** não entra no ajuste de nenhum modelo. Ela só define o limite de atípico: o quantil (1 − contamination) dos graus que o modelo deu no treino, que ficam guardados no artefato. Mudar a contamination exige recalibrar e pontuar, nunca retreinar.

Todos os comandos rodam na raiz do projeto, com o `.venv` ativo:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\activate
```

---

## 0. Configuração (`src/config.py`)

```python
START_TRAIN = "2024-01-01"   # início do treino
END_TRAIN   = "2025-12-31"   # fim do treino
START_SCORE = "2026-05-01"   # início do período a pontuar
END_SCORE   = "2026-05-31"   # fim do período a pontuar

VARIANTE = "DECOIPAG"        # variante da FBL1N usada pela ingestão
DATA_DE  = "2026-05-01"      # início da extração SAP
DATA_ATE = "2026-05-31"      # fim da extração SAP
```

| Parâmetro | O que faz |
| --- | --- |
| `TEST_HOLDOUT_MONTHS = 3` | Os últimos 3 meses do treino viram o `painel_test`. O modelo final é treinado com treino + teste; o teste também serve para os diagnósticos fora da amostra e para calibrar o KDE. |
| `FEATURE_HISTORY_LOOKBACK_DAYS = 365` | Histórico anterior ao treino, lido da base consolidada de pagamentos. Ele serve só para calcular `dias_ultimo`, `e_primeiro` e `log1p_var_median_3m`, sem entrar em nenhum painel. Se faltar histórico, só o começo do treino fica um pouco menos preciso. |
| `DOC_AUTO` | Tipos de documento tratados como lançamento automático. |
| `<MODELO>_CONTAMINATION` | Fração esperada de atípicos por modelo. Ajuste pelos passos 7 e 8, não à mão. |

Depois de editar o `config.py` à mão, regenere o JSON (o `probability.py` recusa um JSON dessincronizado):

```powershell
python src/convert_config2json.py
```

---

## 1. Ingestão (manual, sempre antes do pipeline)

A ingestão gera os três insumos do pipeline:

| Script | Arquivo gerado | Quem lê |
| --- | --- | --- |
| `src/ingestion.py` | `input/base_pagamentos_raw.parquet` (`RAW_PAYMENTS_PATH`) | `features`, `benford`, `base_bp`, `analyze_ia`, `export_xlsx` |
| `src/base_users.py` | `input/processed/base_users.parquet` (`BASE_USERS`) | `features` (deriva `area_depto` de `user2`) |
| `src/base_bp.py` | `input/processed/base_bp.parquet` (`BASE_BP_PATH`) | `analyze_ia`, `export_xlsx` |

O `run_pipeline full` confere, antes da etapa `features`, se `RAW_PAYMENTS_PATH` e `BASE_USERS` existem, e para com erro se faltar algum.

### 1.1 Pagamentos (SAP FBL1N)

Ajuste `VARIANTE`, `DATA_DE` e `DATA_ATE` no `config.py`. A janela do SAP deve estar aberta.

```powershell
python src/ingestion.py
```

Extrai a FBL1N, exporta `input/sap_fbl1n_<DATA_DE>_<DATA_ATE>.xlsx`, converte para parquet e consolida em `input/base_pagamentos_raw.parquet`. A chave de controle é o `record_hash` v2 (empresa, documento, ano, documento de compensação, destino, conta, montante, natureza e atribuição), que distingue as partidas de um mesmo documento: sem flag, só registros novos entram.

#### Migração de uma base com `record_hash` antigo (v1)

A base consolidada grava a versão do `record_hash` nos metadados; uma base antiga faz a ingestão parar com erro. Para recriá-la:

1. Renomeie (backup) ou remova `input/base_pagamentos_raw.parquet`.
2. Rode `python src/ingestion.py --import-parquet` uma vez para cada `input/sap_fbl1n_*.parquet`, escolhendo um arquivo por execução.
3. Confira o total de linhas da base nova contra a soma das extrações.

Os `id` da base recriada mudam: gere de novo tudo o que foi produzido a partir da base antiga (rode o pipeline completo).

| Comando | Para quê |
| --- | --- |
| `python src/ingestion.py --overwrite` | Upsert: registros com o mesmo `record_hash` são substituídos. |
| `python src/ingestion.py --fix` | O script avisa quando alguma linha não foi ingerida (desconsidere a linha do cabeçalho). Corrija as linhas no arquivo `*_skipped.xlsx` e rode este modo para anexá-las ao parquet do período. |
| `python src/ingestion.py --import-parquet` | Consolida na base um `sap_fbl1n_*.parquet` já extraído, sem o SAP aberto. |

### 1.2 Base de usuários

Adicione em `input/users/` o arquivo da ARH de empregados ativos no fim do mês (a data `dd.mm.aaaa` no nome do arquivo vira `valid_until`).

```powershell
python src/base_users.py
python src/base_users.py --squash
```

O primeiro comando associa `userid` à lotação `area_depto` (é possível escolher um intervalo de arquivos, ex.: `1 - 20`). O `--squash` remove duplicados e mantém só os registros que indicam mudança de cargo ou lotação.

### 1.3 Base de parceiros de negócio (BP)

```powershell
python src/base_bp.py
python src/base_bp.py --updatesap
```

O primeiro comando acrescenta à base os destinos novos da base de pagamentos. O `--updatesap` consulta a transação BP no SAP e preenche nome, termo e `cpf_cnpj` dos destinos pendentes. A guia do SAP deve estar em **Parceiro Geral**. É normal que alguns destinos fiquem vazios: não têm nome e `cpf_cnpj` no cadastro SAP.

---

## Opção A: pipeline orquestrado (`run_pipeline.py`)

Por padrão roda 2 processos × 2 threads, adequado para 4 núcleos e 16 GB. No score, LOF e kNN rodam depois dos demais, um por vez, com as 4 threads, porque o custo deles cresce com o número de threads; no treino entram no pool normal, para não esperarem o TCN. Depois de uma falha, os modelos ainda não iniciados são cancelados e os em execução são interrompidos (a menos que use `--continue-on-error`). Cada execução grava os logs por script e um `summary.json` em `log/run/<data_hora>/`.

O modo `full` começa em `features`: rode a ingestão (passo 1) antes.

### A1. Até a primeira decisão (embeddings)

```powershell
python src/run_pipeline.py full --to analyze_embedding
```

Roda as features (gera `painel_train`, `painel_test` e `painel_score`) e a análise do tamanho dos embeddings. Preencha a decisão (ver passo 3 da opção B).

### A2. Embeddings, Benford, treino e análise de contamination

```powershell
python src/run_pipeline.py full --from set_embedding --to analyze_contamination --decisions-embedding embedding_decisions_template_<data_hora>.json
```

Grava a decisão de embeddings, treina os embeddings, treina o Benford (`--train-only`) e os 15 modelos (`--train-only`, sem score) e roda a análise de contamination. O arquivo de decisão pode ser informado só pelo nome: ele é procurado em `output/analyze/`.

### A3. Decisão de contamination, recalibração, score e resultados

```powershell
python src/run_pipeline.py full --from set_contamination --decisions-contamination contamination_decisions_template_<data_hora>.json
```

Grava a contamination no config, recalibra os 12 modelos que a usam (segundos, sem retreino), pontua o período de score (15 modelos + Benford) e roda `probability`, `outcome_reader` e `export_xlsx`.

### Outros usos

| Comando | Para quê |
| --- | --- |
| `python src/run_pipeline.py plan` | Mostra o plano sem executar. |
| `python src/run_pipeline.py models --train-only` | Treina só os modelos (não exige o `painel_score`). |
| `python src/run_pipeline.py models --recalibrate` | Recalcula o limite dos 12 modelos com a contamination atual do config. |
| `python src/run_pipeline.py models --score-only` | Pontua com os artefatos existentes. |
| `python src/run_pipeline.py models --models lof,knn --workers 1 --threads-per-worker 4` | Roda só alguns modelos, com outro paralelismo. |
| `python src/run_pipeline.py full --from recalibrate` | Depois de mudar a contamination à mão: recalibra, pontua e gera os resultados. |
| `python src/run_pipeline.py full --score-only` | Só inferência (novo período): features do score, score, probability, outcome_reader e export_xlsx. Pula embeddings, treino, análise, decisão e recalibração. |
| `python src/run_pipeline.py full --train-only` | Vai até a recalibração; pula score, probability, outcome_reader e export_xlsx. |
| `--continue-on-error` | Não interrompe quando um modelo falha. Sem ela, os modelos pendentes são cancelados. |
| `--from <etapa> --to <etapa>` | Roda um trecho. Etapas: `features, analyze_embedding, set_embedding, train_embedding_ik, benford, models, analyze_contamination, set_contamination, recalibrate, score, probability, outcome_reader, export_xlsx`. |

---

## Opção B: script a script

### 1. Ingestão

Ver o passo 1 acima (`ingestion.py`, `base_users.py`, `base_bp.py`).

### 2. Features

```powershell
python src/features.py
```

Lê `input/base_pagamentos_raw.parquet` e `input/processed/base_users.parquet` e gera `input/processed/painel_train`, `painel_test` e `painel_score`, a régua do montante (`model_artifacts/ruler.json`, média e desvio do treino winsorizado por `tipo_doc`) e o `dict_iqr.json`.

### 3. Embeddings (decisão humana)

```powershell
python src/analyze_embedding.py
```

Gera em `output/analyze/` a análise, o relatório e `embedding_decisions_template_<data_hora>.json`. Preencha o template:

- `analyst`: seu login;
- `justification`: texto livre;
- `approved`: `true`;
- `ik_embedding_dim`: já vem com a sugestão.

```powershell
python src/set_embedding.py
python src/train_embedding_ik.py
```

O `set_embedding` grava a dimensão no config (no modo interativo, escolha os arquivos pela data). O `train_embedding_ik` gera `dict_destino_ik.json` e `dict_area_depto_ik.json`. Atenção à degeneração dos embeddings: a variância explicada acumulada (cumvar) de destinos e áreas deve ser representativa (acima de 0,55 pelo menos).

### 4. Benford (treino)

```powershell
python src/models/_benford.py --train-only
```

Grava a referência do período de treino, por empresa e `tipo_doc`, em `model_artifacts/result_benford.json`.

### 5. Treino dos modelos (sem score)

```powershell
python src/models/_iqr.py --train-only            # IQR não tem treino: não faz nada
python src/models/_mcd.py --train-only
python src/models/_copod.py --train-only
python src/models/_gmm.py --train-only
python src/models/_ecod.py --train-only
python src/models/_isoforest.py --train-only
python src/models/_hbos.py --train-only
python src/models/_benfordregression.py --train-only
python src/models/_kdeadaptive.py --train-only
python src/models/_knn.py --train-only
python src/models/_eif.py --train-only
python src/models/_lof.py --train-only
python src/models/_fastabod.py --train-only
python src/models/_autoencoder.py --train-only
python src/models/_tcnautoencoder.py --train-only
```

Cada modelo grava `model_artifacts/<modelo>.joblib|.pt` e `<modelo>_meta.json`, inclusive a distribuição de graus de referência usada pela análise e pela recalibração. Em paralelo: `python src/run_pipeline.py models --train-only`.

### 6. Análise de contamination

```powershell
python src/analyze_contamination.py
```

Lê a distribuição de referência guardada em cada artefato, sem ler painéis (roda em segundos). Gera em `output/analyze/`:

- `contamination_elbow_report_<data_hora>.html`: cotovelo por modelo, a regra do limite e um aviso quando o config difere do artefato. Modelo sem grupo de anomalias separado aparece como "fallback" e fica a critério do analista.
- `contamination_decisions_template_<data_hora>.json`: o template de decisão.

Para um modelo só: `python src/analyze_contamination_single.py --model <nome>`.

### 7. Decisão de contamination

Preencha o template:

- `analyst`: seu login;
- `decision_date`: data da decisão;
- `justification`: texto livre;
- `approved`: `true`;
- `contamination_new`: número, sem aspas.

```powershell
python src/set_contamination.py
```

Grava no `config.py`, regenera o `config.json` e registra o audit. No fim, mostra os comandos de recalibração.

### 8. Recalibração (sem retreino)

```powershell
python src/models/_mcd.py --recalibrate
python src/models/_copod.py --recalibrate
python src/models/_gmm.py --recalibrate
python src/models/_ecod.py --recalibrate
python src/models/_isoforest.py --recalibrate
python src/models/_hbos.py --recalibrate
python src/models/_benfordregression.py --recalibrate
python src/models/_kdeadaptive.py --recalibrate
python src/models/_knn.py --recalibrate
python src/models/_eif.py --recalibrate
python src/models/_lof.py --recalibrate
python src/models/_fastabod.py --recalibrate
```

Cada modelo lê só o próprio artefato e recalcula o limite com a contamination atual do config. Regrava payload e meta, com o histórico em `recalibration_history`. Se a contamination não mudou, não faz nada.

- IQR, Benford e os autoencoders não usam contamination: aceitam a flag sem fazer nada.
- Em paralelo: `python src/run_pipeline.py models --recalibrate`.

### 9. Score

```powershell
python src/models/_benford.py --score-only
python src/models/_<modelo>.py --score-only        # os 15 modelos
```

Pontua o `painel_score` com os artefatos e grava `output/<modelo>.parquet|.csv`. O Benford grava `output/benford.*` e `output/benford_score.json` (período de score comparado ao treino). Em paralelo: `python src/run_pipeline.py models --score-only`.

### 10. Resultados

```powershell
python src/probability.py
python src/outcome_reader.py
```

Calcula Wi, k e ScoreR por documento `(emp, no_doc)`. Com `--only-prints`, só mostra o resumo.

φ (fração de documentos sinalizados que são erro real) vem das revisões em `input/revisoes/revisoes_piloto.csv`:

- `python src/phi_estimator.py --init` cria o registro vazio, com as colunas `emp;no_doc;erro;data_revisao;analista;observacao` (documento = empresa + número).
- `python src/phi_estimator.py` mostra o φ atual e o intervalo.
- Sem revisões, φ = 0,25. `--phi <valor>` em `probability.py` e `outcome_reader.py` sobrepõe a estimativa.

### 11. Análise com IA e planilha para a equipe

```powershell
python src/outcome_reader.py --k <k>
python src/proxy.py --run "python src/analyze_ia.py"
python src/export_xlsx.py
```

- `outcome_reader --k` define quantos modelos precisam concordar para o documento ir à IA (veja a curva "cobertura cumulativa" que ele imprime).
- O `analyze_ia` usa o AWS Bedrock (token em `.env.local`: `AWS_BEARER_TOKEN_BEDROCK=...`) pelo proxy da rede e grava `output/analyze/analyze_ia_report_<periodo>.*`, com o motivo da LLM por documento. Ele enriquece cada pagamento com nome, `cpf_cnpj` e termo do destino (`base_bp.parquet`) e com os textos do pagamento (`base_pagamentos_raw.parquet`).
- O `export_xlsx` gera `output/relatorio_<periodo>.xlsx`, uma linha por pagamento, com os campos de `base_pagamentos_raw.parquet` e de `base_bp.parquet`.
- No `run_pipeline full`, a etapa `export_xlsx` roda no final e é pulada enquanto o `analyze_ia` não tiver rodado sobre o CSV atual.

---

## Versões de treino (guardar, retreinar sem score e restaurar)

Não há versionamento automático de artefatos: uma versão é uma cópia de `model_artifacts/` junto com o `config` usado no treino. A pasta `versoes/` não é versionada pelo git.

### Guardar a versão atual

```powershell
$v = "treino_2024-01_2025-12"          # nome da versão
New-Item -ItemType Directory -Force "versoes\$v" | Out-Null
Copy-Item -Recurse model_artifacts "versoes\$v\model_artifacts"
Copy-Item src\config.py, src\config.json "versoes\$v\"
Copy-Item output\analyze\*_decisions_*.json "versoes\$v\"   # decisões de embedding e contamination
```

- `model_artifacts/` contém tudo o que o score lê: os 15 modelos, `ruler.json`, `dict_iqr.json`, os dicionários IK (destino e área) e a referência do Benford.
- `config.py`/`config.json` guardam as contaminations e a dimensão dos embeddings daquele treino.
- Opcional: copie também `input\processed\painel_train.parquet` e `painel_test.parquet`.

### Treinar com outro período, sem score

Ajuste `START_TRAIN` e `END_TRAIN` no `src/config.py` (a base de pagamentos deve cobrir 365 dias antes do novo `START_TRAIN`) e rode:

```powershell
python src/convert_config2json.py
python src/run_pipeline.py full --train-only --to analyze_embedding
# preencher embedding_decisions_template_<data_hora>.json
python src/run_pipeline.py full --train-only --from set_embedding --to analyze_contamination --decisions-embedding embedding_decisions_template_<data_hora>.json
# preencher contamination_decisions_template_<data_hora>.json
python src/run_pipeline.py full --train-only --from set_contamination --decisions-contamination contamination_decisions_template_<data_hora>.json
```

O `--train-only` vai até a recalibração e pula score, `probability`, `outcome_reader` e `export_xlsx`. A etapa `features` também regrava o `painel_score`, mas nada é pontuado.

### Restaurar uma versão guardada

```powershell
Remove-Item -Recurse -Force model_artifacts
Copy-Item -Recurse "versoes\$v\model_artifacts" model_artifacts
Copy-Item "versoes\$v\config.py", "versoes\$v\config.json" src\
python src/run_pipeline.py full --score-only
```

O `config.py` restaurado traz o `START_SCORE`/`END_SCORE` daquela versão: ajuste o período de score se necessário e rode `python src/convert_config2json.py` antes do `--score-only`. Se a `base_users` mudou desde o treino, o `features` avisa (não interrompe).

---

## O que refazer em cada situação

| Situação | O que rodar |
| --- | --- |
| Novo período de score (mesmo treino) | Ajuste `START_SCORE`/`END_SCORE` e `DATA_DE`/`DATA_ATE`; rode a ingestão (passo 1), `python src/features.py --score-only` e os passos 9 e 10. Ou, após a ingestão, `python src/run_pipeline.py full --score-only`. |
| Mudar a contamination | Passos 6 a 10. Ou edite o config, rode `convert_config2json.py` e depois `python src/run_pipeline.py full --from recalibrate`. |
| Novo período de treino | Tudo, desde o passo 1. |
| Mudar parâmetros de modelo (exceto contamination) | Passo 5 para o modelo, depois os passos 6 a 10. |

Rodar 6 meses de uma vez ou mês a mês dá o mesmo resultado por linha: os limites são fixados no treino, o KDE pontua por (destino, área, mês) e o TCN usa como contexto as 23 linhas anteriores ao período de cada grupo (`input/processed/painel_score_context.parquet`, gerado pelo `features.py`). A exceção é o Benford, que por grupo precisa de 300 a 1000 pagamentos no período; com mais meses, menos grupos ficam "insuficiente".

O score usa os dicionários de embeddings do treino, e o `full --score-only` pula as etapas de embeddings. Destinos e áreas que não existiam no treino caem no vetor OOV (desconhecido); o AE e o TCN têm esse vetor treinado para isso.

Não rode `features.py` sem `--score-only` nem `train_embedding_ik.py` entre o treino e o score: isso troca a régua e os dicionários e invalida os artefatos (o score falha com a mensagem pedindo retreino).

---

## Testes

```powershell
python -m pytest
python tests/run_smoke_tests.py
python tests/run_unit_tests.py
```

A configuração do pytest (`pyproject.toml`) mede a cobertura de `src/` e grava o relatório HTML em `log/coverage_html/`. Os testes da ingestão usam SAP e `win32com` simulados, então rodam também fora do Windows.

---

## Tempos de referência e recursos

No `run_pipeline`, no score, LOF e kNN rodam sozinhos com 4 threads, depois dos demais modelos; no treino entram no pool. O total de threads é `--workers` × `--threads-per-worker`. Os tempos por etapa na base de pagamentos ainda não foram medidos: [VERIFICAR COM AUTOR].
