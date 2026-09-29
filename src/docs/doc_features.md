# doc_features.md

Última versão em: 28/09/2026

## 1. Identificação

- **Arquivo:** src/features.py
- **Tipo:** Pipeline de engenharia de features
- **Tempo de execução (benchmark):** [VERIFICAR COM AUTOR] - ainda nao ha medicao no log/pipeline_log.jsonl da versao atual (base de pagamentos com sinal por natureza e area_depto via base_users); os 4-6 min do argos_account foram medidos na base contabil e nao se aplicam diretamente

## 2. Objetivo

Gerar os paineis de treino/teste/score com transformacoes numericas e categoricas padronizadas para os detectores do ensemble, a partir da base de pagamentos consolidada pela ingestao.

## 3. Posicao no pipeline completo

ingestion.py / base_users.py -> features.py -> models/_*.py -> outcome_reader.py/probability.py/analyze_ia.py

Dependencias anteriores:

- `input/base_pagamentos_raw.parquet` (`paths.RAW_PAYMENTS_PATH`) disponivel, consolidado pela ingestao; deve conter desde START_TRAIN - FEATURE_HISTORY_LOOKBACK_DAYS (historico dos lookups).
- `input/processed/base_users.parquet` (`paths.BASE_USERS`) com `userid`, `area_depto` e `valid_until`, usado para derivar area_depto a partir de `user2`.

## 4. Dados de entrada

| Arquivo | Colunas lidas | Motivo |
| --- | --- | --- |
| input/base_pagamentos_raw.parquet (`RAW_PAYMENTS_PATH`) | LOAD_COLUMNS: id, emp, data_lancto, no_doc, destino, mont_mi, natureza, tipo_doc, user2 | Base consolidada para construir paineis e dicionarios de referência; as linhas anteriores a START_TRAIN (historico de FEATURE_HISTORY_LOOKBACK_DAYS dias) so alimentam os lookups e nao entram em nenhum painel |
| input/processed/base_users.parquet (`BASE_USERS`) | userid, area_depto, valid_until | Lotacao (area_depto) do usuario `user2` na vigencia da data do pagamento; a base de pagamentos nao traz a lotacao |

## 5. Saídas produzidas

| Arquivo | Conteúdo |
| --- | --- |
| input/processed/painel_train.parquet | Painel de treino (START_TRAIN <= data_lancto <= END_TRAIN - TEST_HOLDOUT_MONTHS meses) com as colunas TRAIN_COLS: id, emp, data_lancto, no_doc, destino, mont_mi, mont_mi_z, mont_mi_w, mont_mi_wz, tipo_doc, tipo_doc_hot, area_depto, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m. mont_mi e mont_mi_z sao usados pelos modelos; mont_mi_w/mont_mi_wz sao so referencia |
| input/processed/painel_test.parquet | Particao temporal de teste: ultimos TEST_HOLDOUT_MONTHS meses do periodo de treino (data_lancto > cutoff), mesmas colunas do painel_train. Entra no ajuste final dos modelos junto com o treino; os diagnosticos fora da amostra usam modelos auxiliares ajustados so no painel_train |
| input/processed/painel_score.parquet | Painel de score (SCORE_COLS, sem mont_mi_w/mont_mi_wz): mont_mi e mont_mi_z com a mesma regua do treino e as mesmas features de inferencia |
| input/processed/painel_score_context.parquet | Contexto do TCN no score (contrato C2; `paths.PANEL_SCORE_CONTEXT_PATH`): para cada grupo (emp, destino, area_depto) presente no painel_score, as ultimas TCN_CONTEXT_ROWS = 23 linhas com data_lancto < START_SCORE e mont_mi nao nulo disponiveis na base, com as MESMAS colunas (SCORE_COLS) e calculos do painel_score, ordenadas como o TCN ordena (chaves como str, data_lancto, id como str). Gravado nos modos normal e --score-only; linhas de contexto nunca sao pontuadas |
| model_artifacts/dict_iqr.json | `feature = "mont_mi"`: limites IQR do montante BRUTO (ja com sinal por natureza) por (destino, area_depto, sign) em `rows` + fallback por (tipo_doc, sign) em `rows_tipo_doc`; cada linha traz n, q1, q3, iqr, lower_bound, upper_bound, avg, median |
| model_artifacts/ruler.json | Regua de padronizacao: mean/std de mont_mi_w so no painel_train (`feature`, `mean`, `std`, `applied_to`, `fit_panel`) e, informativo, os cortes de winsorizacao por tipo_doc (`winsorization`, lista `tipo_doc` com `tipo_doc`, `lower`, `upper`, `n`, mais `global`) e `base_users_sha256` (sha256 dos bytes de base_users.parquet no treino, para detectar drift no score) |

## 6. Funcionamento

1. Carrega a base parquet lendo apenas LOAD_COLUMNS; se alguma coluna de LOAD_COLUMNS estiver ausente, falha com `KeyError` listando as ausentes e pedindo para rodar a ingestao (src/ingestion.py) novamente (`_validate_load_columns`). Valida data_lancto: aceita "YYYY-MM-DD" e "YYYY-MM-DD HH:MM[:SS[.fff]]" (horario descartado); qualquer data invalida (NaT) interrompe a execucao aqui, antes dos lookups, com `ValueError` listando ate 5 exemplos (id e valor original). Em seguida, na mesma etapa:
   - aplica o sinal por natureza (`_apply_natureza_sign`): a ingestao grava mont_mi em valor absoluto e o sinal em `natureza` (1 = montante negativo no SAP); mont_mi = -|mont_mi| quando natureza = 1, senao |mont_mi|. natureza nula ou fora de {0, 1} gera `ValueError` com ate 5 exemplos. `natureza` e removida apos o uso;
   - carrega a base_users (`_load_base_users`): userid com strip + upper (`_user_key`), descarta linhas sem userid/valid_until e, para cada (userid, valid_until) repetido, mantem a ULTIMA linha na ordem do arquivo (a gravada mais recentemente), tornando o `merge_asof` deterministico; linhas descartadas, pares e pares com area_depto divergente sao registrados (aviso quando > 0);
   - calcula o sha256 dos bytes de base_users.parquet (`_file_sha256`), gravado no ruler.json pelo treino e comparado no score;
   - deriva area_depto de user2 x base_users (`_attach_area_depto_from_users`): user2 com strip + upper (vazio -> NA), a mesma chave de userid; para cada (user2, data_lancto) usa a primeira vigencia com valid_until >= data_lancto (`merge_asof` forward) e, sem vigencia posterior, a ultima anterior (backward). Usuario sem vigencia ou user2/data nulos ficam sem area e recebem AUTO; a taxa de linhas com user2 preenchido sem vigencia (que vao para AUTO) e logada. `user2` e removida e area_depto e normalizado uma unica vez (strip; nulo/vazio -> AUTO; dtype category em memoria, string nos paineis gravados);
   - normaliza tipo_doc uma unica vez (`_tipo_doc_key`): strip/upper; nulo/vazio -> "AUTO" (categoria legitima, como area_depto). E a chave de fallback do dict_iqr, da winsorizacao e da estratificacao dos modelos;
   - conta as linhas anteriores a START_TRAIN (historico) e avisa se nao houver nenhuma (base sem o historico: lookups censurados a esquerda).
2. Ordena a base UMA vez por (area_depto, destino, data_lancto, no_doc, id) (`_sorted_lookup_frame`, compartilhada pelos dois lookups) e constroi o lookup de dias_ultimo/e_primeiro por (area_depto, destino) nessa ordem - o desempate final por id torna o resultado independente da ordem de leitura do parquet.
3. Constroi lookup log1p_var_median_3m: variacao relativa de |mont_mi| a mediana de |mont_mi| dos 92 dias ANTERIORES do mesmo grupo e do MESMO SINAL (so o passado; ver secao 8). Janela vetorizada: start/end por `searchsorted` numa chave (subgrupo, dia) e o mesmo kernel `rolling.median` (BaseIndexer), bit a bit igual ao `groupby(...).rolling("92D", closed="neither").median()` por (grupo, sinal).
4. Build train/test:
   - filtra START_TRAIN..END_TRAIN (historico fora) e anexa os lookups por alinhamento de indice (equivalente ao merge por id, que e unico)
   - descarta linhas com mont_mi nulo e loga a contagem (mesma politica do score; ver 6.3)
   - salva dict_iqr.json sobre mont_mi BRUTO (com sinal) do periodo de treino inteiro (painel_train + painel_test, coerente com o ajuste final dos modelos em train+test); tipo_doc ja vem normalizado por `_tipo_doc_key`, a mesma chave dos paineis lida por `_iqr.py` no score
   - faz split temporal (ver 6.2): cutoff = END_TRAIN - TEST_HOLDOUT_MONTHS meses; painel_train = data_lancto <= cutoff; painel_test = data_lancto > cutoff; loga o cutoff e as contagens treino/teste por tipo_doc; painel vazio gera ValueError
   - calcula os cortes de winsorizacao (p1/p99 por tipo_doc) SO no painel_train e os aplica ao painel_train e ao painel_test (mont_mi_w); tipo_doc ausente do painel_train usa o corte global do painel_train (contagem logada)
   - salva ruler.json (mean/std de mont_mi_w so do painel_train e `base_users_sha256`) e gera, nos dois paineis, mont_mi_z (bruto) e mont_mi_wz (referencia) com essa regua
5. Build score:
   - filtra START_SCORE..END_SCORE, anexa os lookups e descarta mont_mi nulo (contagem logada)
   - padroniza mont_mi bruto com o ruler.json do treino para gerar mont_mi_z (mesma coluna dos paineis de treino/teste)
   - drift da base_users (normal e score-only): se o ruler.json tiver `base_users_sha256` e o sha256 atual diferir, emite aviso (nao falha: a base_users e atualizada mensalmente); ruler.json sem a chave nao e comparado
   - loga o % de linhas do painel_score cuja area_depto nao aparece no painel_train (le so a coluna area_depto de painel_train.parquet; sem esse arquivo o item nao e logado)
   - grava tambem painel_score_context.parquet (`build_score_context`, contrato C2): por grupo TCN (emp, destino, area_depto) do painel_score, as ultimas TCN_CONTEXT_ROWS linhas anteriores a START_SCORE (mont_mi nao nulo), com os mesmos lookups, regua, datas ciclicas e tipo_doc_hot, na ordem do TCN. Preselecao por codigos inteiros (so linhas com menos de 23 linhas estritamente posteriores no grupo) e desempate por id como str so nesse subconjunto. O TCN le esse arquivo no score para completar as primeiras janelas de cada grupo; sem historico o arquivo sai vazio (mesmas colunas)
6. Aplica features finais (sin_data, cos_data, tipo_doc_hot) e grava paineis parquet.
7. Loga cada etapa, aviso e erro de validacao como evento JSON no pipeline_log.jsonl (nunca texto puro); avisos tambem vao para o stdout e erros para o stderr.

## 6.1 Modo score-only

`python src/features.py --score-only` (ou `main(score_only=True)`) executa apenas as etapas 1, 2, 3 e 5: gera `painel_score.parquet` e `painel_score_context.parquet` com o `ruler.json` existente em `model_artifacts/`, sem recalcular `ruler.json` nem `dict_iqr.json` e sem reescrever `painel_train`/`painel_test`. Se `ruler.json` nao existir, falha com `FileNotFoundError` antes de ler a base. Os lookups continuam calculados na base completa porque `dias_ultimo` e `log1p_var_median_3m` dependem do historico anterior ao periodo de score. E o modo a usar para pontuar um periodo novo com modelos ja treinados (`src/models/_<m>.py --score-only`).

## 6.2 Split temporal train/test

```text
cutoff      = END_TRAIN - TEST_HOLDOUT_MONTHS meses   (pd.DateOffset; fim de mes se END_TRAIN for fim de mes)
painel_train = linhas com START_TRAIN <= data_lancto <= cutoff
painel_test  = linhas com cutoff < data_lancto <= END_TRAIN
```

Exemplo: END_TRAIN = 2025-12-31 e TEST_HOLDOUT_MONTHS = 3 (valores atuais de config.py) -> cutoff = 2025-09-30; um pagamento de 30/09/2025 vai para o painel_train e um de 01/10/2025 vai para o painel_test. Com END_TRAIN = 2025-06-30 e 1 mes, o cutoff e 2025-05-31 (e nao 2025-05-30): o painel_test contem meses inteiros.

Motivos do split temporal:

- medir deriva: o painel_test reproduz a situacao real de uso (modelo ajustado no passado, pontuando meses seguintes), permitindo comparar a taxa de alertas e o threshold fora da amostra com os do treino;
- janelas temporais: um split aleatorio espalharia linhas vizinhas de uma mesma serie entre treino e teste, quebrando as janelas deslizantes do TCN autoencoder; com o corte por data cada painel contem series continuas.

Regras: painel_train ou painel_test vazio gera `ValueError` explicativo (revisar START_TRAIN/END_TRAIN/TEST_HOLDOUT_MONTHS); data_lancto nula tambem gera `ValueError`. Os cortes de winsorizacao e a regua (`ruler.json`) sao calculados so no painel_train (meses mais antigos) e aplicados ao painel_test: nada do painel_test influencia o painel_train. `dict_iqr.json` continua no periodo de treino inteiro. O split nao e estratificado; as contagens por tipo_doc sao apenas logadas (`por_tipo_doc`).

## 6.3 Politicas de dados ausentes

- mont_mi nulo: a linha e descartada no treino (antes do dict_iqr e do split) e no score, com a contagem logada nos dois (evento JSON; aviso no stdout quando > 0). Sem montante nao ha mont_mi_z nem sinal, e a mesma regra nos dois lados evita pontuar linhas de um tipo que o treino nunca viu.
- natureza nula ou fora de {0, 1}: erro (`ValueError`) na etapa 1, sem fallback.
- tipo_doc nulo/vazio vira "AUTO" na etapa 1 (grupo proprio na winsorizacao e no fallback do dict_iqr); como "AUTO" nao pertence a DOC_AUTO, recebe tipo_doc_hot = 0.
- user2 nulo/vazio ou sem vigencia na base_users: area_depto = AUTO (taxa logada).
- (userid, valid_until) duplicado na base_users: fica a ultima linha do arquivo (descarte logado).
- coluna de LOAD_COLUMNS ausente na base de entrada: erro (`KeyError`) na etapa 1, sem fallback.
- data_lancto invalida: erro na etapa 1 (ver secao 6).

## 7. Parâmetros relevantes

- START_TRAIN, END_TRAIN, START_SCORE, END_SCORE.
- IQR_MULTIPLIER.
- DOC_AUTO.
- TEST_HOLDOUT_MONTHS (default 3): tamanho, em meses, do painel_test ao final do periodo de treino.
- FEATURE_HISTORY_LOOKBACK_DAYS (default 365): historico anterior a START_TRAIN que a base consolidada deve conter para os lookups (features.py apenas avisa se a base nao o tiver).
- TCN_AUTOENCODER_CONFIG.sequence_length: define TCN_CONTEXT_ROWS = sequence_length - 1.
- Constantes do modulo: VAR_MEDIAN_WINDOW_DAYS = 92, WINSOR_LOWER_QUANTILE = 0.01, WINSOR_UPPER_QUANTILE = 0.99, MAX_ERROR_EXAMPLES = 5, LOOKUP_KEYS = (area_depto, destino), TCN_GROUP_KEYS = (emp, destino, area_depto).

## 7.1 Padrão de serializacao e compressão

- Parquet: compressão snappy para painel_train, painel_test e painel_score.
- CSV: nao aplicavel neste script.
- joblib: nao aplicavel neste script.

## 8. Cálculo das features — formulas e exemplos numericos

### mont_mi (sinal por natureza)

**O que representa:** valor do pagamento em BRL com o sinal SAP. A ingestao grava o modulo; features.py aplica o sinal.

**Formula:**

```text
mont_mi = -|mont_mi| se natureza = 1, senao |mont_mi|
```

**Casos extremos:** natureza invalida interrompe a execucao; mont_mi nulo e descartado depois (ver 6.3).
**Consumida por:** dict_iqr (sinal e limites), lookups (sinal e |mont_mi|), mont_mi_w/mont_mi_z.

### area_depto

**O que representa:** lotacao do usuario `user2` na data do pagamento, obtida da base_users.

**Regra:** primeira vigencia com valid_until >= data_lancto; sem ela, ultima vigencia anterior; sem nenhuma, AUTO.
**Consumida por:** lookups (grupo (area_depto, destino)), dict_iqr, embeddings e segmentacao dos modelos.

### mont_mi_w

**O que representa:** versão winsorizada de mont_mi, mantida nos paineis de treino/teste como referencia e como base da regua. Os modelos NAO a usam como feature (usam mont_mi_z).

**Formula:**

```text
mont_mi_w = clip(mont_mi, q01_grupo, q99_grupo)
grupo = tipo_doc normalizado (nulo/vazio ja virou "AUTO")
q01_grupo, q99_grupo calculados SO no painel_train; aplicados ao painel_train e ao painel_test
tipo_doc ausente do painel_train -> q01/q99 globais do painel_train
```

**Exemplo simbolico:**

```text
se mont_mi = V, q01_grupo = L e q99_grupo = U,
mont_mi_w = min(max(V, L), U)
```

**Casos extremos:** mont_mi nulo e descartado antes (ver 6.3).
**Consumida por:** regua (ruler.json) e mont_mi_wz; nenhum modelo.

### mont_mi_wz

**O que representa:** padronizacao z-score de mont_mi_w com regua do treino (referencia; so nos paineis de treino/teste).

**Formula:**

```text
mont_mi_wz = (mont_mi_w - mean_train) / std_train
```

**Exemplo simbolico:**

```text
se mont_mi_w = W, mean_train = mu e std_train = sigma,
mont_mi_wz = (W - mu) / sigma
```

**Casos extremos:** se std_train invalido ou zero, código fixa std_train = 1.0.
**Consumida por:** nenhum modelo (referencia).

### mont_mi_z

**O que representa:** padronizacao de mont_mi BRUTO com a regua aprendida no painel_train (media e desvio de mont_mi_w). E a MESMA coluna nos tres paineis (treino, teste e score) e a coluna de montante de todos os modelos: o modelo ve as caudas naturais do montante ja no treino, e a `contamination` fica calibrada na mesma escala em que o score e calculado.

**Formula:**

```text
mont_mi_z = (mont_mi - mean_train) / std_train
```

**Exemplo simbolico:**

```text
se mont_mi = V, mean_train = mu e std_train = sigma,
mont_mi_z = (V - mu) / sigma
```

**Casos extremos:** no score, std_train invalido na regua gera ValueError; no treino a regua ja sai com std_train = 1.0 nesse caso.
**Consumida por:** todos os modelos que usam o montante como feature, no treino e no score (o IQR usa mont_mi bruto + limites do dict_iqr).

### sin_data e cos_data

**O que representam:** codificacao ciclica do dia do ano para sazonalidade.

**Formula:**

```text
dias_no_ano = 366 se ano bissexto, senao 365
angle = 2*pi*(day_of_year - 1)/dias_no_ano
sin_data = sin(angle)
cos_data = cos(angle)
```

**Exemplo simbolico:**

```text
para day_of_year = d num ano de N dias:
sin_data = sin(2*pi*(d-1)/N)
cos_data = cos(2*pi*(d-1)/N)
01/jan -> angle = 0; 31/dez -> angle = 2*pi*(N-1)/N (um passo diario antes de 01/jan)
```

**Justificativa técnica (período 365 vs período 3):**
sin_data e cos_data calculados sobre o dia do ano (período 365) sao superiores a codificacao por mes no trimestre (período 3) por tres razoes objetivas:

1. Preservam granularidade diaria: cada dia tem coordenadas unicas, enquanto a codificacao trimestral atribui coordenadas identicas a todos os dias de janeiro, fevereiro e marco, independentemente do dia.
2. Mantem a sazonalidade anual completa: janeiro e abril tem coordenadas distintas no dia do ano, mas coordenadas identicas na codificacao trimestral, o que faz o modelo perder a capacidade de distinguir 1T de 2T de 3T de 4T.
3. A codificacao trimestral tem um defeito estrutural com período 3: sin(2*pi*1/3) = sin(2*pi*2/3) ~ 0.866, fazendo com que mes 1 e mes 2 do trimestre tenham seno identico e difiram apenas no cosseno.

**Casos extremos:** datas invalidas interrompem a execucao na etapa 1; valores ficam em [-1, 1].
**Consumidas por:** modelos baseados em padrão temporal.

### tipo_doc_hot

**O que representa:** flag binaria de tipo_doc pertencente a DOC_AUTO (tipos de documento automaticos, config.py).

**Formula:**

```text
tipo_doc_hot = 1 se upper(strip(tipo_doc)) em DOC_AUTO, senao 0
```

**Exemplo simbolico:**

```text
tipo_doc = t
tipo_doc_hot = I(t em DOC_AUTO)
```

**Casos extremos:** tipo_doc nulo/vazio ja virou "AUTO" na etapa 1 e, como "AUTO" nao esta em DOC_AUTO, recebe 0; tokens nao mapeados viram 0.
**Consumida por:** varios modelos (incluindo isoforest).

### dias_ultimo

**O que representa:** diferenca em dias para o pagamento anterior do mesmo (area_depto, destino).

**Formula:**

```text
dias_ultimo = data_lancto_atual - data_lancto_anterior_do_grupo
```

**Exemplo simbolico:**

```text
se data_atual = D_t e anterior = D_{t-1},
dias_ultimo = (D_t - D_{t-1}).days
```

**Casos extremos:** primeiro registro do grupo fica NaN. Linhas da mesma data seguem a ordem (no_doc, id): a primeira recebe o intervalo ate a data anterior e as seguintes 0. O historico de FEATURE_HISTORY_LOOKBACK_DAYS dias antes de START_TRAIN evita que o 1o pagamento de cada par no inicio do treino seja tratado como primeiro.
**Consumida por:** modelos com sensibilidade a ritmo/frequência.

### e_primeiro

**O que representa:** indicador de primeiro evento no grupo (area_depto, destino).

**Formula:**

```text
e_primeiro = 1 se nao existe data anterior no grupo; senao 0
```

**Exemplo simbolico:**

```text
e_primeiro = I(prev_date is NaN)
```

**Casos extremos:** sempre inteiro nullable no lookup, convertido conforme consumo.
**Consumida por:** modelos com feature de inicio de histórico.

### log1p_var_median_3m

**O que representa:** variação relativa assinada do modulo do valor atual em relacao a mediana do HISTORICO de 92 dias do grupo (area_depto, destino), comparando valores negativos com negativos e nao negativos com nao negativos (sinal dado por natureza).

**Formula:**

```text
sinal = mont_mi >= 0 ou mont_mi < 0   (mesma regra do dict_iqr)
M = mediana(|mont_mi| das linhas do grupo e do MESMO sinal com data em (data_lancto - 92 dias, data_lancto))
r = (|mont_mi| - M) / M
log1p_var_median_3m = sign(r) * log1p(|r|)
```

A janela exclui a propria linha e as demais da mesma data (equivale a groupby((grupo, sinal)).rolling("92D", closed="neither")): so o passado entra, e o resultado nao depende da ordem de leitura. Implementacao vetorizada (uma ordenacao compartilhada com dias_ultimo; limites da janela por searchsorted; mesmo kernel rolling.median), bit a bit igual a essa referencia.

**Exemplo simbolico:**

```text
se |mont_mi| = V e mediana historica do mesmo sinal = M,
r = (V - M)/M
V = M -> 0; V = 2M -> log1p(1) = 0.693; V = 0 -> -log1p(1)
```

**Casos extremos:** sem historico do mesmo sinal na janela (primeira linha do grupo/sinal, ou nenhuma linha nos 92 dias anteriores) ou M = 0 -> NaN. Os modelos preenchem NaN com 0.0, que nesta formula significa "sem variacao" (valor igual a mediana), um valor neutro. mont_mi NaN nao entra na mediana e fica NaN.

**Por que por sinal:** com M = mediana de mont_mi COM sinal e r = (x - M)/|M|, pares com valores dos dois sinais teriam M perto de zero e a feature explodiria (ou viraria NaN com M = 0); separar por sinal e usar |mont_mi| evita esse efeito.
**Consumida por:** detectores com foco em variação relativa (ex.: isoforest).

### 8.1 Exemplos numericos

Snapshot operacional com registros reais da base de pagamentos (regua `ruler.json`, amostra de output): [VERIFICAR COM AUTOR] - os exemplos reais do argos_account sao da base contabil e nao foram reproduzidos aqui.

Exemplo de calculo deterministico (sem dados reais), para um pagamento de `01/05/2026` (inicio de START_SCORE):

- `day_of_year = 121` (2026 nao e bissexto: 365 dias).
- `angle = 2*pi*(121 - 1)/365 = 2.06570475852`.
- `sin_data = sin(angle) = 0.88001220397` e `cos_data = cos(angle) = -0.47495107207`.

tipo_doc_hot com o DOC_AUTO atual de config.py:

- `tipo_doc = "RP"` -> `1` (token presente em DOC_AUTO).
- `tipo_doc = "FB"` -> `0` (token fora de DOC_AUTO).
- `tipo_doc` nulo/vazio -> `"AUTO"` -> `0`.

## 9. Testes relacionados

| Arquivo de teste | Cobertura principal |
| --- | --- |
| tests/test_features.py (74 testes) | Normalização (strip de area_depto, tipo_doc), sinal por natureza, area_depto via user2 x base_users (strip + upper nos dois lados, dedup keep last de (userid, valid_until), taxa sem vigencia logada), colunas ausentes -> KeyError, sha256 da base_users no ruler.json e aviso de drift no score, % de area_depto nova no score, codificacao ciclica (31/12/2024 != 01/01/2025, ano bissexto), winsorizacao so no painel_train (grupos por tipo_doc), contrato de montante (mont_mi/mont_mi_z com a mesma regua nos tres paineis), lookups (so o passado, mesma data fora da mediana, mediana por sinal/abs(mont_mi), independencia da ordem de leitura, janela vetorizada igual ao groupby.rolling), contexto do TCN no score, historico antes de START_TRAIN fora dos paineis, mont_mi nulo descartado e logado, validacao de datas, eventos so em JSON, dict_iqr sobre mont_mi bruto, modo score-only e split temporal. Suite portada do argos_account e em adaptacao: conferir a lista final de casos no arquivo [VERIFICAR COM AUTOR] |
