# doc_drift_monitor.md

Última versão em: 24/04/2026

---

## 1. Identificação

- **Arquivo:** `src/dashboard/drift_monitor.py` *(a implementar)*
- **Tipo:** Módulo de monitoramento de distribuição (Data Drift Detection)
- **Posição no pipeline:** executado sob demanda, após a geração de `painel_train.parquet` e `painel_fit.parquet` (pós-`features.py`), antes ou em paralelo à etapa de Pontuação
- **Invocado por:** `src/dashboard/pages/04_drift.py` — Aba 4 do dashboard Argos

---

## 2. Definição do Problema

### 2.1 O que é drift de dados

Drift de dados ocorre quando a distribuição estatística dos dados observados em tempo de inferência (período `START_FIT..END_FIT`, denominado *fit*) diverge da distribuição observada durante o treinamento dos modelos (período `START_TRAIN..END_TRAIN`, denominado *train*). Esta divergência invalida a premissa central dos detectores de anomalia: que a distribuição normal de referência aprendida no treino permanece estacionária no momento da pontuação.

### 2.2 Consequência prática

Os 16 detectores do ensemble aprenderam fronteiras de decisão e distribuições de referência sobre o painel de treino. Se a distribuição do painel de fit diferir substancialmente, os limiares de contaminação calibrados deixam de ser válidos, o que pode produzir:

- **Inflação de falsos positivos**: comportamento rotineiro do período fit classificado como anômalo por ser distribucionalmente diferente do treino.
- **Deflação de falsos positivos**: comportamentos genuinamente anômalos mascarados por uma mudança estrutural na distribuição base (p.ex. mudança de volume ou sazonalidade intensa).

### 2.3 Escopo de análise

O monitoramento é realizado em dois níveis, que são **complementares** e não substitutos:

| Nível | Descrição | Raciocínio |
|---|---|---|
| **Global** | Toda a base train vs. toda a base fit | Detecta mudanças estruturais amplas |
| **Por célula** `area_depto × destino` | Subconjunto de train vs. subconjunto de fit para cada par | Detecta mudanças localizadas que se cancelam no agregado global |

O nível de célula é o mais relevante operacionalmente: uma célula com drift intenso mas baixo volume pode passar despercebida na visão global, porém gerar distorções específicas para aquela unidade de negócio.

---

## 3. Features Monitoradas

Derivadas de `FIT_COLS` em `features.py`, excluídas colunas de identificação (`id`, `no_doc`, `data_lancto`, `emp`):

| Feature | Tipo | Natureza | Observações |
|---|---|---|---|
| `mont_mi_z` | float64 | Contínua | z-score de `mont_mi` usando régua do treino (`ruler.json`). Drift aqui indica que valores brutos do fit saíram do regime de treino. |
| `log1p_var_median_3m` | float64 | Contínua | Variação relativa log1p de janela 92 dias. Sensível a mudanças de padrão temporal. |
| `tipo_doc_hot` | float32 | Discreta/binária codificada | Proporção de tipos automáticos. |
| `sin_data` | float32 | Contínua em [-1, 1] | Componente sazonal senoidal. Drift indica calendário diferente (feriados, mês atípico). |
| `cos_data` | float32 | Contínua em [-1, 1] | Componente sazonal cossenoidal. Idem. |
| `dias_ultimo` | float32 | Contínua positiva | Dias desde o último lançamento no grupo. |
| `e_primeiro` | float32 | Binária {0, 1} | Indicador de primeiro lançamento. |
| `tipo_doc` | categoria | Categórica nominal | Tipo de documento SAP. |
| `area_depto` | categoria | Categórica nominal | Departamento solicitante. Novas categorias são OOV. |
| `destino` | categoria | Categórica nominal | Destinatário. Novas categorias são OOV. |

> `mont_mi_wz` (presente no train) e `mont_mi_z` (presente no fit) representam a mesma grandeza econômica padronizada — a comparação deve ser feita entre essas colunas correspondentes, não entre versões não comparáveis.

---

## 4. Métricas e Fundamentação Matemática

### 4.1 PSI — Population Stability Index

#### Definição formal

O PSI mede a divergência de distribuição entre uma distribuição de referência $P$ (train) e uma distribuição de monitoramento $Q$ (fit) sobre uma partição discreta de $B$ bins:

$$\text{PSI}(P \| Q) = \sum_{i=1}^{B} \left( q_i - p_i \right) \cdot \ln\!\left( \frac{q_i}{p_i} \right)$$

onde $p_i = P(X \in \text{bin}_i)$ e $q_i = Q(X \in \text{bin}_i)$.

#### Relação com divergência de Kullback-Leibler

O PSI é a soma simétrica das divergências KL em ambas as direções:

$$\text{PSI}(P \| Q) = D_{\text{KL}}(Q \| P) + D_{\text{KL}}(P \| Q)$$

Esta simetria é a razão pela qual o PSI é preferível à KL pura em monitoramento: não é direcional, tratando referência e monitoramento simetricamente.

> **Referência:** Anderson, R. (2007). *The Credit Scoring Toolkit*. Oxford University Press. Cap. 13 — Population Stability. A fórmula PSI é derivada formalmente como medida de divergência simétrica de Jeffrey (1946) aplicada a distribuições discretizadas.

#### Construção dos bins

Os bins são definidos **exclusivamente sobre o conjunto de treino**, usando quantis empíricos com $B = 10$ intervalos equiprováveis (decis). Esta escolha é matematicamente necessária: definir bins sobre o fit ou sobre a união train+fit contaminaria a referência.

Suavização de Laplace para evitar $\ln(0)$: qualquer bin com $p_i = 0$ ou $q_i = 0$ recebe adição de $\varepsilon = 1 / (2N)$ antes do cálculo (onde $N$ é o número de observações do conjunto com o bin vazio), garantindo que o PSI permaneça finito.

#### Thresholds por nível de análise

Os thresholds abaixo são calibrados às referências seminais, com distinção entre análise global e por célula — esta última com tolerância maior pela menor cardinalidade amostral.

| PSI | Nível global | Nível célula |
|---|---|---|
| $< 0{,}05$ | Estável ✅ | Estável ✅ |
| $[0{,}05;\, 0{,}10)$ | Atenção ⚠️ | Estável ✅ |
| $[0{,}10;\, 0{,}25)$ | Investigar 🔶 | Atenção ⚠️ |
| $\geq 0{,}25$ | Alarme 🔴 | Investigar 🔶 |

> **Referência dos thresholds:** Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley. Capítulo 6. Os limites 0,10 e 0,25 são estabelecidos explicitamente na literatura de scorecards como indicadores de necessidade de re-calibração e re-treino, respectivamente.

#### Aplicação por tipo de feature

- **Numéricas contínuas:** bins por decis do train sobre os valores da feature.
- **Binárias (`e_primeiro`):** 2 bins naturais {0, 1}.
- **Categóricas (`tipo_doc`, `area_depto`, `destino`):** cada categoria é um bin. O PSI categórico coincide com a simetria Jeffrey sobre o espaço de categorias — matematicamente equivalente ao PSI numérico com bins naturais.

---

### 4.2 KS — Estatística de Kolmogorov-Smirnov de Duas Amostras

#### Definição formal

Dadas duas amostras $X_1, \ldots, X_m$ (train) e $Y_1, \ldots, Y_n$ (fit) com funções de distribuição empírica $\hat{F}_m$ e $\hat{G}_n$, a estatística KS é:

$$D_{m,n} = \sup_{x \in \mathbb{R}} \left| \hat{F}_m(x) - \hat{G}_n(x) \right|$$

#### Por que usar a estatística e não o p-valor

Com $m \approx 2{,}5 \times 10^6$ (treino) e $n$ da ordem de $10^5{-}10^6$ (fit de um mês), o teste KS tem potência assintótica próxima de 1 para qualquer diferença detectável entre distribuições. O resultado prático é que o p-valor será virtualmente sempre $< 0{,}001$ mesmo para desvios economicamente irrelevantes — o p-valor perde seu significado como critério de decisão neste regime amostral.

A estatística $D_{m,n}$ preserva interpretação direta: representa a **maior distância absoluta entre as duas CDFs empíricas**, que é uma grandeza econômica interpretável independentemente do tamanho amostral.

> **Fundamentação:** Hodges Jr., J.L. (1958). The significance probability of the Smirnov two-sample test. *Arkiv för Matematik*, 3(5), 469–486. Demonstra que $D_{m,n}$ é consistente e converge a 0 sob hipótese nula, com distribuição limite de Kolmogorov. Para grandes amostras, o p-valor converge a 0 sob qualquer alternativa fixada, tornando-o não informativo como critério prático.

#### Thresholds da estatística $D$

| $D_{m,n}$ | Interpretação |
|---|---|
| $< 0{,}05$ | Estável ✅ |
| $[0{,}05;\, 0{,}10)$ | Atenção ⚠️ |
| $[0{,}10;\, 0{,}20)$ | Investigar 🔶 |
| $\geq 0{,}20$ | Alarme 🔴 |

Estes valores são baseados na calibração empírica de aplicações de monitoramento de modelos financeiros (Ericson & Johansson, 2022; Klaise et al., 2020 — Alibi Detect). Para `sin_data` e `cos_data`, cujo suporte é $[-1, 1]$ fixo, o suporte limitado reduz naturalmente o supremo possível: uma estatística $D > 0{,}15$ nestas features indica padrão sazonal substancialmente diferente.

#### Aplicação

O KS é aplicado apenas a **features numéricas** (contínuas ou discretas com muitos valores). Para categóricas puras, o KS não é aplicável diretamente: usa-se PSI por proporção de categoria ou divergência Jensen-Shannon como alternativa equivalente.

---

### 4.3 Jensen-Shannon para Categóricas (complementar)

Para features categóricas (`tipo_doc`, `area_depto`, `destino`), como alternativa ou complemento ao PSI:

$$\text{JSD}(P \| Q) = \frac{1}{2} D_{\text{KL}}\!\left(P \Big\| \frac{P+Q}{2}\right) + \frac{1}{2} D_{\text{KL}}\!\left(Q \Big\| \frac{P+Q}{2}\right)$$

O JSD tem suporte em $[0, \ln 2]$ (base natural) ou $[0, 1]$ (base 2), é simétrico, finito mesmo quando uma categoria existe num conjunto e não no outro, e coincide com o PSI no limite de distribuições discretas equiprováveis.

> **Referência:** Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151.

Na implementação, o PSI categórico é suficiente como métrica principal para as três categóricas monitoradas. O JSD é registrado como métrica secundária quando alguma categoria nova aparece no fit (OOV), pois o PSI exige suavização e o JSD lida nativamente com suportes assimétricos.

---

### 4.4 O que NÃO é usado e por quê

| Teste descartado | Razão |
|---|---|
| **KS p-valor como critério** | Inútil com $n > 10^5$: p-valor → 0 para qualquer alternativa; vide seção 4.2 |
| **Chi² de aderência (Pearson)** | Hipersensível a $n$ grande; mesma falha do p-valor KS |
| **Anderson-Darling** | Mais sensível nas caudas que KS, mas mesma limitação de p-valor; $D$ seria análogo |
| **Wasserstein/Earth Mover's** | Interpretável e válido, mas computacionalmente caro para $n \approx 10^6$; PSI + KS cobrema mesma informação com menor custo |
| **Bins de largura uniforme no PSI** | Colapsa informação nas caudas onde a maioria do drift financeiro ocorre; bins por quantil do treino preservam a massa de probabilidade uniformemente |

---

## 5. Abordagem de Implementação

### 5.1 Algoritmo geral

```
drift_monitor.main()
│
├── ETAPA 1/3 — Carregar paineis
│   ├── Ler painel_train.parquet (colunas de TRAIN_COLS numéricas)
│   └── Ler painel_fit.parquet (colunas de FIT_COLS numéricas)
│
├── ETAPA 2/3 — Calcular drift global por feature
│   ├── Para cada feature numérica:
│   │   ├── Definir bins por decis do train (np.nanpercentile)
│   │   ├── Calcular p_i sobre o train
│   │   ├── Calcular q_i sobre o fit (mesmos bins)
│   │   ├── Aplicar suavização de Laplace (ε = 1/(2N))
│   │   ├── Calcular PSI
│   │   └── Calcular D_mn via scipy.stats.ks_2samp(statistic='two-sided')
│   └── Para cada feature categórica:
│       ├── Calcular proporções por categoria no train e no fit
│       ├── Detectar categorias novas no fit (OOV)
│       ├── Aplicar suavização de Laplace
│       └── Calcular PSI categórico + JSD (secundário)
│
├── ETAPA 3/3 — Calcular drift por célula (area_depto × destino)
│   ├── Para cada célula com min(n_train, n_fit) >= OOV_CUT:
│   │   ├── Filtrar train e fit pela célula
│   │   ├── Reutilizar bins globais do train (não recalcular por célula)
│   │   └── Calcular PSI + KS por feature numérica
│   └── Ordenar células por PSI_max (feature com maior drift na célula)
│
└── Persistir em drift_monitor.jsonl e retornar has_drift: bool
```

### 5.2 Bins reutilizados globalmente — raciocínio

Os bins do PSI são calculados **uma única vez sobre o train global** e reutilizados para todas as células. Isso garante:

1. **Comparabilidade entre células**: o PSI de duas células diferentes refere-se à mesma escala de discretização, tornando possível ordenar células por severidade de drift.
2. **Comparabilidade entre global e célula**: o PSI global é a média ponderada dos PSIs por célula somente se todos usam os mesmos bins.
3. **Sem vazamento de informação**: definir bins por célula incorporaria a distribuição do fit na referência.

### 5.3 Filtro mínimo por célula

Células com menos de `OOV_CUT` (= 30) registros em qualquer dos dois conjuntos são **descartadas do nível de célula** e registradas como `insuficiente` no output. Este limiar é consistente com o critério OOV do restante do projeto (embeddings, Benford).

### 5.4 Coluna de referência: `mont_mi_wz` vs. `mont_mi_z`

No `painel_train.parquet`, a coluna de valor monetário padronizado é `mont_mi_wz` (winsorizado + z-score do treino). No `painel_fit.parquet` é `mont_mi_z` (z-score do treino sem winsorização). A comparação correta é:

- `painel_train['mont_mi_wz']` ↔ `painel_fit['mont_mi_z']`

Ambas usam a mesma régua (`ruler.json`), tornando a comparação distribucionalmente válida. Winsorização de 1% reduz levemente a cauda do train; se o fit apresentar valores extremos que o train não apresentaria pós-winsorização, isso é drift legítimo detectável pelo KS.

### 5.5 Formato de saída em `drift_monitor.jsonl`

Cada execução grava um registro por escopo analisado:

```json
{
  "user": "LEOBR",
  "timestamp": "2026-04-24T10:00:00",
  "arquivo": "drift_monitor.py",
  "etapa": "2/3 - drift global por feature",
  "inicio": "2026-04-24T09:59:55",
  "fim": "2026-04-24T10:00:00",
  "resultado": "features_analisadas=10, features_em_alarme=1 (mont_mi_z PSI=0.31), features_em_investigacao=2",
  "detalhe": [
    {
      "feature": "mont_mi_z",
      "escopo": "global",
      "ks_stat": 0.21,
      "psi": 0.31,
      "classificacao": "alarme",
      "oov_categorias": null
    },
    {
      "feature": "area_depto",
      "escopo": "global",
      "ks_stat": null,
      "psi": 0.04,
      "jsd": 0.02,
      "classificacao": "estavel",
      "oov_categorias": ["NOVO_DEPTO_X"]
    }
  ]
}
```

Registro adicional para nível de célula:

```json
{
  "etapa": "3/3 - drift por celula area_depto x destino",
  "resultado": "celulas_analisadas=47, celulas_insuficientes=12, celulas_em_alarme=3",
  "top_drift_celulas": [
    {"area_depto": "AREA_X", "destino": "DEST_Y", "psi_max_feature": "mont_mi_z", "psi_max": 0.42}
  ]
}
```

---

## 6. Integração com o Dashboard Argos (`dashboard.md`)

### 6.1 Posição no workflow

```
Aba 2 ETL (features.py)
    ↓
Aba 4 Drift (drift_monitor.py)  ← este módulo
    ↓
Aba 5 Pontuação (predict + probability + outcome_reader)
```

O monitoramento de drift é executado **entre o ETL e a Pontuação**, permitindo que o analista decida se os dados do período fit são suficientemente compatíveis com o treino antes de disparar o pipeline de scoring.

### 6.2 Integração com `04_drift.py`

Conforme `dashboard.md` seção 6:

| Componente | Especificação no dashboard.md | Refinamento proposto aqui |
|---|---|---|
| **Execução** | Sob demanda via botão | Sem alteração |
| **Escopos** | Global, por `area_depto`, por `destino` | Ampliar para **célula `area_depto × destino`** como terceiro nível automático |
| **Alerta** | PSI > 0,2 ou KS p-valor < 0,05 | Substituir KS p-valor por **KS stat > 0,10** (fundamentação seção 4.2) |
| **PSI thresholds** | 0–0,1 estável / 0,1–0,2 atenção / >0,2 drift | Refinar para tabela de 4 níveis (seção 4.1 deste documento) |
| **Visualização** | PSI médio ao longo do tempo + tabela comparativa | Adicionar heatmap de células com `area_depto` × `destino` colorido por PSI_max |

### 6.3 Integração com `dashboard_state.json`

```json
"drift": {
  "status": "concluído",
  "ultimo_run": "2026-04-24T10:00:00",
  "has_drift": true,
  "n_features_alarme": 1,
  "n_celulas_alarme": 3
}
```

O campo `has_drift` é lido pela Aba 5 (Pontuação) para exibir um aviso preventivo ao analista antes de executar o scoring, sem bloquear a execução.

### 6.4 Pré-requisitos verificados via `prerequisites.py`

| Artefato | Verificação |
|---|---|
| `input/processed/painel_train.parquet` | `Path.exists()` |
| `input/processed/painel_fit.parquet` | `Path.exists()` |
| `model_artifacts/ruler.json` | `Path.exists()` (necessário para interpretação de `mont_mi_z`) |

### 6.5 Relação com re-treino

O drift_monitor **não aciona re-treino automaticamente**. A decisão segue esta lógica de escalada, a ser interpretada pelo analista:

| Condição | Ação sugerida |
|---|---|
| Drift global em feature numérica principal (`mont_mi_z`, `log1p_var_median_3m`) | Verificar se mudança é estrutural ou sazonal; considerar re-treino se persistir |
| Drift concentrado em célula específica | Investigar mudança operacional naquela unidade; re-treino global não necessário |
| Novas categorias (OOV) em `area_depto` ou `destino` | Verificar `base_users.parquet`; considerar re-treino de embeddings IK |
| Drift em `sin_data`/`cos_data` | Interpretar como sazonalidade; não indica re-treino |

---

## 7. Parâmetros a adicionar em `config.py`

| Parâmetro | Valor padrão | Justificativa |
|---|---|---|
| `DRIFT_PSI_BINS` | `10` | Decis do train; literatura PSI padrão |
| `DRIFT_PSI_LAPLACE_EPS_FACTOR` | `0.5` | Fator do $\varepsilon = 1/(2N)$ de suavização de Laplace |
| `DRIFT_PSI_GLOBAL_ATENCAO` | `0.05` | Threshold de atenção no nível global |
| `DRIFT_PSI_GLOBAL_INVESTIGAR` | `0.10` | Threshold de investigação no nível global |
| `DRIFT_PSI_GLOBAL_ALARME` | `0.25` | Threshold de alarme no nível global |
| `DRIFT_PSI_CELULA_ATENCAO` | `0.10` | Threshold de atenção no nível de célula |
| `DRIFT_PSI_CELULA_INVESTIGAR` | `0.25` | Threshold de investigação no nível de célula |
| `DRIFT_KS_ATENCAO` | `0.05` | Threshold de atenção da estatística D |
| `DRIFT_KS_INVESTIGAR` | `0.10` | Threshold de investigação da estatística D |
| `DRIFT_KS_ALARME` | `0.20` | Threshold de alarme da estatística D |
| `DRIFT_MIN_CELULA` | `OOV_CUT` | Mínimo de registros por célula para análise; alinhado com critério OOV |

---

## 8. Testes — `tests/test_drift_monitor.py`

Conforme `dashboard.md` seção 14:

| Caso | Descrição |
|---|---|
| Distribuições idênticas | PSI ≈ 0, KS ≈ 0, `has_drift = False` |
| Distribuições completamente divergentes | PSI >> 0,25, KS >> 0,20, `has_drift = True` |
| Célula com $n < $ `OOV_CUT` | Célula registrada como `insuficiente`, sem erro |
| Categoria nova no fit | OOV detectado, JSD calculado, sem divisão por zero |
| Bin vazio no train | Suavização de Laplace aplicada, PSI finito |
| Bins reutilizados entre global e célula | PSI de célula calculado sobre os mesmos bins do global |

---

## 9. Referências

- Anderson, R. (2007). *The Credit Scoring Toolkit*. Oxford University Press.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Hodges Jr., J.L. (1958). The significance probability of the Smirnov two-sample test. *Arkiv för Matematik*, 3(5), 469–486.
- Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151.
- Jeffrey, H. (1946). An Invariant Form for the Prior Probability in Estimation Problems. *Proceedings of the Royal Society A*, 186(1007), 453–461.
- Klaise, J. et al. (2020). Alibi Detect: Algorithms for Outlier, Adversarial and Drift Detection. *Journal of Machine Learning Research*, 23(147), 1–6.
