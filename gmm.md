# Planejamento: Modelagem Multinível para Detecção de Atipicidade em Pagamentos

Última versão: 24/04/2026

---

## 1. Descrição do Problema

### 1.1 Estrutura hierárquica dos dados

Os lançamentos do pipeline de pagamentos possuem uma estrutura de aninhamento natural em quatro níveis:

```text
emp            (nível 4 — empresa)
└── area       (nível 3 — área sem subárea, extraída de area_depto)
    └── area_depto   (nível 2 — área com departamento)
        └── lancamento_t  (nível 1 — lançamento no tempo)
```

Adicionalmente, o mesmo conjunto de lançamentos pode ser lido pelo prisma do **receptor**:

```text
destino        (nível 2′ — receptor do pagamento)
└── lancamento_t  (nível 1′ — lançamento no tempo)
```

As variáveis de features atuais (e.g., `mont_mi_z`, `log1p_var_median_3m`) são calculadas com referência global ou, no máximo, por par `(area_depto, destino)` via `dict_iqr`. Isso ignora a estrutura de aninhamento e produz dois problemas distintos descritos nas seções 1.2 e 1.3.

### 1.2 O Paradoxo de Simpson no contexto atual

O **Paradoxo de Simpson** (Simpson, 1951) ocorre quando uma relação observada em dados agregados se inverte ou desaparece quando os dados são estratificados por um terceiro fator.

No contexto presente, considere que o score de anomalia usa `mont_mi_z` global. Seja $Y_{ijk}$ o valor monetário do lançamento $i$ no departamento $k$ da área $j$. O z-score global é:

$$z_{\text{global}}(Y_{ijk}) = \frac{Y_{ijk} - \bar{Y}_{\cdot\cdot\cdot}}{\hat{\sigma}_{\text{global}}}$$

**Problema 1 — falso negativo**: um departamento de infraestrutura que paga contratos de R$50M paga, em dado mês, R$60M. Globalmente $z \approx 2{,}1$, considerado normal. Dentro do seu próprio perfil histórico, porém, trata-se de um outlier de 4 $\hat{\sigma}$ locais.

**Problema 2 — falso positivo**: um departamento administrativo que usualmente paga R$800 emite um pagamento de R$8.000. Globalmente $z \approx 0{,}3$, invisível para o modelo. Localmente é uma anomalia de magnitude 10×.

O paradoxo completo se manifesta quando a conclusão "o departamento X tem comportamento normal" no nível agregado contraria "o departamento X está em desvio severo" no nível desagregado.

### 1.3 Limitações do GMM flat atual

O `BayesianGaussianMixture` atual (`_gmm.py`) opera sobre 7 features escalares em um único espaço de densidade sem distinção de grupos. As consequências formais são:

1. **Pooling completo**: os parâmetros $(\pi_m, \mu_m, \Sigma_m)$ são estimados como se todos os lançamentos fossem i.i.d., o que viola a independência condicional exigida pela mistura quando há efeitos de grupo.

2. **Contaminação $\hat{\pi}$ única**: o threshold é calibrado sobre `contamination = 0.0448`, supondo taxa uniforme de anomalias em todos os grupos. Grupos com perfil de risco estruturalmente diferente recebem o mesmo critério de corte.

3. **Variância heteroscedástica não modelada**: $\mathbb{V}[Y_{ijk}] = \sigma^2_{\text{emp}} + \sigma^2_{\text{area}} + \sigma^2_{\text{depto}} + \sigma^2_{\varepsilon}$ — essa decomposição é colocada inteira em $\sigma^2_{\varepsilon}$, inflando artificialmente a variância residual e reduzindo o poder discriminativo do modelo.

---

## 2. Teoria Envolvida

### 2.1 Modelos de Efeitos Mistos (Linear Mixed Effects — LME)

Para dados com estrutura hierárquica balanceada ou desbalanceada, o modelo de efeitos mistos clássico (Laird & Ware, 1982) é:

$$\mathbf{y} = X\boldsymbol{\beta} + Z\mathbf{u} + \boldsymbol{\varepsilon}$$

onde:

- $\mathbf{y} \in \mathbb{R}^n$: resposta observada (e.g., $\log(1 + \text{mont\_mi})$)
- $X \in \mathbb{R}^{n \times p}$: matriz de efeitos fixos (covariáveis observadas)
- $\boldsymbol{\beta} \in \mathbb{R}^p$: coeficientes fixos a estimar
- $Z \in \mathbb{R}^{n \times q}$: matriz de desenho dos efeitos aleatórios (indicadores de grupo)
- $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{G})$: efeitos aleatórios com covariância $\mathbf{G}$ estruturada por nível
- $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I)$: erro residual i.i.d.

Para quatro níveis aninhados, $\mathbf{G}$ é bloco-diagonal:

$$\mathbf{G} = \text{diag}\!\left(\sigma^2_{\text{emp}}\,I_{J_4},\; \sigma^2_{\text{area}}\,I_{J_3},\; \sigma^2_{\text{depto}}\,I_{J_2}\right)$$

onde $J_\ell$ é o número de unidades no nível $\ell$.

**Estimação por REML**: a log-verossimilhança restrita é:

$$\ell_{\text{REML}}(\boldsymbol{\theta}) = -\frac{1}{2}\left[\log|\mathbf{V}| + \log|X^\top \mathbf{V}^{-1} X| + \mathbf{y}^\top P \mathbf{y}\right]$$

onde $\mathbf{V} = Z\mathbf{G}Z^\top + \sigma^2 I$ e $P = \mathbf{V}^{-1} - \mathbf{V}^{-1}X(X^\top\mathbf{V}^{-1}X)^{-1}X^\top\mathbf{V}^{-1}$.

O REML (Restricted Maximum Likelihood) remove o viés de estimação de $\boldsymbol{\theta} = (\sigma^2, \sigma^2_\ell)$ presente no MLE ordinário porque integra marginalmente sobre $\boldsymbol{\beta}$.

**Score de atipicidade**: o resíduo de cada lançamento, padronizado pelo desvio residual estimado, é:

$$r_{ijk} = \frac{y_{ijk} - \hat{y}_{ijk}}{\hat{\sigma}_\varepsilon}, \quad \hat{y}_{ijk} = \mathbf{x}_{ijk}^\top\hat{\boldsymbol{\beta}} + \hat{u}_j + \hat{u}_k + \hat{u}_{\text{emp}(j)}$$

Anomalia: $|r_{ijk}| > \Phi^{-1}(1 - \alpha/2)$ para nível $\alpha$.

### 2.2 Shrinkage de James–Stein e Pooling Parcial

O estimador de James–Stein (Efron & Morris, 1973) para as médias de grupo $\theta_k$ quando há $K$ grupos é:

$$\hat{\theta}_k^{JS} = \bar{y} + \left(1 - \frac{(K-3)\sigma^2/n_k}{\sum_k(\bar{y}_k - \bar{y})^2}\right)(\bar{y}_k - \bar{y})$$

O fator de contração $B_k = \frac{\sigma^2/n_k}{\sigma^2/n_k + \tau^2}$ (estimador de Stein empírico-Bayes) governa o quanto cada grupo é puxado para a média global:

- Grupo com $n_k \to \infty$: $B_k \to 0$ — usa sua própria média
- Grupo com $n_k \to 0$ (conta nova): $B_k \to 1$ — usa a média global

Este é o mecanismo que **resolve naturalmente o problema de OOV** já tratado por `OOV_CUT = 30` no pipeline: ao invés de descartar grupos raros, o modelo encolhe suas estimativas em direção ao global.

A fórmula de shrinkage explícita para uso no pré-processamento é:

$$\hat{\mu}_k^{\text{shrink}} = \frac{n_k\,\bar{y}_k + \lambda\,\bar{y}_{\text{global}}}{n_k + \lambda}$$

onde $\lambda$ é o hiperparâmetro de regularização. A variância encolhida correspondente é:

$$\hat{\sigma}_k^{\text{shrink}} = \sqrt{\frac{n_k\,s_k^2 + \lambda\,s_{\text{global}}^2 + n_k\lambda(\bar{y}_k - \bar{y}_{\text{global}})^2/(n_k+\lambda)}{n_k + \lambda}}$$

O z-score hierárquico resultante para um lançamento $y_{ijk}$ é:

$$z_{ijk}^{\text{hier}} = \frac{y_{ijk} - \hat{\mu}_{(area\_depto_k)}^{\text{shrink}}}{\hat{\sigma}_{(area\_depto_k)}^{\text{shrink}}}$$

Esta feature substitui `mont_mi_z` e é **livre do Paradoxo de Simpson** porque o denominador reflete a variabilidade do contexto do departamento, não a variabilidade global.

### 2.3 GMM Hierárquico por Grupo com Pooling Parcial

Extend-se o modelo atual de `BayesianGaussianMixture` para operar em cada contexto de grupo, com interpolação entre o modelo local e o modelo global para grupos com poucos dados.

#### 2.3.1 Modelo local (grupo com $n_k \geq n_{\min}$)

Para cada grupo $k$ (e.g., `destino`), estima-se independentemente:

$$p_k(\mathbf{x}) = \sum_{m=1}^{M_k} \pi_{km}\,\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_{km}, \boldsymbol{\Sigma}_{km})$$

com $\sum_m \pi_{km} = 1$ e $M_k$ selecionado por BIC:

$$\text{BIC}_k(M) = -2\,\ell_k(M) + \nu(M)\log n_k$$

onde $\nu(M) = M\left(1 + d + \frac{d(d+1)}{2}\right) - 1$ é o número de parâmetros livres para covariâncias completas em dimensão $d$.

#### 2.3.2 Interpolação com o modelo global (pooling parcial)

Para grupos com $n_k < n_{\min}$, o score de densidade é interpolado:

$$\log p_k^{\text{pool}}(\mathbf{x}) = w_k\,\log p_k^{\text{local}}(\mathbf{x}) + (1 - w_k)\,\log p_{\text{global}}(\mathbf{x})$$

com peso de confiança:

$$w_k = \frac{n_k}{n_k + \lambda}, \quad \lambda = n_{\min} \quad \text{(hiperparâmetro)}$$

Esta forma logarítmica garante que o score resultante seja interpretável como log-verossimilhança de uma mistura ponderada, mantendo a mesma interface `decision_function` do modelo atual.

#### 2.3.3 Score de atipicidade hierarquicamente normalizado

O score final para o lançamento $i$ no grupo $k$ é:

$$\text{degree}_{ik} = \frac{s_{ik} - \hat{q}_{\alpha_k}^{\text{treino}}}{\hat{q}_{1-\alpha_k}^{\text{treino}} - \hat{q}_{\alpha_k}^{\text{treino}}}$$

onde $s_{ik} = -\log p_k^{\text{pool}}(\mathbf{x}_i)$ e os quantis são estimados no treino do próprio grupo $k$. Isso garante que **degree > 1 significa anomalia relativa ao contexto do grupo**, exatamente como feito no `_kdeadaptive.py`, mas com a densidade paramétrica do GMM.

### 2.4 MERF — Mixed-Effects Random Forest

O MERF (Hajjem et al., 2014; Capitaine et al., 2021) generaliza o LME substituindo o preditor linear por uma floresta aleatória:

$$y_{ijk} = f(\mathbf{x}_{ijk}) + Z_{ijk}\,\mathbf{u}_k + \varepsilon_{ijk}$$

com:

- $f(\cdot)$: Random Forest não-paramétrico (captura interações e não-linearidades)
- $Z_{ijk}\,\mathbf{u}_k$: efeitos aleatórios por grupos (mesmo que LME)
- $\varepsilon_{ijk} \sim \mathcal{N}(0, \sigma^2)$

**Algoritmo EM para MERF**:

_E-step_: dado $f^{(t)}$ e $\hat{\mathbf{G}}^{(t)}$, calcula os efeitos aleatórios como BLUPs:

$$\hat{\mathbf{u}}_k^{(t+1)} = \hat{\mathbf{G}}^{(t)}Z_k^\top\left(Z_k\hat{\mathbf{G}}^{(t)}Z_k^\top + \sigma^{(t)2}I\right)^{-1}\tilde{\mathbf{y}}_k^{(t)}$$

onde $\tilde{\mathbf{y}}_k^{(t)} = \mathbf{y}_k - f^{(t)}(\mathbf{X}_k)$ são os resíduos da floresta.

_M-step_: dado $\hat{\mathbf{u}}_k^{(t+1)}$, atualiza o Random Forest sobre os resíduos ajustados:

$$f^{(t+1)} = \text{RF}\!\left(\mathbf{y}_{ijk} - Z_{ijk}\hat{\mathbf{u}}_k^{(t+1)}\right)$$

e atualiza $\hat{\sigma}^2$ e $\hat{\mathbf{G}}$ via MLE.

**Convergência**: monitora-se $\|\hat{\mathbf{u}}^{(t+1)} - \hat{\mathbf{u}}^{(t)}\|_2 < \epsilon_{\text{MERF}}$.

**Score de atipicidade**: o resíduo padronizado é:

$$r_{ijk}^{\text{MERF}} = \frac{y_{ijk} - f(\mathbf{x}_{ijk}) - Z_{ijk}\hat{\mathbf{u}}_k}{\hat{\sigma}}$$

e é interpretado como score de anomalia: lançamentos com $|r^{\text{MERF}}|$ elevado são atípicos **controlando simultaneamente** pelos efeitos de grupo e pelas covariáveis não-lineares.

### 2.5 Score de Fluxo por Matriz Bipartida (Prisma Demandante × Receptor)

Representa-se o histórico de pagamentos como uma **matriz de fluxo** $F \in \mathbb{R}^{K \times L}_{+}$, onde $F_{kl}$ é o volume total (ou contagem) de pagamentos da `area_depto_k` para o `destino_l` em um período de treino.

**Fatoração por NMF** (Lee & Seung, 1999):

$$F \approx W H, \quad W \in \mathbb{R}^{K \times r}_{+},\; H \in \mathbb{R}^{r \times L}_{+}$$

minimizando a divergência de Frobenius:

$$\mathcal{L}_{\text{NMF}} = \|F - WH\|_F^2 = \sum_{k,l}(F_{kl} - (WH)_{kl})^2$$

com $r \ll \min(K, L)$ componentes latentes interpretados como "padrões de relacionamento" entre departamentos e receptores.

**Score de atipicidade por par** para um novo período:

$$\text{anomaly\_flow}_{kl} = \frac{(F_{kl}^{\text{new}} - \widehat{F}_{kl})^2}{\widehat{F}_{kl} + \epsilon}$$

com $\widehat{F}_{kl} = (WH)_{kl}$ e $\epsilon > 0$ para estabilidade numérica. Este score detecta **fluxos cruzados atípicos**: um par `(area_depto, destino)` que nunca pagou junto e começa a pagar é detectado mesmo que os valores individuais sejam normais.

A normalização é feita por desvio padrão de Poisson (aproximação para contagens):

$$\text{anomaly\_flow\_std}_{kl} = \frac{F_{kl}^{\text{new}} - \widehat{F}_{kl}}{\sqrt{\widehat{F}_{kl} + 1}}$$

---

## 3. Abordagens Propostas

### Abordagem A — Residualização Hierárquica (Pré-processamento em `features.py`)

**Fundamentação**: substitui `mont_mi_z` por `mont_mi_z_hier` calculado com shrinkage de Stein (seção 2.2). Não exige novo modelo; corrige o Paradoxo de Simpson na entrada de **todos os modelos existentes**.

**Algoritmo** (fase de treino):

1. Calcular $\bar{y}^{\text{global}}$ e $s^{\text{global}}$ sobre `mont_mi_w` no painel de treino.
2. Para cada chave $k \in \{\text{area\_depto}\}$, calcular $n_k$, $\bar{y}_k$, $s_k$.
3. Computar $\hat{\mu}_k^{\text{shrink}}$ e $\hat{\sigma}_k^{\text{shrink}}$ conforme seção 2.2 com $\lambda = \lambda^*$ calibrado por leave-one-group-out.
4. Serializar o dicionário $\{k \to (\hat{\mu}_k, \hat{\sigma}_k)\}$ como `dict_hier_stats.json`.

**Algoritmo** (fase de inferência):

1. Para cada lançamento: lookup $k = \text{area\_depto}$; se $k$ não existe no dicionário, usar parâmetros globais (fallback idêntico ao `OOV_TOKEN`).
2. $z_{ijk}^{\text{hier}} = (y_{ijk} - \hat{\mu}_k^{\text{shrink}}) / \hat{\sigma}_k^{\text{shrink}}$
3. Adicionar coluna `mont_mi_z_hier` ao painel.

**Impacto no pipeline**: apenas `features.py` e `config.py` modificados. Todos os 15 modelos se beneficiam sem reescrita.

**Calibração de $\lambda$**: cross-validation agrupado (leave-one-group-out) minimizando RMSE de previsão intra-grupo:

$$\lambda^* = \arg\min_\lambda \sum_k \sum_{i \in k} \left(y_i - \hat{\mu}_k^{\text{shrink}}(\lambda)\right)^2$$

**Limitação**: corrige apenas `mont_mi_z`; não captura interações entre features.

---

### Abordagem B — GMM por Grupo com Pooling Parcial (Novo modelo `_gmmhier.py`)

**Fundamentação**: extensão direta do `_gmm.py` atual operando por `destino` com interpolação de log-densidade (seção 2.3).

**Parâmetros novos** (a adicionar em `config.py`):

| Parâmetro | Valor proposto | Justificativa |
| --- | --- | --- |
| `GMMHIER_N_MIN_LOCAL` | 30 | Alinhado com `OOV_CUT` — grupos com < 30 obs usam pooling total |
| `GMMHIER_LAMBDA_POOL` | 30 | $\lambda = n_{\min}$ garante peso 0,5 exatamente no limite |
| `GMMHIER_MAX_COMPONENTS_PER_GROUP` | 5 | Limite para evitar overfitting em grupos médios |
| `GMMHIER_BIC_SELECTION` | `True` | Seleciona $M_k$ por BIC dentro de $[1, M_{\max}]$ |
| `GMMHIER_CONTAMINATION` | 0.0448 | Mantém alinhado com GMM atual |
| `GMMHIER_TRAINING_ROWS_CAP` | 150_000 | +50% do atual para acomodar múltiplos grupos |

**Seleção de grupos**: agrupar por `destino` é preferível a `area_depto` porque:

1. `destino` tem granularidade mais estável (não muda com turnover de pessoal)
2. O KDE adaptativo já usa `destino` como chave — consistência do ensemble
3. Grupos de `destino` com grande volume representam fornecedores recorrentes com perfil próprio mais informativo

**Integração no ensemble**: produz `output/gmmhier.parquet` com mesma estrutura dos demais modelos; registrado no `outcome_reader.py` como votante adicional.

---

### Abordagem C — MERF como Score de Resíduo Hierárquico (Novo modelo `_merf.py`)

**Fundamentação**: captura não-linearidades (tipo_doc, sin/cos, dias_ultimo) simultaneamente com efeitos de grupo. O resíduo hierarquicamente ajustado $r^{\text{MERF}}$ é o score de anomalia mais poderoso teoricamente (seção 2.4).

**Grupos de efeito aleatório**: dois níveis de clustering simultaneamente:

- `area_depto` (L2): intercepto aleatório por departamento
- `emp` (L4): intercepto aleatório por empresa (relevante se dataset multi-empresa)

**Matriz Z** de efeitos aleatórios: interceptos apenas ($Z_{ijk} = 1$ para grupos correspondentes).

**Features fixas** $\mathbf{x}_{ijk}$: todas as 7 features escalares atuais + embeddings IK se disponíveis.

**Implementação**: biblioteca `merf` (PyPI) ou implementação manual iterando RF (`sklearn`) + BLUP via `numpy.linalg.solve`.

**Custo computacional**: O(n_iter_EM × custo_RF). Estimativa: ~10 min com `n_estimators=100`, `training_rows_cap=50_000`.

**Limitação**: requer instalação de dependência nova (`merf>=0.3`); mais difícil de interpretar em auditoria do que o LME.

---

### Abordagem D — Score de Fluxo por Fatoração de Matriz (Novo modelo `_bipartite.py`)

**Fundamentação**: detecta pares `(area_depto, destino)` com fluxo anômalo, complementar aos scores de valor (seção 2.5).

**Entrada**: tabela `(area_depto, destino, periodo_mes, volume_total)` agregada do painel de treino.

**Treino**: NMF com $r = 10$ componentes sobre $F_{\text{treino}}$ via `sklearn.decomposition.NMF`.

**Inferência**: para cada mês em `painel_fit`, monta $F^{\text{new}}$, propaga pelo NMF via mínimos quadrados não-negativos (NNLS) sobre $H$ fixo:

$$\hat{w}_k^{\text{new}} = \arg\min_{w \geq 0} \|F_{k\cdot}^{\text{new}} - w^\top H\|_2^2$$

Então $\widehat{F}_{kl}^{\text{new}} = \hat{w}_k^{\text{new}\,\top} H_{l\cdot}$ e o score de fluxo é calculado conforme seção 2.5.

**Granularidade do output**: o score é por par `(area_depto, destino, período)` — precisa ser "explodido" para nível de lançamento via join. Um par com score elevado eleva o score de todos os lançamentos daquele par no período.

---

## 4. Comparativo de Abordagens

| Critério | A — Shrinkage | B — GMM Hier. | C — MERF | D — Bipartida |
| --- | --- | --- | --- | --- |
| Resolve Paradoxo de Simpson | ✓ (parcial) | ✓ | ✓ | ✓ (prisma cruzado) |
| Complexidade de implementação | Baixa | Média | Alta | Média |
| Novo arquivo `.py` necessário | Não | Sim | Sim | Sim |
| Dependência nova | Não | Não | `merf` | Não |
| Tempo de treino estimado | < 1 min | ~5 min | ~10 min | < 2 min |
| Interpretabilidade para auditoria | Alta | Média | Baixa | Média |
| Votante adicional no ensemble | Não | Sim | Sim | Sim |
| Captura interações não-lineares | Não | Não | Sim | Não |
| Detecta fluxo cruzado | Não | Parcial | Não | Sim |

**Recomendação de sequência de implementação**: A → B → D → C, pois:

- A é pré-condição de melhoria para todo o ensemble e tem custo mínimo
- B expande o ensemble com GMM hierárquico mantendo a interface existente
- D adiciona perspectiva bipartida sem dependências novas
- C é o mais poderoso mas exige esforço de validação e nova dependência

---

## 5. Plano de Adaptação do Pipeline Atual

### Fase 1 — Residualização Hierárquica (`features.py` + `config.py`)

**Arquivos afetados**: `src/features.py`, `src/config.py`, `src/paths.py`

**Novos artefatos**:

- `model_artifacts/dict_hier_stats.json` — dicionário de $(\hat{\mu}_k, \hat{\sigma}_k, n_k)$ por chave de grupo

**Mudanças em `config.py`**:

```python
HIER_SHRINKAGE_KEY = "area_depto"       # chave de agrupamento
HIER_SHRINKAGE_LAMBDA = None            # None = calibrar por LOGO; int = fixo
HIER_SHRINKAGE_MIN_OBS = OOV_CUT        # mínimo de observações para estatística local
HIER_SHRINKAGE_FALLBACK = "global"      # "global" | "oov_token"
```

**Mudanças em `features.py`**:

1. Adicionar etapa `6/6 — shrinkage hierárquico` após a etapa atual de winsorização
2. Função `_compute_hier_shrinkage_stats(df, key, lambda_)` retorna o dicionário de parâmetros
3. Função `_apply_hier_z_score(df, dict_stats)` produz coluna `mont_mi_z_hier`
4. Serializar `dict_hier_stats.json` em `paths.py`

**Mudanças em features dos modelos**: adicionar `mont_mi_z_hier` ao `SCALAR_FEATURES` de todos os modelos que usam `mont_mi_z` (todos exceto `_iqr.py` e `_benford.py`). A opção `mont_mi_z` permanece como fallback de compatibilidade.

**Teste**: `tests/test_features.py` — adicionar casos cobrindo:

- grupo com $n_k > n_{\min}$: verifica que $z^{\text{hier}}$ diverge de $z^{\text{global}}$
- grupo com $n_k = 0$ (novo): verifica fallback para global
- grupo com $n_k = 1$: verifica contração próxima de 100%

---

### Fase 2 — GMM Hierárquico (`_gmmhier.py`)

**Arquivos afetados**: `src/models/_gmmhier.py` (novo), `src/config.py`, `src/paths.py`, `src/outcome_reader.py`

**Estrutura de `_gmmhier.py`**:

- `GMMHierDetector` — wrapper com `fit(X_train, groups)` e `decision_function(X, groups)`
- Interface compatível com `BayesianGMMDetector` atual
- Armazena `{grupo → BayesianGaussianMixture treinado}` em dicionário serializado via joblib
- Fallback para modelo global quando grupo ausente no fit
- Interpolação $w_k$ conforme seção 2.3.2

**Novos artefatos**:

- `model_artifacts/gmmhier.joblib`
- `model_artifacts/gmmhier_meta.json`
- `output/gmmhier.parquet` / `output/gmmhier.csv`

**Mudanças em `outcome_reader.py`**: adicionar `"gmmhier"` à lista `ENSEMBLE_MODELS` com contaminação `GMMHIER_CONTAMINATION`.

**Teste**: `tests/test_gmmhier.py` — cobrir:

- grupo com dados suficientes: threshold local diferente do global
- grupo com $n_k < n_{\min}$: pooling total com global
- grupo ausente no fit: fallback sem exceção
- convergência EM e registro em meta

---

### Fase 3 — Score de Fluxo Bipartido (`_bipartite.py`)

**Arquivos afetados**: `src/models/_bipartite.py` (novo), `src/config.py`, `src/paths.py`, `src/outcome_reader.py`

**Estrutura de `_bipartite.py`**:

- Agregação `(area_depto, destino, period_ym) → volume` via `groupby`
- Pivotagem para matriz $F$
- `NMF(n_components=r).fit(F_treino)`
- No score: `nnls` por linha para obter $\hat{w}_k^{\text{new}}$; cálculo de $\text{anomaly\_flow\_std}_{kl}$
- Join de volta para nível de lançamento por `(area_depto, destino, period_ym)`

**Novos artefatos**:

- `model_artifacts/bipartite.joblib` — NMF com $W$, $H$ e estatísticas de treino
- `model_artifacts/bipartite_meta.json`
- `output/bipartite.parquet` / `output/bipartite.csv`

**Teste**: `tests/test_bipartite.py` — cobrir:

- par existente no treino com fluxo normal: degree < 1
- par inexistente no treino (par novo): score máximo (fallback cold-start)
- par com volume 10× acima do histórico: degree > threshold

---

### Fase 4 — Integração em `probability.py`

Os três novos votantes (`gmmhier`, `bipartite` e eventualmente `merf`) são integrados automaticamente via a estrutura existente de `ENSEMBLE_MODELS` e o loop de `probability.py`.

**Única mudança necessária**: registrar `GMMHIER_CONTAMINATION`, `BIPARTITE_CONTAMINATION` em `_CONFIG_MODEL_CONST` dentro de `probability.py`.

---

### Cronograma estimado de implementação

| Fase | Complexidade | Arquivos novos | Arquivos modificados |
| --- | --- | --- | --- |
| 1 — Shrinkage | Baixa | 0 | 3 (`features.py`, `config.py`, `paths.py`) |
| 2 — GMM Hierárquico | Média | 2 (`_gmmhier.py`, `test_gmmhier.py`) | 3 |
| 3 — Fluxo Bipartido | Média | 2 (`_bipartite.py`, `test_bipartite.py`) | 3 |
| 4 — Integração | Baixa | 0 | 1 (`probability.py`) |

---

## 6. Referências

- CAPITAINE, L. et al. Random forests for time-varying clustered data. **Statistical Methods in Medical Research**, v. 30, n. 10, p. 2258–2276, 2021. doi:10.1177/09622802211017866
- EFRON, B.; MORRIS, C. Data analysis using Stein's estimator and its generalizations. **Journal of the American Statistical Association**, v. 70, n. 350, p. 311–319, 1975.
- HAJJEM, A.; BELLAVANCE, F.; LAROCQUE, D. Mixed-effects random forest for clustered data. **Journal of Statistical Computation and Simulation**, v. 84, n. 6, p. 1313–1328, 2014. doi:10.1080/00949655.2012.741599
- LAIRD, N. M.; WARE, J. H. Random-effects models for longitudinal data. **Biometrics**, v. 38, n. 4, p. 963–974, 1982. doi:10.2307/2529876
- LEE, D. D.; SEUNG, H. S. Learning the parts of objects by non-negative matrix factorization. **Nature**, v. 401, n. 6755, p. 788–791, 1999. doi:10.1038/44565
- SIMPSON, E. H. The interpretation of interaction in contingency tables. **Journal of the Royal Statistical Society, Series B**, v. 13, n. 2, p. 238–241, 1951.
- STEIN, C. Inadmissibility of the usual estimator for the mean of a multivariate normal distribution. In: **Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability**, v. 1, p. 197–206, 1956.
