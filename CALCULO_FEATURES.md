# Cálculo de Features - Autoencoder e TCN Autoencoder

Este documento descreve detalhadamente o cálculo de cada feature utilizada pelos modelos **Autoencoder** e **TCN Autoencoder** para detecção de anomalias em fluxo de pagamentos. Ambos os modelos utilizam as **mesmas features**, mas com diferenças na forma de alimentação dos dados.

---

## 1. Visão Geral

### 1.1 Features Utilizadas

Os modelos utilizam features de engenharia similares, com uma pequena diferença:

**Features Comuns (12 features - Autoencoder e TCN Autoencoder)**:

1. `days_since_last_payment` - Dias desde o último pagamento **por** `nome_lotacao` + `destino`
2. `days_since_penultimate_payment` - Dias desde o penúltimo pagamento **por** `nome_lotacao` + `destino`
3. `day_of_month_regularity` - Regularidade do dia do mês (distância do dia atual para a média histórica do dia do mês) **por** `nome_lotacao` + `destino`
4. `deviation_from_monthly` - Desvio do padrão mensal (30 dias) **por** `nome_lotacao` + `destino`
5. `deviation_from_weekly` - Desvio do padrão semanal (7 dias) **por** `nome_lotacao` + `destino`
6. `amount_z_score` - Z-score do valor (normalização estatística) **por** `nome_lotacao` + `destino`
7. `ratio_to_last_amount` - Razão entre valor atual e anterior **por** `nome_lotacao` + `destino`
8. `coefficient_of_variation_amount` - Coeficiente de variação dos valores **por** `nome_lotacao` + `destino`
9. `is_new_destination` - Indicador de destino novo (binário) **por** `nome_lotacao` + `destino`
10. `total_payments_to_dest_so_far` - Contagem de pagamentos ao destino **por** `nome_lotacao` + `destino`
11. `doc_manual` - Indicador de documento manual (binário)
12. `doc_auto` - Indicador de documento automático (binário)

**Feature Adicional (TCN Autoencoder apenas)**:

13. `log_mont_mi` - Logaritmo natural do valor do pagamento

### 1.2 Diferença Entre os Modelos

**Diferenças de Features**:
- **Autoencoder**: Utiliza **12 features**
- **TCN Autoencoder**: Utiliza **13 features** (adiciona `log_mont_mi`)

**Diferenças de Processamento**:
- **Autoencoder**: Processa cada pagamento como um **vetor estático** (shape: `12`)
- **TCN Autoencoder**: Processa **sequências temporais** de 30 pagamentos consecutivos (shape: `30 × 13`)

---

## 2. Exemplo Fictício de Dados

Para ilustrar os cálculos, vamos utilizar uma base sintética de pagamentos da lotação **"SECRETARIA_SAUDE"** ao destino **"FORNECEDOR_ALPHA"**:

| ID | nome_lotacao | destino | data_lancto | mont_mi | doc_tipo |
|----|--------------|---------|-------------|---------|----------|
| 1 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-01-05 | 1500.00 | LN |
| 2 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-02-03 | 1520.00 | LC |
| 3 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-03-06 | 1490.00 | DA |
| 4 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-04-04 | 1550.00 | LN |
| 5 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-05-02 | 1600.00 | LC |
| 6 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-06-07 | 1480.00 | GR |
| 7 | SECRETARIA_SAUDE | FORNECEDOR_ALPHA | 2023-07-05 | 1530.00 | LN |

**Legenda doc_tipo**:
- **Manuais**: `DA` (Despesa Administrativa), `DO` (Despesa Orçamentária), `GR` (Guia de Recolhimento)
- **Automáticos**: `LN` (Lançamento Normal), `LC` (Lançamento Contábil), `NP` (Nota de Pagamento)

---

## 3. Cálculo Detalhado das Features

Vamos calcular as features para o **pagamento ID=5** (linha 5, data 2023-05-02, valor 1600.00).

### 3.1 Features Temporais Simples

#### 3.1.1 `days_since_last_payment`

**Definição**: Número de dias entre o pagamento atual e o anterior ao mesmo destino.

**Fórmula SQL**:
```sql
LAG(data_lancto, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_date
COALESCE(data_lancto - last_date, -1) as days_since_last_payment
```

**Fórmula Matemática**:
$$
\text{days\_since\_last\_payment} = 
\begin{cases}
t_i - t_{i-1}, & \text{se } i > 1 \\
-1, & \text{se } i = 1
\end{cases}
$$

Onde:
- $t_i$ = data do pagamento atual
- $t_{i-1}$ = data do pagamento anterior

**Cálculo para ID=5**:
- Data atual: 2023-05-02
- Data anterior (ID=4): 2023-04-04
- $\text{days\_since\_last\_payment} = \text{2023-05-02} - \text{2023-04-04} = 28 \text{ dias}$

---

#### 3.1.2 `days_since_penultimate_payment`

**Definição**: Dias desde o penúltimo pagamento.

**Fórmula SQL**:
```sql
LAG(data_lancto, 2) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as penultimate_date
COALESCE(data_lancto - penultimate_date, -1) as days_since_penultimate_payment
```

**Fórmula Matemática**:
$$
\text{days\_since\_penultimate\_payment} = 
\begin{cases}
t_i - t_{i-2}, & \text{se } i > 2 \\
-1, & \text{caso contrário}
\end{cases}
$$

**Cálculo para ID=5**:
- Data atual: 2023-05-02
- Data penúltima (ID=3): 2023-03-06
- $\text{days\_since\_penultimate\_payment} = \text{2023-05-02} - \text{2023-03-06} = 57 \text{ dias}$

---

### 3.2 Features de Regularidade Temporal

#### 3.2.1 `day_of_month_regularity`

**Definição**: Quão distante o dia do mês está da média histórica (detecta quebra de padrão).

**Fórmula SQL**:
```sql
AVG(DAY(data_lancto)) OVER (PARTITION BY nome_lotacao, destino) as avg_day_of_month
ABS(DAY(data_lancto) - avg_day_of_month) as day_of_month_regularity
```

**Fórmula Matemática**:
$$
\text{day\_of\_month\_regularity} = \left| \text{day}(t_i) - \frac{1}{n}\sum_{j=1}^{n} \text{day}(t_j) \right|
$$

**Cálculo para ID=5**:
- Dia atual: 2 (02/05/2023)
- Dias históricos: [5, 3, 6, 4, 2, 7, 5]
- Média: $\bar{d} = \frac{5+3+6+4+2+7+5}{7} = 4.57$
- $\text{day\_of\_month\_regularity} = |2 - 4.57| = 2.57$

---

#### 3.2.2 `deviation_from_monthly`

**Definição**: Desvio em relação ao padrão de pagamento mensal (30 dias).

**Fórmula SQL**:
```sql
ABS(COALESCE(days_since_last, 30) - 30) as deviation_from_monthly
```

**Fórmula Matemática**:
$$
\text{deviation\_from\_monthly} = |(t_i - t_{i-1}) - 30|
$$

**Cálculo para ID=5**:
- $\text{days\_since\_last\_payment} = 28$
- $\text{deviation\_from\_monthly} = |28 - 30| = 2$

---

#### 3.2.3 `deviation_from_weekly`

**Definição**: Desvio em relação ao padrão de pagamento semanal (7 dias).

**Fórmula SQL**:
```sql
ABS(COALESCE(days_since_last, 7) - 7) as deviation_from_weekly
```

**Fórmula Matemática**:
$$
\text{deviation\_from\_weekly} = |(t_i - t_{i-1}) - 7|
$$

**Cálculo para ID=5**:
- $\text{days\_since\_last\_payment} = 28$
- $\text{deviation\_from\_weekly} = |28 - 7| = 21$

---

### 3.3 Features Estatísticas de Valor

#### 3.3.1 `amount_z_score`

**Definição**: Z-score do valor em relação à média móvel dos últimos 5 pagamentos (normalização estatística).

**Fórmula SQL**:
```sql
AVG(mont_mi) OVER (
    PARTITION BY nome_lotacao, destino 
    ORDER BY data_lancto 
    ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
) as rolling_avg_amount,
STDDEV(mont_mi) OVER (
    PARTITION BY nome_lotacao, destino 
    ORDER BY data_lancto 
    ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
) as rolling_std_amount,
CASE 
    WHEN rolling_std_amount IS NULL OR rolling_std_amount = 0 THEN 0 
    ELSE (mont_mi - rolling_avg_amount) / rolling_std_amount 
END as amount_z_score
```

**Fórmula Matemática**:
$$
\text{amount\_z\_score} = 
\begin{cases}
\frac{v_i - \bar{v}_{\text{rolling}}}{\sigma_{\text{rolling}}}, & \text{se } \sigma_{\text{rolling}} > 0 \\
0, & \text{caso contrário}
\end{cases}
$$

Onde:
- $v_i$ = valor atual (`mont_mi`)
- $\bar{v}_{\text{rolling}}$ = média dos últimos 5 valores
- $\sigma_{\text{rolling}}$ = desvio padrão dos últimos 5 valores

**Cálculo para ID=5**:
- Valor atual: $v_5 = 1600.00$
- Últimos 5 valores (ID=1 a ID=4): [1500, 1520, 1490, 1550]
- Média: $\bar{v} = \frac{1500+1520+1490+1550}{4} = 1515.00$
- Desvio padrão: $\sigma = \sqrt{\frac{\sum (v_j - \bar{v})^2}{4}} = \sqrt{\frac{(15^2 + 5^2 + 25^2 + 35^2)}{4}} = \sqrt{\frac{2200}{4}} = 23.45$
- $\text{amount\_z\_score} = \frac{1600 - 1515}{23.45} = \frac{85}{23.45} = 3.62$

---

#### 3.3.2 `ratio_to_last_amount`

**Definição**: Razão entre o valor atual e o valor anterior (detecta saltos ou quedas abruptas).

**Fórmula SQL**:
```sql
LAG(mont_mi, 1) OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as last_amount,
CASE 
    WHEN last_amount IS NULL OR last_amount = 0 THEN 1.0 
    ELSE mont_mi / last_amount 
END as ratio_to_last_amount
```

**Fórmula Matemática**:
$$
\text{ratio\_to\_last\_amount} = 
\begin{cases}
\frac{v_i}{v_{i-1}}, & \text{se } v_{i-1} > 0 \\
1.0, & \text{caso contrário}
\end{cases}
$$

**Cálculo para ID=5**:
- Valor atual: $v_5 = 1600.00$
- Valor anterior: $v_4 = 1550.00$
- $\text{ratio\_to\_last\_amount} = \frac{1600}{1550} = 1.032$

**Interpretação**:
- $\approx 1.0$: Valor estável
- $> 1.5$: Aumento significativo (possível anomalia)
- $< 0.7$: Redução significativa

---

#### 3.3.3 `coefficient_of_variation_amount`

**Definição**: Coeficiente de variação (CV) dos valores - mede dispersão relativa.

**Fórmula SQL**:
```sql
CASE 
    WHEN rolling_avg_amount IS NULL OR rolling_avg_amount = 0 THEN 0
    ELSE rolling_std_amount / rolling_avg_amount 
END as coefficient_of_variation_amount
```

**Fórmula Matemática**:
$$
\text{coefficient\_of\_variation\_amount} = 
\begin{cases}
\frac{\sigma_{\text{rolling}}}{\bar{v}_{\text{rolling}}}, & \text{se } \bar{v}_{\text{rolling}} > 0 \\
0, & \text{caso contrário}
\end{cases}
$$

**Cálculo para ID=5**:
- $\sigma_{\text{rolling}} = 23.45$ (calculado anteriormente)
- $\bar{v}_{\text{rolling}} = 1515.00$
- $\text{coefficient\_of\_variation\_amount} = \frac{23.45}{1515} = 0.0155$ (1.55%)

**Interpretação**:
- CV baixo ($< 0.1$): Valores consistentes
- CV alto ($> 0.3$): Valores muito variáveis (padrão irregular)

---

### 3.4 Features Categóricas e Contadores

#### 3.4.1 `is_new_destination`

**Definição**: Indicador binário se é o primeiro pagamento ao destino.

**Fórmula SQL**:
```sql
ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as payment_rank,
CASE WHEN payment_rank = 1 THEN 1 ELSE 0 END as is_new_destination
```

**Fórmula Matemática**:
$$
\text{is\_new\_destination} = 
\begin{cases}
1, & \text{se } i = 1 \\
0, & \text{se } i > 1
\end{cases}
$$

**Cálculo para ID=5**:
- Rank do pagamento: 5
- $\text{is\_new\_destination} = 0$

---

#### 3.4.2 `total_payments_to_dest_so_far`

**Definição**: Contador acumulado de pagamentos ao destino.

**Fórmula SQL**:
```sql
ROW_NUMBER() OVER (PARTITION BY nome_lotacao, destino ORDER BY data_lancto) as total_payments_to_dest_so_far
```

**Fórmula Matemática**:
$$
\text{total\_payments\_to\_dest\_so\_far} = i
$$

**Cálculo para ID=5**:
- $\text{total\_payments\_to\_dest\_so\_far} = 5$

---

#### 3.4.3 `doc_manual`

**Definição**: Indicador binário para documentos manuais.

**Fórmula SQL**:
```sql
CASE WHEN doc_tipo IN ('DA', 'DO', 'GR') THEN 1 ELSE 0 END as doc_manual
```

**Fórmula Matemática**:
$$
\text{doc\_manual} = 
\begin{cases}
1, & \text{se doc\_tipo} \in \{\text{DA, DO, GR}\} \\
0, & \text{caso contrário}
\end{cases}
$$

**Cálculo para ID=5**:
- `doc_tipo = 'LC'` (automático)
- $\text{doc\_manual} = 0$

---

#### 3.4.4 `doc_auto`

**Definição**: Indicador binário para documentos automáticos.

**Fórmula SQL**:
```sql
CASE WHEN doc_tipo IN ('LN', 'LC', 'NP') THEN 1 ELSE 0 END as doc_auto
```

**Fórmula Matemática**:
$$
\text{doc\_auto} = 
\begin{cases}
1, & \text{se doc\_tipo} \in \{\text{LN, LC, NP}\} \\
0, & \text{caso contrário}
\end{cases}
$$

**Cálculo para ID=5**:
- `doc_tipo = 'LC'` (automático)
- $\text{doc\_auto} = 1$

---

### 3.5 Feature Adicional do TCN Autoencoder

#### 3.5.1 `log_mont_mi`

**Definição**: Logaritmo natural do valor do pagamento com proteção contra valores zero/negativos.

**Fórmula Python**:
```python
df['log_mont_mi'] = np.log1p(np.maximum(df['mont_mi'], 1e-10))
```

**Fórmula Matemática**:
$$
\text{log\_mont\_mi} = \ln(1 + \max(v_i, 10^{-10}))
$$

Onde:
- $v_i$ = valor do pagamento atual (`mont_mi`)
- $\ln$ = logaritmo natural
- $\max(v_i, 10^{-10})$ = proteção contra valores zero ou negativos

**Cálculo para ID=5**:
- Valor atual: $v_5 = 1600.00$
- $\text{log\_mont\_mi} = \ln(1 + 1600) = \ln(1601) \approx 7.378$

**Objetivo**: A transformação logarítmica comprime valores grandes e expande valores pequenos, tornando a distribuição de valores mais uniforme. Isso ajuda o modelo TCN a:
- Lidar melhor com pagamentos de diferentes magnitudes (R$ 100 vs R$ 100.000)
- Reduzir o impacto de outliers extremos
- Estabilizar o treinamento da rede neural

**Por que apenas no TCN?**: O TCN Autoencoder, por processar sequências temporais mais longas (30 pagamentos), se beneficia mais da normalização logarítmica para capturar padrões em múltiplas escalas de valores ao longo do tempo.

---

## 4. Resumo do Exemplo Calculado

Para o **pagamento ID=5** (SECRETARIA_SAUDE → FORNECEDOR_ALPHA, 2023-05-02, R$ 1600.00):

| Feature | Valor Calculado | Unidade | Modelo |
|---------|----------------|---------|--------|
| `days_since_last_payment` | 28 | dias | Ambos |
| `days_since_penultimate_payment` | 57 | dias | Ambos |
| `day_of_month_regularity` | 2.57 | dias | Ambos |
| `deviation_from_monthly` | 2 | dias | Ambos |
| `deviation_from_weekly` | 21 | dias | Ambos |
| `amount_z_score` | 3.62 | (sem unidade) | Ambos |
| `ratio_to_last_amount` | 1.032 | (razão) | Ambos |
| `coefficient_of_variation_amount` | 0.0155 | (%) | Ambos |
| `is_new_destination` | 0 | binário | Ambos |
| `total_payments_to_dest_so_far` | 5 | contagem | Ambos |
| `doc_manual` | 0 | binário | Ambos |
| `doc_auto` | 1 | binário | Ambos |
| `log_mont_mi` | 7.378 | (log) | TCN apenas |

**Vetor de features - Autoencoder** (12 features):
```
[28, 57, 2.57, 2, 21, 3.62, 1.032, 0.0155, 0, 5, 0, 1]
```

**Vetor de features - TCN Autoencoder** (13 features):
```
[28, 57, 2.57, 2, 21, 3.62, 1.032, 0.0155, 0, 5, 0, 1, 7.378]
```

---

## 5. Processamento nos Modelos

### 5.1 Autoencoder (Processamento Estático)

**Input**: Vetor de **12 features** por pagamento

```python
# Normalização com StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)  # shape: (n_samples, 12)

# Cada pagamento é processado individualmente
model_input = X_scaled[i]  # shape: (12,)
```

**Exemplo para ID=5**:
```
Input shape: (12,)
[28, 57, 2.57, 2, 21, 3.62, 1.032, 0.0155, 0, 5, 0, 1]
     ↓ StandardScaler
[0.32, 0.89, -0.12, -0.45, 1.23, 2.15, 0.05, -0.82, -1.0, 0.41, -1.0, 1.0]
```

**Nota**: O Autoencoder **não utiliza** a feature `log_mont_mi`.

---

### 5.2 TCN Autoencoder (Processamento Temporal)

**Input**: Sequências de 30 pagamentos consecutivos com **13 features cada**

```python
# Normalização com StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)  # shape: (n_samples, 13)

# Criação de sequências temporais (janela deslizante)
sequences = []
for i in range(len(X_scaled) - 30 + 1):
    seq = X_scaled[i:i+30]  # shape: (30, 13)
    sequences.append(seq)

sequences = np.array(sequences)  # shape: (n_sequences, 30, 13)
```

**Exemplo**: Para detectar anomalia no pagamento ID=35, o modelo TCN analisa os **30 pagamentos anteriores** (ID=6 até ID=35) como contexto temporal.

```
Input shape: (30, 13)
[
    [pagamento_ID_6_features (13 valores incluindo log_mont_mi)],   # t=1
    [pagamento_ID_7_features (13 valores incluindo log_mont_mi)],   # t=2
    ...
    [pagamento_ID_35_features (13 valores incluindo log_mont_mi)]   # t=30 (alvo de análise)
]
```

**Arquitetura TCN**:
- **Input**: `(batch, 30, 13)` → Transpose → `(batch, 13, 30)`
- **Encoder**: Conv1d → AvgPool → Conv1d → AvgPool
- **Bottleneck**: `(batch, 16, 5)` - Representação compacta temporal
- **Decoder**: Upsample → Conv1d → Upsample → Conv1d
- **Output**: Reconstrução da sequência `(batch, 13, 30)` → Transpose → `(batch, 30, 13)`

---

## 6. Observações Importantes

### 6.1 Tratamento de Valores Especiais

- **NULL/NaN**: Preenchidos com `0` após cálculo
- **Divisão por zero**: Retorna `1.0` (ratio) ou `0` (z-score, CV)
- **Infinitos**: Substituídos por `0` após cálculos com `log1p()`
- **Clipping**: `amount_z_score` limitado entre `-10` e `10`

### 6.2 Janelas Temporais (Window Functions)

As features estatísticas utilizam janelas deslizantes SQL:
```sql
ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
```

Isso significa:
- Calcula estatísticas considerando os **5 pagamentos anteriores**
- **Exclui o pagamento atual** (evita vazamento de dados)

### 6.3 Normalização

Ambos os modelos aplicam **StandardScaler** (z-score normalization):

$$
x_{\text{normalized}} = \frac{x - \mu}{\sigma}
$$

Onde:
- $\mu$ = média da feature no conjunto de treinamento
- $\sigma$ = desvio padrão da feature no conjunto de treinamento

**Importante**: O scaler é **treinado apenas nos dados de treino** e aplicado sem refittar nos dados de score.

---

## 7. Casos Especiais

### 7.1 Primeiro Pagamento ao Destino

Para o **pagamento ID=1** (primeiro ao destino):

| Feature | Valor | Observação |
|---------|-------|------------|
| `days_since_last_payment` | -1 | Não há pagamento anterior |
| `days_since_penultimate_payment` | -1 | Não há penúltimo |
| `amount_z_score` | 0 | Sem histórico para calcular |
| `ratio_to_last_amount` | 1.0 | Default |
| `coefficient_of_variation_amount` | 0 | Sem histórico |
| `is_new_destination` | 1 | ✅ Primeiro pagamento |
| `total_payments_to_dest_so_far` | 1 | Contagem inicial |

### 7.2 Pagamentos Irregulares

Considere um pagamento anômalo (ID=8, data 2023-07-20, valor 5000.00):

| Feature | Valor | Interpretação |
|---------|-------|---------------|
| `days_since_last_payment` | 15 | Mais rápido que o padrão mensal |
| `amount_z_score` | 8.45 | ⚠️ **Muito acima da média** |
| `ratio_to_last_amount` | 3.27 | ⚠️ **Valor 3x maior** |
| `deviation_from_monthly` | 15 | Quebra do padrão de ~30 dias |

Esses valores altos nas features de valor (`amount_z_score` e `ratio_to_last_amount`) são fortes indicadores de anomalia que os modelos capturam através do **erro de reconstrução**.

---

## 8. Conclusão

Os modelos Autoencoder e TCN Autoencoder utilizam features de engenharia similares, projetadas para capturar:

1. **Padrões temporais**: Intervalos entre pagamentos
2. **Regularidade**: Desvios de padrões mensais/semanais
3. **Anomalias de valor**: Z-scores, razões e variações
4. **Comportamento histórico**: Contadores e indicadores categóricos

**Principais diferenças entre os modelos**:

| Aspecto | Autoencoder | TCN Autoencoder |
|---------|-------------|------------------|
| **Número de features** | 12 | 13 (+ `log_mont_mi`) |
| **Processamento** | Ponto-a-ponto (estático) | Sequência temporal (30 pagamentos) |
| **Input shape** | `(12,)` | `(30, 13)` |
| **Contexto temporal** | Apenas features temporais calculadas | Contexto completo de 30 transações |
| **Arquitetura** | Dense + Dropout | Conv1d + Pooling + Upsample |

A **detecção de anomalias** acontece quando o erro de reconstrução (MSE/Huber Loss) entre o input e o output do modelo é significativamente alto, indicando que aquele pagamento possui características incomuns em relação ao padrão aprendido durante o treinamento. O TCN Autoencoder, ao processar sequências temporais com a feature adicional `log_mont_mi`, consegue capturar padrões mais complexos de evolução temporal dos pagamentos.
