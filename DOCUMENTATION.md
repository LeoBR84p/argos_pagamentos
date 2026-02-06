# Documentação Completa - Sistema de Detecção de Anomalias em Pagamentos

## 📋 Índice

1. [Visão Geral](#visão-geral)
2. [Quick Start](#quick-start)
3. [Instalação e Setup](#instalação-e-setup)
4. [Como Executar](#como-executar)
5. [Arquitetura dos Modelos](#arquitetura-dos-modelos)
6. [Features Utilizadas](#features-utilizadas)
7. [Dashboard](#dashboard)
8. [Standardização de Outputs](#standardização-de-outputs)
9. [Testes](#testes)
10. [Troubleshooting](#troubleshooting)

---

## Visão Geral

Este sistema identifica anomalias em pagamentos utilizando uma abordagem de **ensemble** que combina múltiplos modelos de aprendizado de máquina:

- **Autoencoder**: Rede neural profunda que detecta anomalias por erro de reconstrução
- **Isolation Forest**: Algoritmo baseado em árvore para isolamento de outliers
- **TCN Autoencoder**: Autoencoder com redes convolucionais temporais para padrões sequenciais
- **SARIMA Forecast**: Modelo de série temporal univariado com fallbacks robustos para séries intermitentes
- **Distribuição Quartil**: Método estatístico baseado no Intervalo Interquartil (IQR)
- **Benford**: Análise estatística da distribuição de dígitos (1º, 1º+2º e 2º isolado)
- **Ensemble**: Agregador que combina resultados dos **5 modelos** com pesos ponderados

Os resultados são visualizados em um **Dashboard interativo** desenvolvido em Dash.

---

## Quick Start

### Execução Rápida (5 minutos)

Se você já tem os dados preparados:

```bash
# 1. Executar todos os modelos em sequência
python -m src.autoencoder --step all
python -m src.iso_forest
python -m src.dist_quartil
python -m src.tcn_autoencoder
python -m src.sarima
python -m src.ensemble
python -m benford

# 2. Visualizar resultados no dashboard
python run_dashboard.py
# Acesso: http://localhost:8050
```

**Pré-requisitos**: `input/basepagamentos.csv` deve existir

### Execução Individual (para testes)

```bash
# Testar apenas um modelo
python -m src.ensemble

# Apenas Benford (distribuição de dígitos)
python -m benford
```

---

## Instalação e Setup

### Pré-requisitos

```bash
python 3.x
torch >= 2.0
scikit-learn >= 1.0
pandas >= 1.3
numpy >= 1.20
duckdb >= 0.8
dash >= 2.0
plotly >= 5.0
statsmodels >= 0.14
```

### Configuração Inicial

1. **Disponibilizar arquivo de dados**
   - Coloque `basepagamentos.csv` em `input/`

2. **Configurar datas de treino/score**
   - Edite `src/config.py` (classe `AutoencoderConfig`)
   - Defina `train_start_date`, `train_end_date`, `score_start_date`, `score_end_date`
   - Também edite os pesos do ensemble se necessário (classe `EnsembleConfig`)

3. **Estrutura de diretórios (será criada automaticamente)**

```
fluxo_pagamentos/
├── input/
│   └── basepagamentos.csv
├── output/
│   ├── ae_pag_anomalias.csv
│   ├── iso_pag_anomalias.csv
│   ├── tcn_pag_anomalias.csv
│   ├── dq_pag_anomalias.csv
│   ├── ben_pag_anomalias.csv
│   ├── ensemble_pag_anomalias.csv
│   └── plots/
├── src/
│   ├── autoencoder/
│   ├── iso_forest/
│   ├── tcn_autoencoder/
│   ├── dist_quartil/
│   ├── benford/
│   ├── ensemble/
│   ├── dashboard/
│   └── utils/
└── DOCUMENTATION.md
```

---

## Como Executar

### Pipeline Completo (Recomendado)

Executar todos os modelos em sequência:

```bash
# 1. Autoencoder (treino + score)
python -m src.autoencoder --step all

# 2. Isolation Forest
python -m src.iso_forest

# 3. TCN Autoencoder
python -m src.tcn_autoencoder

# 4. Distribuição Quartil
python -m src.dist_quartil

# 5. SARIMA Forecast
python -m src.sarima

# 6. Ensemble
python -m src.ensemble

# 7. Benford (distribuição de dígitos)
python -m benford

# 8. Dashboard
python run_dashboard.py
```

Acesse o dashboard em: `http://localhost:8050`

### Execução Parcial (Passo-a-Passo)

#### Autoencoder

**Opções de execução:**

```bash
# Pipeline completo (recomendado)
python -m src.autoencoder --step all
# Executa: preparação de dados → treinamento → scoring

# Apenas processamento de dados
python -m src.autoencoder --step data
# Carrega CSV, filtra dados, gera features, exporta Parquet

# Apenas treinamento
python -m src.autoencoder --step train
# Treina modelo com early stopping, salva checkpoint

# Apenas scoring
python -m src.autoencoder --step score
# Calcula anomalias, gera explicações SHAP, exporta resultados

# Pular treinamento (usar modelo existente)
python -m src.autoencoder --step all --no-train
# Executa data + score, reutiliza modelo treinado
```

#### Isolation Forest

```bash
# Pipeline completo (detecção por Isolation Forest)
python -m src.iso_forest
# Executa: processa dados com features → treina modelo → detecta anomalias → exporta
# Nota: Não gera visualizações (plots removidos da estrutura)
```

#### Distribuição Quartil

```bash
# Pipeline completo (detecção IQR)
python -m src.dist_quartil
# Executa: carrega dados → analisa grupos (IQR) → exporta anomalias
# Nota: Não gera visualizações (plots removidos da estrutura)
```

#### TCN Autoencoder

```bash
# Pipeline completo (detecção temporal com TCN)
python -m src.tcn_autoencoder
# Executa: cria sequências → treina TCN → detecta anomalias → SHAP → exporta

# Pular treinamento (usar modelo existente)
python -m src.tcn_autoencoder --no-train
```

#### Benford - Análise de Distribuição de Dígitos

```bash
# Pipeline completo (análise da Lei de Benford)
python -m benford
# Executa:
#   1. Carrega base de pagamentos filtrada por empresa e período (de config.py)
#   2. Extrai primeiro dígito de todos os valores
#   3. Extrai primeiro e segundo dígito em conjunto
#   4. Extrai segundo dígito isolado
#   5. Calcula distribuições teóricas (Lei de Benford)
#   6. Compara com distribuições observadas
#   7. Exporta resultado em ben_pag_anomalias.csv
```

**Configuração** (em `src/config.py` - classe `BenfordConfig`):
```python
target_company: str = "BNDE"        # Empresa a filtrar
start_date: str = "01/01/2025"      # Data início
end_date: str = "31/12/2025"        # Data fim
col_amount: str = "mont_mi"         # Coluna de valores
```

**Saída** (`output/ben_pag_anomalias.csv`):
```
label,digit,theoretical,observed
primeiro_digito,0,0.0,0.001234
primeiro_digito,1,0.301029995664,0.315234
primeiro_digito,2,0.176091259055,0.167890
...
segundo_digito,10,0.041392685159,0.038901
segundo_digito,11,0.038954204979,0.041234
...
segundo_digito_isolado,0,0.119663349308,0.125432
segundo_digito_isolado,1,0.113943352307,0.109876
...
```

#### SARIMA Forecast - Previsão e Detecção de Desvios

**Descrição**: Modelo de séries temporais univariado (ARIMA/SARIMA) que prevê valores mensais de pagamentos e detecta desvios

**Como Executar**:

```bash
# Pipeline completo (treinar e prever)
python -m src.sarima
# Executa: 
#   1. Carrega dados filtrados (emp=BNDE, sem estornos)
#   2. Agrupa mensalmente por (unidade, fornecedor)
#   3. Seleciona ARIMA/SARIMA conforme histórico
#   4. Treina modelos com busca automática (AICc)
#   5. Gera previsões para período de score
#   6. Calcula z-scores e classifica anomalias
#   7. Propaga scores para transações
#   8. Salva modelos em pickle

# Usar modelos salvos (mais rápido - sem retrainamento)
python -m src.sarima --no-train
# Executa: apenas previsão e scoring com modelos já treinados
```

**Pré-requisitos para SARIMA**:
- Arquivo `input/basepagamentos.csv` disponível
- Datas de treino/score configuradas em `src/config.py` (classe `SarimaConfig`)

**Seleção de Modelo** (com otimizações):
- Se n_meses_treino ≥ 18: SARIMA sazonal (m=12)
- Caso contrário: ARIMA simples
- **Estratégia Fallback-First**: Tenta (0,1,1) ARIMA e (0,1,1)(1,1,1,12) SARIMA primeiro
- **Busca Reduzida**: Se fallback falhar, busca em 30 combinações (vs 144 originais)
- **Validação de Dados**: Pula séries com total=0, últimos 6 meses=0, ou >80% zeros

**Saídas**:
- `output/sarima_pagamentos_anomalias_forecast.csv` - Previsões mensais (bottom) com IC 95%
- `output/sarima_pagamentos_anomalias_agregados.csv` - Reconciliação (4 níveis)
- `output/sarima_pagamentos_anomalias.csv` - Score final com todas as colunas + anomalias
- `.duckdb` - Versões em DuckDB dos 3 CSVs

**Classificação de Anomalias** (SARIMA):
- |z| < 1: normal
- 1 ≤ |z| < 2: atenção
- |z| ≥ 2: anomalia (anomalia_binaria=1)

**Persistência**: Modelos salvos em `src/models/sarima/` como pickles (reutilizáveis)

**Tempo esperado**: ~25-30 minutos (treino com otimizações), <1 minuto (sem treino)

**Otimizações Implementadas** (redução de 94% no tempo de execução):

1. **Validação de Dados**:
   - Pula séries com total=0 (forecast=0)
   - Pula séries com últimos 6 meses=0 (forecast=0)
   - Séries com >80% zeros: usa mediana dos últimos 6 valores não-zero

2. **Estratégia Fallback-First**:
   - Tenta (0,1,1) e (0,1,1)(1,1,1,12) primeiro
   - Valida com AIC threshold e qualidade de resíduos
   - ~98% das séries ajustam com fallback

3. **Busca Reduzida**:
   - ARIMA: 6 padrões (vs 18 originais)
   - SARIMA: 24 padrões (vs 72 originais)
   - Total: 30 combinações (vs 144 - redução de 79%)

4. **Paralelização**:
   - 4 workers processando chunks de 500 séries
   - Speedup: ~3.5x com 4 cores
   - Memória eficiente: cada worker ≤500MB

5. **Cache Parquet** (configurável):
   - Pré-computa DataFrame agregado
   - Economiza ~30 segundos por execução

**Config de Otimização** (`src/config.py` - `SarimaConfig`):
```python
# Validação
min_months_required: int = 2
zero_threshold_pct: float = 0.80
last_n_months_check: int = 6

# Fallback
use_simple_fallback_first: bool = True
fallback_aic_threshold: float = 10.0

# Resíduos
residual_variance_threshold: float = 2.0
residual_mean_threshold: float = 0.1
residual_acf_lag1_threshold: float = 0.7

# Paralelização
n_jobs: int = 4
chunk_size: int = 500

# Cache
use_aggregated_cache: bool = True
```

**Performance**:
- Séries processadas: ~7,225
- Model fits (antes): ~1,040,400
- Model fits (depois): ~15,600 (98.5% redução)
- Tempo (antes): ~40-50 horas sequencial
- Tempo (depois): ~25-30 minutos paralelo

##### Estratégia de Fallbacks do SARIMA

**Fluxo Hierárquico** (em `src/sarima/model.py`):

```
Entrada: Série temporal y
       ↓
┌─────────────────────────────────────────┐
│ 1. VALIDAÇÃO DA SÉRIE                   │
├─────────────────────────────────────────┤
│ • Total = 0?                  → forecast = 0.0
│ • Últimos 6 meses = 0?        → forecast = 0.0
│ • % zeros > 80%?              → forecast = median(últimos 6 não-zero)
│ • Se válida, continuar        →  encaminhar para detectar intermitência
└─────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────┐
│ 2. DETECÇÃO DE INTERMITÊNCIA (→ TSB)    │
├─────────────────────────────────────────┤
│ Critérios para usar TSB em vez de ARIMA│
│ • n_nonzero < 3 meses?        → TSB
│ • max_gap_entre_valores > 6?  → TSB
│ • densidade_valores < 20%?    → TSB
│                                         │
│ Se SIM: usar Temporal Simple Baseline   │
│ Se NÃO: continuar para ARIMA/SARIMA    │
└─────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────┐
│ 3. FALLBACK SIMPLES                     │
├─────────────────────────────────────────┤
│ Configurado: use_simple_fallback_first  │
│                                         │
│ a) Tentar SARIMA(0,1,1)(1,1,1,12)      │
│    Se n_meses ≥ 18 é sazonal?          │
│    └─ Validar AIC ≤ baseline + 10      │
│    └─ Validar qualidade de resíduos    │
│    └─ Se OK: USE Este modelo           │
│                                         │
│ b) Se a) falhar, tentar ARIMA(0,1,1)  │
│    └─ Validar AIC ≤ baseline + 10      │
│    └─ Validar qualidade de resíduos    │
│    └─ Se OK: USE Este modelo           │
│                                         │
│ ~ 98% das séries ajustam com fallback   │
└─────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────┐
│ 4. BUSCA LIMITADA (se fallback falhou)  │
├─────────────────────────────────────────┤
│ Apenas se fallback simples não funciona │
│ (raramente necessário)                  │
│                                         │
│ SARIMA grid:                            │
│   p,d,q ∈ {0,1}² × {0,1}               │
│   P,D,Q ∈ {0,1}² × {1}                 │
│   → 24 combinações (vs 72 originais)    │
│                                         │
│ ARIMA grid:                             │
│   p,d,q ∈ {0,1}² × {0,1,2}             │
│   → 6 combinações (vs 18 originais)     │
│                                         │
│ Total: 30 combinações (vs 144)          │
│ Redução: 79% menos ajustes              │
└─────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────┐
│ 5. FALLBACK FINAL (último recurso)      │
├─────────────────────────────────────────┤
│ Se todos os passos acima falharem:      │
│ → forecast = mediana(últimos 6 meses)   │
│                                         │
│ Se houver exceção:                      │
│ → forecast = mediana(últimos 6 meses)   │
│ → fallback_reason = "excecao_..."       │
└─────────────────────────────────────────┘
       ↓
    Retorna forecast com intervalo de confiança
```

**Validação de Resíduos** (aplicada após cada ajuste):
- Variância não excessiva: `var(resíduos) ≤ 2.0 × var(fitted values)`
- Média próxima a zero: `|mean(resíduos)| ≤ 0.1`
- ACF lag-1 baixo: `|ρ₁| ≤ 0.7` (sem correlação serial forte)

**Razões de fallback registradas** (arquivo de output `fallback_reason` column):
```
intermitente_poucos_dados(n_nonzero=2)      (TSB aplicado)
intermitente_gap_grande(max_gap=8)          (TSB aplicado)
intermitente_baixa_densidade(ratio=0.15)    (TSB aplicado)
total_zero                                  (Validação)
ultimos_6_meses_zero                        (Validação)
muitos_zeros(pct=82.5%)                     (Validação com fallback)
median_last6meses                           (Último recurso)
excecao_median6meses                        (Exceção tratada)
```

##### Temporal Simple Baseline (TSB) para Séries Intermitentes

**O que é TSB?**

TSB é um modelo de linha de base (baseline) para séries de tempo intermitentes e esparsas - aquelas com muitos períodos sem valores. Em vez de tentar ajustar ARIMA (que exige dados mais contínuos), o TSB implementa uma abordagem probabilística simples e robusta.

**Quando usar TSB?**

O modelo SARIMA é automaticamente substituído por TSB quando a série atende a UM dos critérios:

1. **Muito poucos valores não-zero**: `n_nonzero < 3 meses`
   - Exemplo: Fornecedor A recebeu apenas 2 pagamentos em 24 meses histórico
   - Motivo: SARIMA precisa de pelo menos 2-3 períodos com dados para estimar padrões

2. **Grandes gaps entre valores**: `max_gap_entre_pagamentos ≥ 6 meses`
   - Exemplo: Fornecedor B pagou em jan, depois apenas em ago (gap=6 meses)
   - Motivo: ARIMA assume continuidade; gaps quebram essa suposição

3. **Baixa densidade de dados**: `% valores não-zero < 20%`
   - Exemplo: Fornecedor C pagou 2x em 12 meses (densidade = 16.7%)
   - Motivo: Dados muito esparsos levam a estimativas instáveis

**Características do TSB**:
- ✓ Não assume série estacionária
- ✓ Não requer muitos dados
- ✓ Sempre converge (sem erros de ajuste)
- ✓ Fornece previsão probabilística
- ✓ Adequado para padrões irregulares
- ✗ Não captura tendências complexas

**Como funciona o TSB?**

O TSB calcula dois parâmetros através de atualizações sequenciais:

1. **p** = Probabilidade de ocorrência de pagamento em um período
   - Inicialmente: `p₀ = mean(I_t)` onde I_t = 1 se y_t > 0, else 0
   - Iterativamente atualizado: `p ← p + α × (I_t - p)` (com α = 0.1)
   - Final: `p_final` convergido após varrer toda a série

2. **q** = Valor médio quando há pagamento
   - Inicialmente: `q₀ = mean(y_t | y_t > 0)` (média apenas dos valores > 0)
   - Iterativamente atualizado: `q ← q + β × (y_t - q)` quando y_t > 0 (com β = 0.1)
   - Final: `q_final` convergido

**Previsão TSB**:
```
y_forecast(t) = p × q

y_lower = y_forecast × 0.7  (intervalo -30%)
y_upper = y_forecast × 1.3  (intervalo +30%)
```

**Parâmetros de configuração** (em `src/config.py`):
```python
# Critérios para detectar intermitência
tsb_min_nonzero: int = 3  # Mínimo valores não-zero para TSB
tsb_max_gap: int = 6      # Máximo gap tolerado (meses)
tsb_min_ratio: float = 0.20  # Densidade mínima (20%)

# Atualizações sequenciais
tsb_alpha: float = 0.1  # Taxa de aprendizado para p
tsb_beta: float = 0.1   # Taxa de aprendizado para q
```

**Exemplo prático do TSB**:

```
Série histórica (24 meses): 
  [100,   0, 150,   0,   0, 120,   0,   0,   0,   0,   0,   0,    # Meses 1-12
     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0]    # Meses 13-24

Critérios:
- n_nonzero = 3 (critério 1 ativado: YES)
- max_gap = 12 meses (critério 2 ativado: YES)  
- densidade = 3/24 = 12.5% (critério 3 ativado: YES)

Resultado: USAR TSB (ao menos um critério atendido)

─── Cálculo do TSB ───

Indicador I_t (1=pago, 0=não pago):
[1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

p₀ = mean(I_t) = 3/24 = 0.125  (inicialmente)

Após atualização sequencial:
p_final ≈ 0.13  (≈13% chance de pagamento em novo período)

Valores não-zero: [100, 150, 120]
q₀ = mean(y_nonzero) = (100 + 150 + 120)/3 = 123.33  (inicialmente)

Após atualização sequencial:
q_final ≈ 123.33  (sem mudança, pois convergiu rapidamente)

─── Previsão ───
forecast = p_final × q_final = 0.13 × 123.33 ≈ 16.03

Intervalo de confiança (±30%):
lower = 16.03 × 0.70 ≈ 11.22
upper = 16.03 × 1.30 ≈ 20.84

Resultado: y_pred ≈ 16, IC = [11.2 .. 20.8]
```

**Vantagens do TSB para pagamentos**:
- ✓ Apropriado para fornecedores esporádicos (recebem ocasionalmente)
- ✓ Mais estável que ARIMA para séries muito esparsas
- ✓ Rápido computacionalmente
- ✓ Sempre converge (sem erros de ajuste)
- ✓ Fornece intervalo de confiança

**Output do SARIMA com TSB**:

Quando uma série usa TSB, o output CSV contém:
```
emp,unidad,fornecedor,mes_score,y_real,y_prev,z_score,nivel_anomalia,fallback_reason
BNDE,UN001,FORN_A,2025-01,0,15.03,1.2,atenção,intermitente_poucos_dados(n_nonzero=3)
```

O campo `fallback_reason` permite rastrear quais séries usaram TSB e por quê.

#### Ensemble - Agregação de 5 Modelos

**Descrição**: Combina resultados de 5 modelos (Autoencoder, Isolation Forest, TCN, SARIMA, Distribuição Quartil) com pesos ponderados para decisão final

**Como Executar**:

```bash
# Pipeline completo (agregação)
python -m src.ensemble
# Executa: 
#   1. Carrega anomalias de todos os 5 modelos
#   2. Agrega com pesos ponderados
#   3. Exporta em CSV e DuckDB
```

**Pré-requisitos para Ensemble**:
- Todos os 5 modelos devem ter sido executados anteriormente
- Arquivos de anomalias devem existir em `output/`:
  - `ae_pagamentos_anomalias.csv` (Autoencoder)
  - `iso_pagamentos_anomalias.csv` (Isolation Forest)
  - `tcn_pagamentos_anomalias.csv` (TCN Autoencoder)
  - `sarima_pagamentos_anomalias.csv` (SARIMA Forecast) ⭐ **NOVO**
  - `dq_pagamentos_anomalias.csv` (Distribuição Quartil)

**Estrutura do Ensemble** (5 modelos):

| Modelo | Peso | Descrição |
|--------|------|-----------|
| **Autoencoder (AE)** | 30% (0.30) | Erro de reconstrução neuronal |
| **TCN Autoencoder** | 30% (0.30) | Temporal sequence pattern detection |
| **Isolation Forest (ISO)** | 15% (0.15) | Anomalias estatísticas |
| **SARIMA Forecast** ⭐ | 15% (0.15) | Desvios de série temporal |
| **Distribuição Quartil (DQ)** | 10% (0.10) | Anomalias por IQR |
| **Total** | **100%** | |

**Normalização de Pesos**:
```python
# Em src/config.py - EnsembleConfig.get_weights()
weights = {
    'ae': 0.30,
    'tcn': 0.30,
    'iso': 0.15,
    'sarima': 0.15,  # Novo
    'dq': 0.10
}
# Sum = 1.0 (implicitamente normalizado)
```

**Saída do Ensemble**:
- `output/ensemble_pagamentos_anomalias.csv` - Anomalias agregadas
- `output/ensemble_pagamentos_anomalias.duckdb` - Banco de dados das anomalias

**Colunas Importantes no Output**:
- `id`: Identificador único da transação
- `ensemble_score`: Score agregado (soma ponderada 0.0 a 1.0)
- `detected_by`: Modelos que detectaram a anomalia (ex: "AE,SARIMA,ISO")
- `model_count`: Número de modelos que flagraram como anomalia (1-5)

**Exemplo de Scores**:
1. Detectado por AE (0.30) + TCN (0.30) + SARIMA (0.15) = **0.75**
2. Detectado por apenas ISO (0.15) = **0.15**
3. Detectado por todos os 5 modelos = **1.00**
4. Detectado por AE (0.30) + TCN (0.30) + ISO (0.15) + SARIMA (0.15) = **0.90**

**Distribuição esperada de model_count**:
- 1 modelo: ~95.5% (anomalias singulares)
- 2 modelos: ~3.6% (anomalias com consenso moderado)
- 3 modelos: ~0.7% (anomalias com consenso forte) ⭐ **Dashboard mostra essa faixa**
- 4 modelos: ~0.2% (anomalias com consenso muito forte)
- 5 modelos: ~0.0% (anomalias com consenso total)

#### Dashboard

```bash
python run_dashboard.py
# Acesso: http://localhost:8050
```

## Arquitetura dos Modelos

### 1. Autoencoder (`src/autoencoder`)

**Tipo**: Rede neural profunda com encoder-decoder simétrico

**Objetivo**: Detectar anomalias por alto erro de reconstrução

**Arquitetura**:
- Input: 15 features
- Encoder: [64, 32, 16] com ReLU + Dropout
- Bottleneck: 8 dimensões (compressão)
- Decoder: [16, 32, 64, 15] (espelho)

**Treinamento**:
- Loss: MSE (Mean Squared Error)
- Optimizer: Adam com weight decay
- Learning rate: 1e-3 com scheduler adaptativo
- Early stopping: se validação não melhora em 15 épocas

**Output**: `output/ae_pag_anomalias.csv`

---

### 2. Isolation Forest (`src/iso_forest`)

**Tipo**: Algoritmo baseado em árvore

**Objetivo**: Isolar observações anormais

**Lógica**:
- Isola observações usando recurso aleatório e valor aleatório
- Anomalias precisam de menos divisões para isolação
- Score baseado no path length na árvore

**Parâmetros**:
- `n_estimators`: 100 (número de árvores)
- `contamination`: 0.1 (fração esperada de anomalias)
- `random_state`: 42 (reprodutibilidade)

**Pipeline**:
1. Imputação de valores faltantes
2. Encoding de variáveis categóricas
3. Escalamento de variáveis numéricas
4. Treinamento do Isolation Forest

**Output**: `output/iso_pag_anomalias.csv`

---

### 3. TCN Autoencoder (`src/tcn_autoencoder`)

**Tipo**: Autoencoder baseado em Redes Convolucionais Temporais

**Objetivo**: Capturar padrões temporais em sequências de pagamentos

**Característica Principal**: Analisa últimos N pagamentos como sequência

**Arquitetura**:
- Encoder: 4 blocos temporais com channels [64→128→128→256]
- Latent space: compressão temporal
- Decoder: 4 blocos inversos [256→128→128→64]
- Batch normalization na camada de compressão

**Sequência**:
- Tamanho: 30 últimos pagamentos
- Stride: 1 (janela deslizante)

**Pré-processamento Adicional**:
- RobustScaler (resistente a outliers)
- Log transform em `mont_mi` e `ratio_to_last_amount`
- Clipping de `amount_z_score` entre -10 e +10

**Treinamento**:
- Learning rate: 1e-3
- Batch size: 32
- Epochs: 150
- Scheduler: ReduceLROnPlateau (reduz LR se não melhora)

**Output**: `output/tcn_pag_anomalias.csv`

---

### 4. Distribuição Quartil (`src/dist_quartil`)

**Tipo**: Método estatístico univariado

**Objetivo**: Detectar valores fora do intervalo normal (IQR)

**Lógica**:

```
Para cada lotação:
  Q1 = Percentil 25%
  Q3 = Percentil 75%
  IQR = Q3 - Q1
  
  Limite_Inferior = Q1 - 3.0 × IQR
  Limite_Superior = Q3 + 3.0 × IQR
  
  Se valor < Limite_Inferior ou valor > Limite_Superior:
    Anomalia = 1
  Senão:
    Anomalia = 0
```

**Score**:
- Anomalia: 1.0
- Normal: 0.0

**Output**: `output/dq_pag_anomalias.csv`

---

### 5. Benford (`src/benford`)

**Tipo**: Análise estatística de distribuição de dígitos

**Objetivo**: Detectar anomalias baseado na Lei de Benford

**Lei de Benford**: A probabilidade do primeiro dígito significativo ser $d$ é:
$$P(d) = \log_{10}\left(1 + \frac{1}{d}\right)$$

**Análises Realizadas**:

1. **Primeiro dígito** (1-9): Detecta se os valores seguem a distribuição esperada
   - Dígito 0 tem probabilidade teórica = 0
   - Dígito 1 tem probabilidade teórica ≈ 30.1%
   - Dígito 9 tem probabilidade teórica ≈ 4.6%

2. **Primeiro e segundo dígito em conjunto** (10-99): Padrão mais fino de análise

3. **Segundo dígito isolado** (0-9): Observação de anomalias no segundo dígito
   - Distribuição menos óbvia que o primeiro dígito

**Metodologia**:
1. Carrega arquivo `input/basepagamentos.csv`
2. Filtra por empresa (default: BNDE) e período (default: 01/01/2025 - 31/12/2025)
3. Extrai dígitos de `mont_mi` (valores de pagamento)
4. Calcula distribuições observadas
5. Compara com distribuições teóricas de Benford
6. Exporta em CSV com 4 colunas: `label`, `digit`, `theoretical`, `observed`

**Configuração** (em `src/config.py`):
```python
class BenfordConfig:
    target_company: str = "BNDE"
    start_date: str = "01/01/2025"
    end_date: str = "31/12/2025"
```

**Output**: `output/ben_pag_anomalias.csv`

---

### 6. Ensemble (`src/ensemble`)

**Tipo**: Agregador de múltiplos modelos

**Objetivo**: Combinar detecções de todos os modelos

**Estratégia**: Soma ponderada das detecções

**Pesos**:
```
Autoencoder:      30%
TCN Autoencoder:  30%
Isolation Forest: 25%
Dist Quartil:     15%
```

**Cálculo do Score Final**:
```
score_final = (0.30 × score_ae) + 
              (0.30 × score_tcn) + 
              (0.25 × score_iso) + 
              (0.15 × score_dq)
```

**Detecção Final**:
- Score ≥ 0.5 = **Anomalia**
- Score < 0.5 = **Normal**

**Output**: `output/ensemble_pag_anomalias.csv`

---

### 7. SARIMA Forecast (`src/sarima`)

**Tipo**: Modelo de séries temporais univariado (ARIMA/SARIMA) com otimizações de performance

**Objetivo**: Prever valores mensais de pagamentos e detectar desvios (anomalias)

**Seleção de Modelo** (otimizada):
- Se n_meses_treino ≥ 18: **SARIMA sazonal** com período m=12
- Caso contrário: **ARIMA não-sazonal**
- **Estratégia Fallback-First**:
  - Tenta (0,1,1) ARIMA e (0,1,1)(1,1,1,12) SARIMA primeiro (~98% sucesso)
  - Valida com AIC ≤ baseline+10 e qualidade de resíduos
- **Busca Reduzida** (se fallback falhar):
  - ARIMA: 6 padrões [(0,1,0), (0,1,1), (1,1,0), (1,1,1), (0,2,1), (1,0,1)]
  - SARIMA: 24 combinações (6 ARIMA × 4 sazonais)
  - Total: 30 vs 144 originais (79% redução)
- **Validação de Séries**:
  - Total=0 ou últimos 6 meses=0 → forecast=0 (pula fitting)
  - >80% zeros → forecast=mediana dos últimos 6 não-zeros

**Estrutura Hierárquica**:
- **Nível Bottom** (modelagem): Série por (nome_lotacao, destino)
- **Reconciliação Bottom-Up** (sem ajuste estatístico):
  - Por unidade: soma de séries da mesma `nome_lotacao`
  - Por fornecedor: soma de séries do mesmo `destino`
  - Total geral: soma de todas as séries

**Cálculo do Score de Anomalia**:

1. **Erro Relativo Simétrico** (por mês e série):
   $$\text{err\_rel} = \frac{y_{real} - y_{prev}}{\max\left(\frac{|y_{real}| + |y_{prev}|}{2}, \epsilon\right)}$$
   - Regra: Se y_real=0 e y_prev=0 → err_rel=0
   - eps = 1e-6 (proteção contra divisão por zero)

2. **Padronização (Z-Score)**:
   - Calcular média e desvio padrão de err_rel no período de treino (por série)
   - $$z = \frac{\text{err\_rel} - \mu_{train}}{\sigma_{train}}$$
   - Fallback se σ=0: normal se y_real=y_prev, anomalia caso contrário

3. **Classificação**:
   - |z| < 1: **normal**
   - 1 ≤ |z| < 2: **atenção**
   - |z| ≥ 2: **anomalia** (anomalia_binaria=1)

**Pipeline** (otimizado com paralelização):
1. Carga e filtragem (emp=BNDE, sem estornos)
2. Agregação mensal por (nome_lotacao, destino)
3. Preenchimento de meses faltantes com y=0
4. **Validação**: Filtra séries degeneradas (total=0, últimos 6m=0, >80% zeros)
5. **Paralelização**: Divide em chunks de 500 séries, processa em 4 workers
6. **Fitting otimizado**: Fallback-first → busca reduzida se necessário
7. Forecast para período de score
8. Cálculo de z-scores e classificação
9. Propagação de scores para transações
10. Persistência de modelos em pickle

**Saídas**:
- `sarima_pagamentos_anomalias_forecast.csv`: Previsões mensais (bottom) com IC 95%
- `sarima_pagamentos_anomalias_agregados.csv`: Reconciliação (4 níveis: bottom/unidade/fornecedor/geral)
- `sarima_pagamentos_anomalias.csv`: Score final com todas as colunas + anomalias
- `.duckdb`: Versões em DuckDB dos 3 CSVs

**Execução**:
```bash
# Treinar novos modelos (otimizado - ~25-30 min)
python -m src.sarima

# Usar modelos salvos (mais rápido - <1 min)
python -m src.sarima --no-train
```

**Tempo esperado**: 
- Com treino: ~25-30 minutos (otimizado, 4 cores)
- Sem treino: <1 minuto

**Persistência**: Modelos salvos em `src/models/sarima/` como pickles reutilizáveis

**Arquitetura de Otimização**:
- [`src/sarima/model.py`](src/sarima/model.py): Validação, fallback, busca reduzida
- [`src/sarima/parallel.py`](src/sarima/parallel.py): Paralelização com chunks
- [`src/sarima/io.py`](src/sarima/io.py): Cache Parquet, conversão de tipos

**Performance** (comparação antes/depois):
- Model fits: 1,040,400 → 15,600 (98.5% redução)
- Tempo sequencial: ~40-50h → ~1.5-2h
- Tempo paralelo (4 cores): N/A → ~25-30 min (94% redução total)
- Séries processadas: ~7,225 (6,000 válidas após filtragem)

**Output**: `output/sarima_pagamentos_anomalias.csv`, `output/sarima_pagamentos_anomalias_agregados.csv`, `output/sarima_pagamentos_anomalias_forecast.csv`

---

## Features Utilizadas

Todas os modelos utilizam as seguintes features de engenharia:

| Feature | Descrição | Fórmula |
|---------|-----------|---------|
| `days_since_last_payment` | Dias desde último pgto | `data_atual - data_anterior` (por lotação/destino) |
| `days_since_penultimate_payment` | Dias desde penúltimo pgto | `data_atual - data_ante_anterior` |
| `day_of_month_regularity` | Regularidade do dia | `\|dia_atual - média_dia_mes_histórico\|` |
| `deviation_from_monthly` | Desvio de mês | `\|days_since_last - 30\|` |
| `deviation_from_weekly` | Desvio de semana | `\|days_since_last - 7\|` |
| `amount_z_score` | Z-Score do valor | `(valor - média_móvel) / desvio_padrão_móvel` |
| `ratio_to_last_amount` | Razão vs último valor | `valor_atual / valor_anterior` |
| `coefficient_of_variation_amount` | Variabilidade | `desvio_padrão_móvel / média_móvel` |
| `is_new_destination` | Novo destino | 1 se 1º pagto, 0 caso contrário |
| `total_payments_to_dest_so_far` | Total de pgtos | Contagem cumulativa por destino |
| `log_mont_mi` | Log do valor | `ln(mont_mi)` (IF, TCN) |

### Cálculos Detalhados

**Z-Score do Valor**:
- Média móvel dos últimos 5 pagamentos
- Desvio padrão dos últimos 5 pagamentos
- Z-Score = (valor - média) / desvio

**Regularidade do Dia do Mês**:
- Calcula dia do mês médio histórico
- Diferença absoluta do dia atual

**Razão vs Último Valor**:
- Compara valor atual com anterior
- Usado para detectar mudanças abruptas

---

## Dashboard

Interface interativa para análise dos resultados.

### Como Acessar

```bash
python run_dashboard.py
```

Acesse em: `http://localhost:8050`

### Abas Disponíveis

1. **Visão Geral** (`tab1_overview`)
   - KPIs: Total registros, anomalias, valor total, valor anômalo
   - Gráficos: Anomalias por modelo, evolução temporal, consenso

2. **Isolation Forest** (`tab2_iso_forest`)
   - Distribuição de scores
   - Scatter plot: Score vs Valor

3. **Autoencoder** (`tab3_autoencoder`)
   - Erro de reconstrução vs Valor
   - Distribuição de erros

4. **TCN** (`tab4_tcn`)
   - Erro de reconstrução temporal
   - Padrões sequenciais

5. **Dist. Quartil** (`tab5_dist_quartil`)
   - Boxplots por lotação
   - Limites IQR

6. **Explicabilidade** (`tab6_explainability`)
   - Análise SHAP (Shapley Values)
   - Importância de features para anomalias

7. **Features** (`tab7_features`)
   - Matriz de correlação
   - VIF (multicolinearidade)
   - Análise Fatorial

8. **Redução Dimensional** (`tab8_dim_reduction`)
   - PCA 2D/3D
   - t-SNE para clusters
   - K-Means

9. **Clustering** (`tab9_clustering`)
   - Perfilamento de grupos
   - K-Means nos dados originais

10. **Drift** (`tab10_drift`)
    - Monitoramento de distribuição
    - Comparação Treino vs Validação vs Score

11. **Exportação** (`tab11_export`)
    - Geração de PDF com todos os gráficos
    - Download de CSV filtrado

12. **Detalhamento** (`tab12_detalhamento`)
    - Análise linha-por-linha
    - Detalhes de cada anomalia

13. **SARIMA Forecast** (`tab13_sarima`)
    - Previsões mensais vs realizados
    - Distribuição de z-scores e classificações
    - Séries temporais interativas
    - Filtros por unidade e fornecedor

---

## Standardização de Outputs

Todos os modelos geram outputs padronizados através da classe `AnomalyOutputStandardizer`.

### Colunas Obrigatórias

```python
{
    'id':               # Identificador único
    'data_lancto':      # Data (formato: DD/MM/YYYY)
    'mont_mi':          # Montante (2 decimais, vírgula)
    'nome_lotacao':     # Unidade administrativa
    'emp':              # Empresa
    'no_doc':           # Número do documento
    'destino':          # Destino do pagamento
    'user':             # Usuário que fez lançamento
    'doc_tipo':         # Tipo de documento
    'anomaly_score':    # Score normalizado [0-1]
    'anomaly_label'     # 1=Anomalia, 0=Normal
}
```

### Formatação

- **Datas**: DD/MM/YYYY
- **Floats**: 2 decimais, vírgula como separador decimal
- **Separador CSV**: ponto-e-vírgula (;)

### Arquivos de Saída

```
output/
├── ae_pagamentos_anomalias.csv          (Autoencoder)
├── ae_pagamentos_anomalias.duckdb
├── iso_pagamentos_anomalias.csv         (Isolation Forest)
├── iso_pagamentos_anomalias.duckdb
├── tcn_pagamentos_anomalias.csv         (TCN)
├── tcn_pagamentos_anomalias.duckdb
├── dq_pagamentos_anomalias.csv          (Dist Quartil)
├── dq_pagamentos_anomalias.duckdb
├── ben_pagamentos_anomalias.csv         (Benford)
├── sarima_pagamentos_anomalias.csv      (SARIMA - scores)
├── sarima_pagamentos_anomalias.duckdb
├── sarima_pagamentos_anomalias_forecast.csv      (SARIMA - previsões)
├── sarima_pagamentos_anomalias_forecast.duckdb
├── sarima_pagamentos_anomalias_agregados.csv     (SARIMA - reconciliação)
├── sarima_pagamentos_anomalias_agregados.duckdb
├── ensemble_pagamentos_anomalias.csv    (Ensemble)
└── ensemble_pagamentos_anomalias.duckdb
```

---

### Estrutura de Arquivos por Modelo

```
src/autoencoder/
├── __main__.py           (orquestrador CLI)
├── io.py                 (módulo consolidado)
│   ├── Autoencoder       (modelo PyTorch)
│   ├── DataPipeline      (feature engineering)
│   ├── ModelTrainer      (treinamento)
│   └── ModelScorer       (scoring + SHAP)
└── model/
    ├── model_checkpoint.pt
    └── training_metadata.json

src/iso_forest/
├── __main__.py           (orquestrador)
├── io.py                 (módulo consolidado)
│   ├── DataProcessor     (carrega dados + features)
│   ├── AnomalyDetector   (treina e prediz com Isolation Forest)
│   └── ResultsExporter   (exportação padronizada)
└── model/
    └── iso_forest_model.pkl

src/tcn_autoencoder/
├── __main__.py           (orquestrador)
├── io.py                 (módulo consolidado)
│   ├── TCNModel          (arquitetura TCN Autoencoder)
│   ├── TCNDataProcessor  (sequências temporais + features)
│   ├── TCNTrainer        (treinamento com early stopping)
│   ├── TCNScorer         (anomalias + SHAP explainability)
│   └── ResultsExporter   (exportação padronizada)
└── model/
    └── tcn_autoencoder.pth

src/dist_quartil/
├── __main__.py           (orquestrador)
└── io.py                 (módulo consolidado)
    ├── DataProcessor     (carrega e filtra dados)
    ├── QuartilAnalyzer   (análise IQR)
    └── ResultsExporter   (exportação padronizada)

src/sarima/
├── __main__.py           (orquestrador com paralelização)
├── io.py                 (módulo consolidado)
│   ├── SarimaDataProcessor    (carga + agregação mensal)
│   ├── SarimaScorer          (z-scores e classificação)
│   ├── SarimaOutputWriter    (exportação 3 CSVs + DuckDB)
│   └── SarimaArtifactManager (persistência de modelos)
├── model.py              (ARIMA/SARIMA otimizado)
│   ├── SarimaModel       (validação, fallback, busca reduzida)
│   ├── _validate_series  (filtra séries degeneradas)
│   ├── _try_fallback     (tenta modelos simples primeiro)
│   └── _search_limited   (busca em 30 combinações)
├── parallel.py           (paralelização)
│   └── ParallelSarimaFitter  (chunks de 500 séries, 4 workers)
└── model/
    └── *.pkl             (modelos persistidos)

src/ensemble/
├── __main__.py
├── config.py
├── aggregator.py
├── runner.py
└── exporter.py

src/dashboard/
├── app.py
├── config.py
├── data_loader.py
└── tabs/
    ├── tab1_overview.py
    ├── tab2_iso_forest.py
    ├── tab3_autoencoder.py
    ├── tab4_tcn.py
    ├── tab5_dist_quartil.py
    ├── tab6_explainability.py
    ├── tab7_features.py
    ├── tab8_dim_reduction.py
    ├── tab9_clustering.py
    ├── tab10_drift.py
    ├── tab11_export.py
    ├── tab12_detalhamento.py
    └── tab13_sarima.py

src/utils/
├── output_standardizer.py
└── __init__.py
```

---

