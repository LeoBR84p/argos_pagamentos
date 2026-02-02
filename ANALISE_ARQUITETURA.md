# Análise Detalhada: Autoencoder vs TCN Autoencoder

**Data**: 21 de Janeiro de 2026  
**Objetivo**: Documentação completa da arquitetura, entrada de dados, pré-processamento e configuração de treinamento de ambos os modelos.

---

## 📋 Índice

1. [Dados e Formatação de Entrada](#1️⃣-dados-e-formatação-de-entrada)
2. [Pré-processamento e Escala do Erro](#2️⃣-pré-processamento-e-escala-do-erro)
3. [Arquitetura Autoencoder Denso](#3️⃣-arquitetura-autoencoder-denso-mlp)
4. [Arquitetura TCN Autoencoder](#4️⃣-arquitetura-tcn-autoencoder)
5. [Setup de Treinamento](#5️⃣-setup-de-treinamento)
6. [Resumo Comparativo](#resumo-comparativo)

---

## 1️⃣ Dados e Formatação de Entrada

### Tipo de Dado
- **Ambos modelos**: Tabular puro (não série temporal bruta)
- **Fonte**: Transações de pagamento com 12 features engenheiradas

### Features de Entrada (idênticas em ambos)

```
1. days_since_last_payment              - Dias desde último pagamento
2. days_since_penultimate_payment       - Dias desde penúltimo pagamento
3. day_of_month_regularity              - Regularidade do dia do mês
4. deviation_from_monthly               - Desvio do padrão mensal
5. deviation_from_weekly                - Desvio do padrão semanal
6. amount_z_score                       - Z-score do valor (rolling window)
7. ratio_to_last_amount                 - Razão para valor anterior
8. coefficient_of_variation_amount      - Coeficiente de variação
9. is_new_destination                   - Flag: novo destino? (1/0)
10. total_payments_to_dest_so_far       - Número total de pagamentos para destino
11. doc_manual                          - Flag: documento manual? (1/0)
12. doc_auto                            - Flag: documento automático? (1/0)
```

**Total**: 12 features, **nenhuma normalização adicional** (apenas StandardScaler global)

### Formato de Tensor de Entrada

| Modelo | Shape | Descrição |
|--------|-------|-----------|
| **AE Denso** | `(batch, 12)` | Vetor simples, denso (tabular puro) |
| **TCN** | `(batch, 30, 12)` | Sequência temporal: (batch, time_steps=30, channels=12) |

**Transpose em TCN**: Sim! 
```python
x.transpose(1, 2)  # (batch, 30, 12) → (batch, 12, 30) para PyTorch Conv1d
```
[src/tcn_autoencoder/io.py#L126](src/tcn_autoencoder/io.py#L126)

### Janela Temporal (TCN)

- **T (sequence_length)**: 30 passos [config.py#L192](src/config.py#L192)
- **Stride**: Não há sobreposição; janelas consecutivas sem skip
- **Padding em treino**: Sem padding de dados históricos (começa do primeiro registro)
- **Padding em score**: Zera 29 linhas iniciais (T-1 pads)  
  [src/tcn_autoencoder/io.py#L403](src/tcn_autoencoder/io.py#L403)

### Horizonte de Reconstrução

| Modelo | Reconstrói | Detalhes |
|--------|-----------|----------|
| **AE Denso** | Sequência inteira (1 passo) | Input 12D → recon 12D |
| **TCN** | Sequência inteira | Input (30, 12) → recon (30, 12) |

**Ambos reconstrõem 100% da entrada**, não apenas o último passo.

### Tratamento de Borda (TCN)

- **Tipo**: Causal (flag `causal=True`) [config.py#L197](src/config.py#L197)
- **Padding**: `same` (via Chomp1d que remove padding extra) [src/tcn_autoencoder/io.py#L47](src/tcn_autoencoder/io.py#L47)
- **Fórmula de padding**: `padding = (kernel_size - 1) * dilation`  
  [src/tcn_autoencoder/io.py#L122](src/tcn_autoencoder/io.py#L122)
- **Stride**: Stride = 1 (sem redução temporal) [src/tcn_autoencoder/io.py#L120](src/tcn_autoencoder/io.py#L120)

---

## 2️⃣ Pré-processamento e Escala do Erro

### Normalização por Feature

| Aspecto | AE | TCN |
|--------|----|----|
| **Tipo** | StandardScaler (z-score) | StandardScaler (z-score) |
| **Fit em** | Dados de treino | Dados de treino |
| **Apply em validação** | `scaler.transform()` | `scaler.transform()` |
| **Apply em score** | Parâmetros salvos em JSON | Parâmetros salvos em JSON |
| **Mean salvo** | `scaler_mean_.tolist()` | `scaler_mean_.tolist()` |
| **Scale salvo** | `scaler_scale_.tolist()` | `scaler_scale_.tolist()` |

**Equação Z-score**:
```
X_scaled = (X - mean) / scale
```

### Normalização por Janela

- **Ambos**: NÃO há normalização "local" por janela
- Usa sempre os mesmos parâmetros globais (mean/scale do treino)
- Evita vazamento de dados (data leakage) do período de score

### Tratamento de Outliers

| Técnica | AE | TCN | Onde |
|---------|----|----|------|
| **Clipping** | ❌ | ✅ | `amount_z_score.clip(-10, 10)` |
| **Log-transform** | ✅ | ✅ | `log1p(mont_mi)`, `log1p(ratio_to_last)` |
| **Inf/NaN cleanup** | ✅ | ✅ | Replace inf/-inf com 0 |

**Localização**:
- [src/tcn_autoencoder/io.py#L312-L319](src/tcn_autoencoder/io.py#L312-L319)

### Cálculo do Erro/Score

| Dimensão | AE | TCN |
|----------|----|----|
| **Métrica (treino)** | HuberLoss | HuberLoss |
| **Métrica (score)** | MSE manual | MSE manual |
| **Treino** | `HuberLoss(output, input)` | `HuberLoss(output, batch)` |
| **Score** | `mean((X - recon)², dim=1)` | `mean((seq - recon)², axes=(1,2))` |
| **Agregação** | Média sobre features (dim 1) | Média sobre tempo (dim 1) + features (dim 2) |
| **Score Final** | 1 valor por amostra | 1 valor por sequência |
| **Threshold** | 99.5 percentil | 99 percentil |

#### Fórmula AE Score
```python
mse_per_sample = torch.mean((X_tensor - reconstructed) ** 2, dim=1)
# Resultado: (batch,) - 1 score por amostra
```

#### Fórmula TCN Score
```python
mse = np.mean((sequences - reconstructions) ** 2, axis=(1, 2))
# Resultado: (batch,) - 1 score por sequência
# Media sobre: time_steps (30) + features (12)
```

---

## 3️⃣ Arquitetura Autoencoder Denso (MLP)

### Dimensões Exatas

```
INPUT: (batch, 12) 
  ↓
ENCODER:
  Linear(12 → 32)  + ReLU + Dropout(0.15)
  Linear(32 → 16)  + ReLU + Dropout(0.15)
  Linear(16 → 8)   + ReLU + Dropout(0.15)
  Linear(8 → 4)    [BOTTLENECK - sem ativação]
  ↓
DECODER:
  Linear(4 → 8)    + ReLU + Dropout(0.15)
  Linear(8 → 16)   + ReLU + Dropout(0.15)
  Linear(16 → 32)  + ReLU + Dropout(0.15)
  Linear(32 → 12)  [OUTPUT - Linear, sem ativação]
  ↓
OUTPUT: (batch, 12)
```

[Código fonte: src/autoencoder/io.py#L30-L75](src/autoencoder/io.py#L30-L75)

### Detalhamento de Camadas

| Camada | Input | Output | Ativação | Norm | Dropout | Função |
|--------|-------|--------|----------|------|---------|---------|
| **Enc1** | 12 | 32 | ReLU | ❌ | 0.15 | Expansão inicial |
| **Enc2** | 32 | 16 | ReLU | ❌ | 0.15 | Compressão |
| **Enc3** | 16 | 8 | ReLU | ❌ | 0.15 | Compressão |
| **Bottleneck** | 8 | 4 | ❌ | ❌ | ❌ | Representação latente |
| **Dec1** | 4 | 8 | ReLU | ❌ | 0.15 | Expansão |
| **Dec2** | 8 | 16 | ReLU | ❌ | 0.15 | Expansão |
| **Dec3** | 16 | 32 | ReLU | ❌ | 0.15 | Expansão |
| **Output** | 32 | 12 | ❌ (Linear) | ❌ | ❌ | Reconstrução |

### Resumo de Hiperparâmetros

- **Bottleneck dim**: 4 [config.py#L79](src/config.py#L79)
- **Layer dims**: `[32, 16, 8]` [config.py#L78](src/config.py#L78)
- **Ativação padrão**: ReLU (exceto output layer)
- **Normalização**: Nenhuma (sem BatchNorm/LayerNorm)
- **Dropout**: 0.15 em todas camadas exceto bottleneck e output
- **Output head**: Linear (regressão, reconstrução elemento-a-elemento)
- **Regularização adicional**: Weight decay (L2) = 1e-4

### Simetria

A arquitetura é **perfeitamente simétrica**:
- Encoder: 12 → 32 → 16 → 8 → 4
- Decoder: 4 → 8 → 16 → 32 → 12

---

## 4️⃣ Arquitetura TCN Autoencoder v2

[Código fonte: src/tcn_autoencoder/io.py#L40-L415](src/tcn_autoencoder/io.py#L40-L415)

### **VERSÃO v2 - REDESIGN COMPLETO** ⭐

### Componentes Base v2

#### ConvBlock (Simplificado)
Bloco de convolução básico:
```python
Conv1d(in→out, k=3, padding='same') → ReLU → Dropout(0.10)
```
- **Sem weight norm**: Não necessário em arquitetura bem projetada
- **Sem Chomp1d**: Padding 'same' via `(kernel_size-1)//2`
- **Sem residual**: Blocos separados, não empilhados

#### UpsampleBlock
Bloco de upsampling para decoder:
```python
repeat_interleave(factor) → Conv1d(k=3) → ReLU → Dropout(0.10)
```
- **Upsample via repeat**: Mais estável que ConvTranspose1d
- **Sem artefatos**: Interpolação simples preserva informação

#### Encoder (2 Blocos + 2 Pools)

```
INPUT: (batch, 30, 12)  [time=30, features=12]
  ↓
TRANSPOSE: (batch, 12, 30)  [channels=12, time=30]
  ↓
ENCODER BLOCK 1 (2× ConvBlock):
  Conv1d(12→24, k=3, p=1) + ReLU + Drop(0.10)
  Conv1d(24→24, k=3, p=1) + ReLU + Drop(0.10)
  Output: (batch, 24, 30)
  ↓
POOL 1 (Redução Temporal 30→10):
  AvgPool1d(kernel=3, stride=3)
  Output: (batch, 24, 10)
  ↓
ENCODER BLOCK 2 (2× ConvBlock):
  Conv1d(24→16, k=3, p=1) + ReLU + Drop(0.10)
  Conv1d(16→16, k=3, p=1) + ReLU + Drop(0.10)
  Output: (batch, 16, 10)
  ↓
POOL 2 (Redução Temporal 10→5):
  AvgPool1d(kernel=2, stride=2)
  Output: (batch, 16, 5)
  ↓
BOTTLENECK TEMPORAL: (batch, 16, 5)  ⭐ ESTRUTURADO, NÃO FLATTEN
  - 16 canais latentes
  - 5 timesteps latentes
  - Total: 80 valores por amostra (vs 4 na v1)
  - Preserva estrutura temporal para reconstrução
```

#### Decoder (Simétrico - 2 Upsample + 2 Blocos)

```
INPUT LATENT: (batch, 16, 5)  [temporal bottleneck]
  ↓
UPSAMPLE 1 (Expansão Temporal 5→10):
  repeat_interleave(factor=2, dim=-1) → (batch, 16, 10)
  Conv1d(16→16, k=3, p=1) + ReLU + Drop(0.10)
  Output: (batch, 16, 10)
  ↓
DECODER BLOCK 1 (2× ConvBlock):
  Conv1d(16→24, k=3, p=1) + ReLU + Drop(0.10)
  Conv1d(24→24, k=3, p=1) + ReLU + Drop(0.10)
  Output: (batch, 24, 10)
  ↓
UPSAMPLE 2 (Expansão Temporal 10→30):
  repeat_interleave(factor=3, dim=-1) → (batch, 24, 30)
  Conv1d(24→24, k=3, p=1) + ReLU + Drop(0.10)
  Output: (batch, 24, 30)
  ↓
DECODER BLOCK 2 (ConvBlock + Output):
  Conv1d(24→12, k=3, p=1) + ReLU + Drop(0.10)
  Conv1d(12→12, k=3, p=1)  [SEM ativação - regressão]
  Output: (batch, 12, 30)
  ↓
TRANSPOSE: (batch, 12, 30) → (batch, 30, 12)
  ↓
FINAL OUTPUT: (batch, 30, 12)
```

### Componentes Detalhados v2

| Componente | Especificação v2 |
|-----------|-----------------|
| **Número de Blocos** | 2 encoder + 2 decoder = 4 blocos |
| **Convs por Bloco** | 2 Conv1d (sem residual) |
| **Canais Encoder** | 12 → 24 → 16 |
| **Canais Decoder** | 16 → 24 → 12 |
| **Kernel Size** | k=3 (todas convoluções) |
| **Dilation** | d=1 (sem dilation, não necessário) |
| **Stride** | Stride=1 (redução via pooling) |
| **Padding** | `'same'` via `(k-1)//2` |
| **Redução Temporal** | AvgPool1d: 30 → 10 (÷3) → 5 (÷2) |
| **Expansão Temporal** | repeat_interleave: 5 → 10 (×2) → 30 (×3) |
| **Residual Connections** | ❌ Não (desnecessário) |
| **Weight Normalization** | ❌ Não (arquitetura estável) |
| **Ativação** | ReLU (exceto output final) |
| **Dropout** | 0.10 (reduzido vs v1=0.2) |
| **Bottleneck Shape** | `(batch, 16, 5)` ⭐ **TEMPORAL** |
| **Clipping Latent** | ❌ Não (arquitetura estável) |
| **Output Head** | Conv1d(12→12, k=3, p=1) [Regressão] |
| **Método Upsampling** | `repeat_interleave` + Conv1d |
| **Parâmetros Totais** | **~11,376** (vs v1 ~100k) |

### Sequência Exata de Forward Pass v2

1. Input `(N, 30, 12)` → **Transpose** → `(N, 12, 30)`
2. **Encoder Block 1** (2× Conv) → `(N, 24, 30)`
3. **AvgPool1d(k=3, s=3)** → `(N, 24, 10)`
4. **Encoder Block 2** (2× Conv) → `(N, 16, 10)`
5. **AvgPool1d(k=2, s=2)** → `(N, 16, 5)` ⭐ **BOTTLENECK TEMPORAL**
6. **Upsample 1** (×2) + Conv → `(N, 16, 10)`
7. **Decoder Block 1** (2× Conv) → `(N, 24, 10)`
8. **Upsample 2** (×3) + Conv → `(N, 24, 30)`
9. **Decoder Block 2** (2× Conv) → `(N, 12, 30)`
10. **Transpose** → `(N, 30, 12)` [Output Final]

### Comparação v1 vs v2

| Aspecto | v1 (Deprecated) | v2 (Atual) |
|---------|----------------|------------|
| **Blocos** | 3 encoder + 3 decoder | 2 encoder + 2 decoder |
| **Bottleneck** | Flatten → Dense (4,) | Temporal (16, 5) |
| **Redução Temporal** | Dilation exponencial | AvgPool1d progressivo |
| **Parâmetros** | ~100k | ~11.4k |
| **Weight Norm** | ✅ | ❌ |
| **Chomp1d** | ✅ | ❌ |
| **Residual** | ✅ | ❌ |
| **Clamp Latent** | ✅ [-10,10] | ❌ |
| **Gradient Clip** | ✅ 1.0 | ❌ 0.0 (desabilitado) |
| **Dropout** | 0.2 | 0.10 |
| **Learning Rate** | 1e-4 | 5e-4 |
| **Estabilidade** | Requer crutches | Nativo estável |

### Vantagens da Arquitetura v2

✅ **Bottleneck temporal preserva estrutura sequencial**  
✅ **Menos parâmetros = mais eficiente (11k vs 100k)**  
✅ **Arquitetura simples e limpa (sem crutches)**  
✅ **Redução temporal explícita via pooling**  
✅ **Nenhum flatten = sem perda de informação estrutural**  
✅ **Gradientes estáveis sem clipping/weight norm**  
✅ **Learning rate mais agressivo possível (5e-4)**

---

## 5️⃣ Setup de Treinamento

### Configuração Idêntica em Ambos

#### Otimizador & Learning Rate

| Parâmetro | Autoencoder | TCN v2 |
|-----------|------------|--------|
| **Otimizador** | Adam | Adam |
| **Learning Rate** | 1e-3 | **5e-4** (v2: aumentado) |
| **β₁ (momentum)** | 0.9 (default) | 0.9 (default) |
| **β₂ (momentum²)** | 0.999 (default) | 0.999 (default) |
| **eps** | 1e-8 (default) | 1e-8 (default) |
| **Weight Decay (L2)** | 1e-4 | 0 (desabilitado) |
| **Gradient Clipping** | ❌ | **❌ 0.0 (v2: desabilitado)** |

**Nota**: TCN v2 usa LR maior (5e-4 vs 1e-4 v1) pois arquitetura é nativa estável.  
[config.py#L185](src/config.py#L185)

#### Learning Rate Scheduler

| Parâmetro | AE | TCN |
|-----------|----|----|
| **Tipo** | ReduceLROnPlateau | ReduceLROnPlateau |
| **Mode** | min | min |
| **Factor** | 0.05 (reduz LR para 5%) | 0.5 (reduz LR para 50%) |
| **Patience** | 7 epochs | 5 epochs |
| **Monitora** | val_loss | avg_val_loss |

**Comportamento**: Se a métrica monitorada não melhorar por `patience` épocas, reduz LR pelo `factor`.

#### Batch & Épocas

| Parâmetro | AE | TCN |
|-----------|----|----|
| **Batch Size** | 32 | 32 |
| **Epochs (máximo)** | 100 | 150 |
| **Gradient Accumulation** | ❌ | ❌ |

#### Early Stopping

| Parâmetro | AE | TCN |
|-----------|----|----|
| **Métrica** | val_loss | avg_val_loss |
| **Paciência** | 10 epochs | 15 epochs |
| **Melhor Modelo** | Salvo quando `val_loss < best_val_loss` | Salvo quando `avg_val_loss < best_val_loss` |
| **Salvamento** | Checkpoint completo (state_dict + metadata) | Checkpoint modelo + scaler JSON |

#### Dados de Treino

| Aspecto | Configuração |
|--------|-------------|
| **Split Treino/Validação** | 80% / 20% (temporal) |
| **Período Treino** | 01/01/2025 a 30/09/2025 |
| **Período Score** | 01/10/2025 a 31/12/2025 |
| **Ruído Injetado (AE)** | ✅ `noise_std=0.05` adicionado a batches |
| **Ruído Injetado (TCN)** | ❌ Sem ruído |

[config.py#L41-L46](src/config.py#L41-L46)

#### Regularização & Estabilidade

| Técnica | AE | TCN v2 | Propósito |
|---------|----|----|----------|
| **L2 (Weight Decay)** | 1e-4 | 0 | Regularizar pesos |
| **Dropout** | 0.15 | **0.10 (v2)** | Prevenir overfitting |
| **Batch Norm** | ❌ | ❌ | - |
| **Layer Norm** | ❌ | ❌ | - |
| **Weight Norm** | ❌ | **❌ (v2: removido)** | - |
| **Gradient Clipping** | ❌ | **❌ (v2: desabilitado)** | - |
| **Clamp Latent** | ❌ | **❌ (v2: removido)** | - |
| **Validação NaN/Inf** | ❌ | ✅ (skip batches ruins) | Robustez |

**v2 Improvements**: Arquitetura nativa estável não requer crutches (weight norm, clipping, clamp)

#### Mixed Precision & Reproducibilidade

| Aspecto | Configuração |
|--------|-------------|
| **Mixed Precision** | ❌ (fp32 puro em ambos) |
| **Seed** | Não explicitamente setado |
| **Repetições** | 1 (sem ensemble/bootstrap) |
| **Device** | CPU ou CUDA (auto-detect) |

### Diferenças Chave no Treinamento

```python
# AUTOENCODER
for epoch in range(epochs):
    for batch in train_loader:
        x_batch = batch[0]
        noise = torch.randn_like(x_batch) * noise_std  # Injeta ruído
        x_noisy = x_batch + noise
        output = model(x_noisy)
        loss = criterion(output, x_batch)  # Compara com input ORIGINAL
        ...

# TCN AUTOENCODER v2
for epoch in range(epochs):
    for batch in train_loader:
        recon, latent = model(batch)  # v2 retorna tuple (recon, latent)
        loss = criterion(recon, batch)  # Usa recon (não latent)
        if torch.isnan(loss) or torch.isinf(loss):
            continue  # Skip batches ruins
        loss.backward()
        # v2: SEM gradient clipping (arquitetura estável)
        optimizer.step()
        ...
```

---

## Resumo Comparativo

### Tabela Geral

| Aspecto | Autoencoder | TCN v2 |
|--------|------------|--------|
| **Entrada** | `(batch, 12)` | `(batch, 30, 12)` |
| **Tipo de Modelo** | MLP denso | Temporal (Conv1d) |
| **Temporal?** | ❌ | ✅ |
| **Bottleneck** | 4-dim dense | **(16, 5) temporal** |
| **Horizonte** | 1 passo | 30 passos |
| **Features** | 12 features | 12 features/passo |
| **Parâmetros** | ~3.5k | **~11.4k (v2)** |
| **Loss Treino** | HuberLoss | HuberLoss |
| **Loss Score** | MSE (dim 1) | MSE (dim 1,2) |
| **Epochs** | 100 | 150 |
| **LR** | 1e-3 | **5e-4 (v2)** |
| **Weight Decay** | 1e-4 | 0 |
| **Gradient Clip** | ❌ | **❌ (v2)** |
| **Scheduler Factor** | 0.05 | 0.5 |
| **Dropout** | 0.15 | **0.10 (v2)** |
| **Weight Norm** | ❌ | **❌ (v2)** |
| **Ruído** | ✅ | ❌ |

### Principais Diferenças

#### 🎯 Abordagem
- **AE Denso**: Tabular clássico; foca em padrões estáticos de 12 features
- **TCN v2**: Temporal; captura sequências de 30 passos com bottleneck estruturado

#### 📊 Entrada
- **AE**: Cada amostra é um vetor 12D independente
- **TCN v2**: Cada amostra é uma sequência 30×12 com contexto temporal preservado

#### 🔧 Regularização
- **AE**: Simples (dropout 0.15 + L2)
- **TCN v2**: Minimalista (dropout 0.10, sem L2, sem weight norm)

#### ⚡ Estabilidade
- **AE**: LR 1e-3 (padrão)
- **TCN v2**: LR 5e-4 (arquitetura permite taxa maior sem instabilidades)

#### 🎲 Robustez
- **AE**: Treina com ruído injetado
- **TCN v2**: Valida batches para NaN/Inf; skip se detected

#### 📈 Convergência
- **AE**: Scheduler reduz LR em 5% (gradual)
- **TCN v2**: Scheduler reduz LR em 50% (agressivo)

#### 🏗️ Arquitetura
- **AE**: 4 camadas densas simétricas (12→32→16→8→4→8→16→32→12)
- **TCN v2**: 2 blocos encoder + pooling + 2 blocos decoder + upsample

### Vantagens e Desvantagens

#### Autoencoder Denso
**✅ Vantagens**:
- Simples, rápido de treinar
- Menos parâmetros (~3.5k)
- Fácil de debugar
- Bom para dados i.i.d (sem dependência temporal)

**❌ Desvantagens**:
- Ignora contexto temporal
- Sem receptivo field
- Menos informação por amostra

#### TCN Autoencoder v2
**✅ Vantagens**:
- Captura dependências temporais (30 passos)
- Bottleneck temporal preserva estrutura sequencial
- Eficiente: 11.4k params (~3× AE, vs 100k na v1)
- Arquitetura limpa sem crutches
- Redução temporal explícita via pooling
- Estável sem gradient clipping/weight norm
- LR mais agressivo possível

**❌ Desvantagens**:
- Mais parâmetros que AE denso (~3×)
- Requer validação de NaN/Inf
- Mais lento para treinar que AE
- Requer janela temporal completa (T=30)

---

## 📝 Fontes de Código

### Autoencoder
- Arquitetura: [src/autoencoder/io.py#L30-L75](src/autoencoder/io.py#L30-L75)
- Trainer: [src/autoencoder/io.py#L380-L555](src/autoencoder/io.py#L380-L555)
- Scorer: [src/autoencoder/io.py#L570-L750](src/autoencoder/io.py#L570-L750)
- Config: [src/config.py#L65-L109](src/config.py#L65-L109)

### TCN Autoencoder
- Arquitetura: [src/tcn_autoencoder/io.py#L40-L415](src/tcn_autoencoder/io.py#L40-L415)
- Trainer: [src/tcn_autoencoder/io.py#L640-L780](src/tcn_autoencoder/io.py#L640-L780)
- Scorer: [src/tcn_autoencoder/io.py#L790-L920](src/tcn_autoencoder/io.py#L790-L920)
- Config: [src/config.py#L168-L202](src/config.py#L168-L202)

### Configuração Centralizada
- [src/config.py](src/config.py)

---

**Fim do documento**  
**Data de atualização**: 21 de Janeiro de 2026
