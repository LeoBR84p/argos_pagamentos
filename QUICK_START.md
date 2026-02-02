# Quick Start - Sistema de Detecção de Anomalias

## Execução em 1 Minuto

```bash
# Rodar todos os modelos (40-60 minutos)
python -m src.autoencoder --step all && \
python -m src.iso_forest && \
python -m src.dist_quartil && \
python -m src.tcn_autoencoder && \
python -m src.ensemble && \
python -m benford

# Visualizar resultados
python -m run_dashboard
```

Acesse: **http://localhost:8050**

---

## Pipeline Completo

```
┌─────────────────┐
│  CSV Input      │
│  (basepagamentos.csv)
└────────┬────────┘
         │
    ┌────┴────┐
    │Features │
    │(DuckDB) │
    └────┬────┘
         │
     ┌───┴───────────────────────┬────────────┬────────────┐
     │                           │            │            │
     ▼                           ▼            ▼            ▼
┌──────────┐            ┌──────────────┐ ┌────────────┐ ┌─────────┐
│Autoenc.  │            │Isolation     │ │TCN         │ │DistQuartil
│(Neural)  │            │Forest (Tree) │ │(Temporal)  │ │ (IQR)
└──────────┘            └──────────────┘ └────────────┘ └─────────┘
     │                           │            │            │
     │ 30%                        │ 25%         │ 30%        │ 15%
     └───────────────────┬────────┴────────────┴────────────┘
                         │
                    ┌────▼─────┐
                    │ ENSEMBLE  │ ◄── Pesos Ponderados
                    │(Agregador)│
                    └────┬──────┘
                         │
                    ┌────▼────────┐
                    │  Anomalias   │
                    │  Detectadas  │
                    └────┬─────────┘
                         │
                    ┌────▼─────────┐
                    │  Dashboard   │
                    │(Visualizar)  │
                    └──────────────┘
```

---

## Modelos

| Modelo | Tipo | Tempo | Output |
|--------|------|-------|--------|
| **Autoencoder** | Rede Neural | ~20 min | `ae_pag_anomalias.csv` |
| **Isolation Forest** | Árvore | ~2 min | `iso_pag_anomalias.csv` |
| **TCN** | Temporal (Neural) | ~25 min | `tcn_pag_anomalias.csv` |
| **Dist Quartil** | Estatístico | ~1 min | `dq_pag_anomalias.csv` |
| **SARIMA Forecast** | Séries Temporais (Univariado) | ~5 min | `sarima_pagamentos_anomalias.csv` |
| **Benford** | Estatístico (distribuição de dígitos) | ~1 min | `ben_pag_anomalias.csv` |
| **Ensemble** | Agregador | ~1 min | `ensemble_pag_anomalias.csv` |

---

## Rodar Individual

```bash
# SARIMA Forecast (previsão mensal + detecção de desvios)
python -m src.sarima

# Apenas Ensemble (combina os 4 modelos)
python -m src.ensemble

# Apenas Benford (distribuição de dígitos)
python -m benford

# Resultado SARIMA em
cat output/sarima_pagamentos_anomalias.csv
cat output/sarima_pagamentos_anomalias_forecast.csv
cat output/sarima_pagamentos_anomalias_agregados.csv
```

---

## Saída do Ensemble

```
id,data_lancto,mont_mi,ensemble_score,detected_by,model_count
12345,19/01/2026,1500.50,0.85,Autoencoder; TCN_Autoencoder; IsoForest,3
67890,19/01/2026,2300.00,1.00,Autoencoder; TCN_Autoencoder; IsoForest; DistQuartil,4
```

**Colunas Importantes**:
- `ensemble_score`: 0.0 (nada) a 1.0 (todos os modelos)
- `detected_by`: Quais modelos flagraram
- `model_count`: Número de modelos (1-4)

---

## Configuração

Alterar em `src/config.py`:

```python
# Datas
train_start_date = "01/01/2025"
train_end_date = "30/09/2025"
score_start_date = "01/10/2025"
score_end_date = "31/12/2025"

# Pesos (EnsembleConfig)
weight_autoencoder = 0.30        # 30%
weight_tcn_autoencoder = 0.30    # 30%
weight_iso_forest = 0.25          # 25%
weight_dist_quartil = 0.15        # 15%
```

---

## Dashboard

```bash
python run_dashboard.py
# http://localhost:8050
```

**Visualizações**:
- Anomalias por modelo
- Score do ensemble
- Detalhes de cada registro
- Exportação de resultados

---

## Troubleshooting

| Erro | Solução |
|------|---------|
| `FileNotFoundError: basepagamentos.csv` | Coloque arquivo em `input/` |
| `No module named 'torch'` | `pip install torch` |
| `No such file: ae_pag_anomalias.csv` | Execute Autoencoder antes |
| `ImportError: No module named 'src'` | Execute do diretório raiz |

---

## Documentação Completa

Veja [DOCUMENTATION.md](DOCUMENTATION.md) para detalhes técnicos.
