# doc_config_iqr.md

Última versão em: 28/09/2026

## Configuração — IQR

### Contexto

Este grupo controla o limiar de deteccao por distância interquartil usado na geração do dicionario de referência em src/features.py. O parametro define quao conservadora ou agressiva fica a marcacao de outliers por faixa estatística.

### Parâmetros

#### IQR_MULTIPLIER = 3.0

**Intuição:** controla o tamanho das cercas IQR em torno de Q1 e Q3. Quanto maior o multiplicador, mais larga a faixa considerada normal.
**Efeito de aumentar:** reduz sensibilidade (menos registros marcados como outlier) e aumenta risco de falso negativo para anomalias moderadas.
**Efeito de diminuir:** aumenta sensibilidade (mais registros marcados como outlier) e aumenta risco de falso positivo em caudas naturais da distribuição.
**Premissa subjacente:** a distribuição por grupo (destino, area_depto, sign) tem mediana e quartis estaveis o suficiente para usar fences por IQR como regra robusta.
**Referência (ABNT):**
> HYNDMAN, Rob J. et al. Chapter 5: Boxplots. In: WEIRD Data (Forecasting and Anomaly Detection). Disponivel em: <https://otexts.com/weird/05-boxplots.html>. Acesso em: 15 mar. 2026. (Secao 5.2 descreve 1.5 IQR e 3 IQR de Tukey; no projeto, 3.0 foi adotado como decisão de dominio para reduzir falsos positivos.)

#### IQR_MIN_GROUP_N = 5

**Intuição:** grupos (destino, area_depto, sign) com menos lançamentos que este valor usam o nível de fallback (tipo_doc, sign) em `dict_iqr.json` (chave `rows_tipo_doc`).
**Efeito de aumentar:** mais grupos caem no fallback por tipo_doc, com cercas menos específicas.
**Efeito de diminuir:** mais grupos pequenos usam cercas próprias; com n muito pequeno o IQR é zero e qualquer valor diferente seria atípico.
**Premissa subjacente:** abaixo de 5 lançamentos os quartis do grupo não são estáveis.
**Referência (ABNT):**
> Decisão de domínio — justificativa no comentário de src/config.py (IQR zero com n pequeno). Referência mais próxima: HYNDMAN, Rob J. et al. Chapter 5: Boxplots. In: WEIRD Data (Forecasting and Anomaly Detection). Disponivel em: <https://otexts.com/weird/05-boxplots.html>. Acesso em: 15 mar. 2026.

### Como modificar com segurança

- Alterar IQR_MULTIPLIER ou IQR_MIN_GROUP_N exige reexecucao de src/features.py para recalcular DICT_IQR_PATH.
- Depois da recalibracao de features, reexecutar src/models/_iqr.py para refletir novos limites no output.
- Nao requer retreino de modelos baseados em joblib/torch que nao dependem de DICT_IQR_PATH para score.
