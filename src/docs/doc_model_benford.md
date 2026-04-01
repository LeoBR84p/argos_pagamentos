# doc_model_benford.md

Última versão em: 31/03/2026

## 1. Identificação

- **Arquivo:** src/models/_benford.py
- **Tipo:** Análise estatística de conformidade com Lei de Benford (nao votante do ensemble)
- **Posicao no ensemble:** nao elegivel a pontuacao (check estrutural de Benford padrão; catálogo=16 modelos, elegiveis=15)
- **Execução típica:** 2 min - calculado pelo log/pipeline_log.jsonl da ultima execução completa (inicio da etapa 1/6 ate fim da etapa 6/6) - AMD Ryzen 5 5600U (6 nucleos e 12 threads), 16 GB de memoria RAM DDR4 de 3200 MHz, placa de video integrada AMD Radeon Graphics e SSD de 238 GB, rodando sistema operacional de 64 bits

## 2. Objetivo

Produzir relatorio de aderencia a Benford por emp em tres objeto_type no mesmo arquivo de output: geral, area_depto e destino.

## 3. Fundamentação teórica

Calcula frequencias observadas e esperadas para tres testes: 1o digito, 2o digito e dois primeiros digitos. Em seguida calcula qui-quadrado e MAD por grupo.

**Referências (ABNT):**

- BENFORD, F. The Law of Anomalous Numbers. Proceedings of the American Philosophical Society, v. 78, n. 4, p. 551-572, 1938.
- NIGRINI, M. J. Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Hoboken: Wiley, 2012.

### 3.1 Intuição e Modelo Matemático (Didático)

Benford afirma que o primeiro digito significativo $d\in\{1,\dots,9\}$ segue:
$$
P(D_1=d)=\log_{10}\left(1+\frac{1}{d}\right)
$$
Ou seja, 1 aparece muito mais que 9 como primeiro digito em muitos conjuntos reais.

Para medir aderencia em um grupo:

1. calcular frequencias observadas $f^{real}$;
2. comparar com frequencias esperadas $f^{esp}$;
3. usar métricas de divergencia, como qui-quadrado e MAD.

Qui-quadrado (forma usual):
$$
\chi^2 = n\sum_i\frac{(f^{real}_i-f^{esp}_i)^2}{f^{esp}_i}
$$
MAD:
$$
MAD=\frac{1}{k}\sum_i |f^{real}_i-f^{esp}_i|
$$
Intuição: quanto maiores essas discrepancias, menos "natural" esta a distribuição de digitos do grupo.

## 4. Adaptações para o contexto BNDES

1. Recorte temporal START_TRAIN ate END_SCORE em dados brutos.
2. Segmentacao por empresa com tres visoes: geral (sem agrupamento adicional), area_depto e destino.
3. Para area_depto e destino, grupos com menos de 30 ocorrencias no periodo sao agregados em OOV por empresa.
4. Classificação MAD conforme BENFORD_CRITERIA em config.py.

## 5. Premissas adotadas

1. Montantes monetarios validos (nao nulos/nao zero) sao necessarios para extracao de digitos.
2. Este modulo e analítico; nao gera flag atipico por lancamento.

## 6. Parâmetros configurados

| Parametro | Valor | Localizacao em config.py | Justificativa |
| --- | --- | --- | --- |
| período inicial | START_TRAIN | START_TRAIN | baseline histórico |
| período final | END_SCORE | END_SCORE | comparabilidade com ciclo score |
| critérios MAD | tabela por tipo_teste | BENFORD_CRITERIA | governança de classificação |

## 7. Dados de entrada

| Dataset | Colunas utilizadas | Motivo |
| --- | --- | --- |
| raw_ledger.parquet | emp, area_depto, destino, data_lancto, mont_mi | extracao de digitos e agregacao por objeto_type |

## 8. Saídas produzidas

### 8.0 Referência de contrato de artefatos

Este documento segue o contrato base de artefatos definido em:

- src/docs/template_spec_doc_artifacts.md (governança geral)
- src/docs/template_doc_artifacts_schemas_operacionais.md (schema base de output/joblib-meta)
- src/docs/template_doc_artifacts_transversais.md (dict_iqr, ruler, embeddings, benford, ik_meta)
- src/docs/template_doc_artifacts_checklist.md (critérios de revisao)

As secoes 8.1+ deste arquivo registram os deltas as-is do modelo sobre esse contrato base.

### 8.1 Arquivos gerados

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/benford.parquet | Parquet snappy | frequencias observadas e esperadas por teste/digito |
| output/benford.csv | CSV BRL | versão tabular operacional |
| output/benford.json | JSON | chi2, MAD e classificação por grupo e tipo_teste |

### 8.2 Campos de output tabular (CSV/Parquet)

| Campo | Tipo | Descricao | Como interpretar |
| --- | --- | --- | --- |
| emp | category | Empresa | Segmentacao principal |
| objeto_type | category | geral, area_depto ou destino | Tipo da visao Benford |
| objeto | category | GERAL, area_depto individual, destino individual ou OOV | Chave de agrupamento dentro do objeto_type |
| tipo_teste | category | 1, 2 ou 12 | Tipo de comparacao Benford |
| digito | category | digito avaliado | Dominio depende do tipo_teste |
| freq_real | float | frequência observada | proporção no grupo |
| freq_esperada | float | frequência Benford esperada | baseline teórico |

### 8.3 Campos do JSON analítico

- Cada grupo no JSON e identificado por emp|objeto_type|objeto.
- Para cada grupo: n_lancamentos e bloco tests com tipo_teste, df, calc_x2, x2_0.01, x2_0.05, mad e mad_result.

## 9. Especificacao técnica

### 9.1 Pipeline

1. Carrega raw ledger e aplica recorte temporal START_TRAIN..END_SCORE.
2. Prepara base Benford (emp/area_depto/destino) e extrai digitos significativos de mont_mi.
3. Calcula frequencias observadas para os tres tipo_teste em objeto_type geral, area_depto e destino.
4. Calcula chi2 e MAD por grupo, com consolidacao no schema final.
5. Persiste CSV e Parquet tabulares no schema operacional.
6. Persiste JSON consolidado com metricas por grupo.

### 9.2 Sinal e threshold

- Nao ha atipico_degree por lancamento.
- Sinal analítico e fornecido por MAD e estatística qui-quadrado por grupo.

### 9.3 Features utilizadas

- Apenas mont_mi para extracao de digitos, com chaves de agrupamento emp + (objeto_type, objeto).

## 10. Logging

- execution log em 6 etapas com contagens de registros, grupos e artefatos.

## 11. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_benford.py | 11 | extracao de digitos, classificacao MAD, regras OOV e schema de output |

### 11.1 Como monitorar o desempenho do modelo

1. Executar os testes unitarios do modulo antes de promover nova versão de artefato.
2. Comparar threshold e percentis de atipico_degree entre rodadas consecutivas para detectar degradacao.
3. Monitorar variação de volume de atipicos e drift_stats (quando disponivel) por período.
4. Revisar casos top degree com apoio de avg/median e campos de explicabilidade (quando houver SHAP).
