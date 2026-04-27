# doc_train_embedding_ik.md

Última versão em: 25/04/2026

## 1. Identificação

- **Arquivo:** src/train_embedding_ik.py
- **Tipo:** Treino e persistência de dicionários de embedding IK
- **Versão:** 2.0.0

## 2. Objetivo

Gerar os dicionários IK de area_depto e destino para detectores com embeddings IK (IF, EIF, kNN, LOF):

- **dict_area_depto_ik.json**: embeddings Isolation Kernel diretos, treinados com corte `OOV_CUT_AREA_DEPTO = 15`.
- **dict_destino_ik.json**: embeddings derivados por média ponderada dos embeddings de area_depto co-ocorrentes no painel de treino, com registro bidirecional area_depto ↔ destino e contribuições por peso.

## 3. Metodologia

### 3.1 area_depto (pipeline IK direto)

1. Carrega painel_train e prepara chaves.
2. Agrega perfis por area_depto (media/std das 7 features + log1p(n)).
3. Constrói feature map do Isolation Kernel (n_estimators=200, psi fracionado).
4. Comprime por TruncatedSVD → IK_EMBEDDING_DIM dimensões.
5. Valida qualidade por cumvar e kNN overlap.

### 3.2 destino (média ponderada de area_depto)

1. Para cada destino, identifica todas as area_depto co-ocorrentes no painel de treino.
2. Considera somente areas com embedding IK válido (≥ OOV_CUT_AREA_DEPTO lançamentos).
3. Calcula peso_i = n_lancamentos_area_i / total_lancamentos_com_areas_validas.
4. Embedding destino = Σ(peso_i × vetor_area_i).
5. Destinos sem nenhuma area válida recebem o centroide de area_depto como fallback.
6. Registra contribuições (area_depto, weight, n_lancamentos) em area_depto_contributions.
7. Gera mapeamento bidirecional: destino_to_areas e area_to_destinos.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_train.parquet | features escalares + chaves de destino/area_depto |
| config.py | IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_MIN_LANCAMENTOS, OOV_CUT_AREA_DEPTO |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| model_artifacts/dict_area_depto_ik.json | JSON | embeddings IK diretos por area_depto + OOV/AUTO |
| model_artifacts/dict_destino_ik.json | JSON | embeddings ponderados por destino + OOV/AUTO + contribuições + mapeamento bidirecional |
| model_artifacts/ik_meta.json | JSON | qualidade, cobertura e contexto de execução |

### 5.1 Estrutura de dict_destino_ik.json

```json
{
  "embedding_dim": 12,
  "embedding_type": "isolation_kernel_weighted_area",
  "category_to_vector": {"D001": [...], "OOV": [...], "AUTO": [...]},
  "area_depto_contributions": {
    "D001": [{"area_depto": "FIN", "weight": 0.7, "n_lancamentos": 120}, ...]
  },
  "destino_to_areas": {"D001": ["FIN", "OPS"]},
  "area_to_destinos": {"FIN": ["D001", "D002"]},
  "ik_meta": {"derivation": "weighted_average_area_depto", ...}
}
```

## 6. Parâmetros relevantes

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| IK_EMBEDDING_DIM | 12 | Dimensao alvo dos vetores IK. |
| IK_N_ESTIMATORS | 200 | Numero de particoes aleatorias no feature map IK. |
| IK_PSI | 0.5 | Tamanho de amostra por particao (fracao quando <1). |
| IK_RANDOM_STATE | RANDOM_SEED (67) | Reprodutibilidade. |
| OOV_CUT_AREA_DEPTO | 15 | Corte de lançamentos para area_depto entrar no treino IK direto. |
| IK_MIN_LANCAMENTOS | OOV_CUT_AREA_DEPTO (15) | Alias usado internamente; aponta para OOV_CUT_AREA_DEPTO. |
| IK_ANALYZE_EMBEDDING_KNN_SAMPLE_SIZE | 2000 | Amostra para analise de overlap kNN (area_depto). |
| IK_ANALYZE_EMBEDDING_KNN_NEIGHBORS | 10 | Numero de vizinhos no overlap kNN (area_depto). |
| IK_TRAIN_EMBEDDING_CUMVAR_MIN | 0.55 | Criterio minimo de variancia explicada (area_depto). |
| IK_TRAIN_EMBEDDING_OVERLAP_MIN | 0.40 | Criterio minimo de overlap kNN (area_depto). |

## 7. Regras de fallback

- area_depto com n < OOV_CUT_AREA_DEPTO excluídas do treino IK; OOV_TOKEN e AUTO_TOKEN recebem centroide.
- destino sem nenhuma area_depto válida recebe centroide de area_depto (OOV implícito).
- Cobertura via areas >= 70% é o critério de qualidade para destinos.

## 8. Pipeline — 8 etapas

| Etapa | Descrição |
| --- | --- |
| 1/8 | Validar inputs |
| 2/8 | Carregar e preparar painel |
| 3/8 | Calcular perfis de area_depto (corte OOV_CUT_AREA_DEPTO) |
| 4/8 | Construir feature map IK para area_depto |
| 5/8 | SVD + centroide de area_depto |
| 6/8 | Validar qualidade embeddings area_depto |
| 7/8 | Calcular embeddings destino por média ponderada + bidirecional |
| 8/8 | Persistir dicionários e metadados |

## 9. Logging

- process_step: train_embedding_ik - pipeline completo.
- Em erro, inclui traceback no log.

## 10. Testes disponíveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_train_embedding_ik.py | vários | pipeline, weighted avg, bidirecional, validações de psi, preparo de chaves e serialização de meta |

## 11. Fundamentação da escolha metodológica

### 11.1 Por que não calcular embeddings IK diretos por destino

A análise exploratória em `notebooks/analysis_OOV_cut.ipynb` evidenciou o seguinte perfil de distribuição no painel de treino (117.579 registros):

| Entidade | Total único | Têm < 15 registros | Cobertura com OOV_CUT=15 |
| --- | --- | --- | --- |
| `area_depto` | 68 | 44 (64,7%) | 24 áreas (35,3%) |
| `destino` | 5.813 | 5.097 (87,7%) | ~716 destinos (12,3%) |

Com IK direto e OOV_CUT=15, **87,7% dos destinos cairiam no centroide OOV**. O dicionário resultante seria essencialmente um arquivo de centroide com 716 exceções — o detector não teria capacidade de distinguir comportamento entre a vasta maioria dos destinos.

O problema se agrava com cortes menores: mesmo com OOV_CUT=3, ainda 49,8% dos destinos (2.897) teriam menos de 3 registros, deixando seus perfis estatisticamente inválidos (std=0, mean estimada por 1–2 observações).

### 11.2 Por que média ponderada de area_depto é a abordagem correta

**Estabilidade estatística das âncoras**: o IK exige que `mean[f0..f6]` e `std[f0..f6]` sejam estimadas de forma confiável. Com 15–30+ registros por `area_depto`, as estimativas são consistentes. Para `destino`, a mediana é próxima de 1–3 registros — `std` é sistematicamente zero e `mean` é ruidosa.

**O embedding captura o contexto organizacional do pagamento**: "quais departamentos pagam este destino, e com que intensidade" é um sinal mais rico e estável do que "qual é o perfil estatístico dos pagamentos para este destino isoladamente". Um destino incomum pago exclusivamente por uma área de comportamento atípico herda essa característica via média ponderada — que é exatamente o sinal que o detector de anomalia precisa.

**Cobertura 100% por construção**: qualquer destino com ao menos uma `area_depto` co-ocorrente com embedding válido recebe um vetor próprio. O fallback real (centroide) é restrito a destinos cujas áreas associadas todas ficaram abaixo do corte — representando 0,2% dos registros.

**Transferência de informação via entidades bem representadas**: a esparsidade de dados de `destino` é compensada por laços com `area_depto` que possuem dados suficientes para perfis confiáveis. É análogo a *collaborative filtering*: entidades com histórico rico ancoram entidades com histórico esparso.

**Eficiência do treino IK**: o feature map IK — com custo $O(n \cdot T)$, sendo $T$ = `IK_N_ESTIMATORS` — é calculado sobre 24 áreas em vez de 5.813 destinos. A estrutura de vizinhança aprendida pelo SVD é mais estável com poucas entidades de alta qualidade do que com milhares de entidades ruidosas.

### 11.3 Por que OOV_CUT_AREA_DEPTO = 15 e não 30

A diferença entre os dois cortes é de apenas 101 registros adicionais excluídos (278 vs 177, ambos < 0,2% do painel). Em contrapartida, o corte em 30 elimina 4 `area_depto` a mais que entrariam com embedding próprio com corte=15.

Com 15 lançamentos, o perfil `[mean, std, log1p(n)]` já tem base estatística razoável para transações financeiras: `std` é estimável a partir de `n ≥ 2` e 15 observações são suficientes para capturar dispersão real. O risco de partições degeneradas (step 4/8) é monitorado explicitamente: o pipeline emite `WARNING` quando `deg_areas / IK_N_ESTIMATORS > 10%`.

### 11.4 Por que usar area_depto granular e não prefixo agrupado (area_grupo)

A análise de `area_grupo` (prefixo antes da primeira `/`) mostra redução de cardinalidade de 68 para 24, mas com apenas 10 grupos válidos com OOV_CUT=15. Isso é insuficiente para SVD e kNN estáveis. Mais importante: entidades dentro de um mesmo prefixo (`DEPTO/SETOR_A` e `DEPTO/SETOR_B`) podem ter perfis de pagamento distintos — exatamente o sinal que o IK deve preservar. O agrupamento por prefixo destruiria essa distinção sem ganho real de cobertura, pois os registros excluídos já são < 0,1% do painel.
