# doc_train_embedding_ik.md

Última versão em: 31/03/2026

## 1. Identificação

- **Arquivo:** src/train_embedding_ik.py
- **Tipo:** Treino e persistência de dicionarios de embedding IK
- **Execução típica:** nao identificado no pipeline_log.jsonl atual

## 2. Objetivo

Gerar dicts IK de destino e area_depto para detectores que usam embeddings IK (IF, EIF, kNN e LOF), mantendo fallback robusto para OOV/AUTO.

## 3. Metodologia

1. Carrega painel_train e prepara chaves.
2. Agrega perfis por entidade (media/std das 7 features + log1p(n)).
3. Construi feature map do Isolation Kernel.
4. Comprime por TruncatedSVD para IK_EMBEDDING_DIM.
5. Valida qualidade por cumvar e kNN overlap.
6. Salva dicts e meta consolidado.

## 4. Entradas

| Fonte | Conteúdo |
| --- | --- |
| painel_train.parquet | features escalares + chaves de destino/area_depto |
| config.py | IK_EMBEDDING_DIM, IK_N_ESTIMATORS, IK_PSI, IK_MIN_LANCAMENTOS |

## 5. Saídas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| model_artifacts/dict_account_ik.json | JSON | embeddings IK por destino + OOV/AUTO |
| model_artifacts/dict_unit_ik.json | JSON | embeddings IK por area_depto + OOV/AUTO |
| model_artifacts/ik_meta.json | JSON | qualidade, cobertura e contexto de execução |

## 6. Parâmetros relevantes

| Parametro | Valor atual (config.py) | Observacao |
| --- | --- | --- |
| IK_EMBEDDING_DIM | 12 | Dimensao alvo dos vetores IK. |
| IK_N_ESTIMATORS | 200 | Numero de particoes aleatorias no feature map IK. |
| IK_PSI | 0.5 | Tamanho de amostra por particao (fracao quando <1). |
| IK_RANDOM_STATE | RANDOM_SEED (67) | Reprodutibilidade. |
| IK_MIN_LANCAMENTOS | OOV_CUT (30) | Minimo por entidade para entrar no treino IK. |
| IK_ANALYZE_EMBEDDING_KNN_SAMPLE_SIZE | 2000 | Amostra para analise de overlap kNN. |
| IK_ANALYZE_EMBEDDING_KNN_NEIGHBORS | 10 | Numero de vizinhos no overlap kNN. |
| IK_ANALYZE_EMBEDDING_K_CANDIDATES | [3,5,7,10,12,15,20,25,30] | Grade de candidatos para analise. |
| IK_ANALYZE_EMBEDDING_SCALAR_FEATURES | mont_mi_z, tipo_doc_hot, sin_data, cos_data, dias_ultimo, e_primeiro, log1p_var_median_3m | Features usadas no perfil IK. |
| IK_SET_EMBEDDING_MIN_DIM | 5 | Limite inferior para set_embedding.py. |
| IK_SET_EMBEDDING_MAX_DIM | 50 | Limite superior para set_embedding.py. |
| IK_TRAIN_EMBEDDING_CUMVAR_MIN | 0.55 | Criterio minimo de variancia explicada. |
| IK_TRAIN_EMBEDDING_OVERLAP_MIN | 0.40 | Criterio minimo de overlap kNN. |
| IK_TRAIN_EMBEDDING_KNN_QUALITY_SAMPLE | 2000 | Amostra para validacao de qualidade. |
| IK_TRAIN_EMBEDDING_KNN_QUALITY_NEIGHBORS | 10 | k usado na validacao de qualidade. |

## 7. Regras de fallback

- Entidades com baixa frequência sao excluidas do treino do mapa IK.
- OOV_TOKEN e AUTO_TOKEN recebem vetor de centroide.
- Isso garante inferencia mesmo para categorias novas.

## 8. Logging

- process_step: train_embedding_ik - pipeline completo.
- Em erro, inclui traceback no log.

## 9. Testes disponiveis

| Arquivo de teste | Número de testes | O que cobre |
| --- | --- | --- |
| tests/test_train_embedding_ik.py | varios | pipeline, validacoes de psi, preparo de chaves e serializacao de meta |

