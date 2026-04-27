# TODO — Itens Pendentes de Implementação

## [P1] Filtrar registros OOV e atribuir análise de anomalia adequada

### Motivação

Os modelos baseados em embeddings IK (EIF, Isolation Forest, KNN, LOF) dependem da existência de
um vetor semântico para `destino` e `area_depto`. Quando um registro não possui representação nos
dicionários treinados (`dict_destino_ik.json`, `dict_area_depto_ik.json`), ele é mapeado para o
token `OOV`, que corresponde ao centroide do espaço de embeddings — um sinal neutro que não reflete
o comportamento real da entidade desconhecida.

Tratar registros OOV desta forma implica:

- **Subdiagnóstico**: anomalias reais em destinos/área novos podem ser mascaradas pelo centroide.
- **Superdiagnóstico**: a distância ao centroide pode ser interpretada erroneamente como sinal
  anômalo sem evidência suficiente.
- **Viés de cobertura**: métricas de qualidade calculadas sobre o conjunto completo incluem
  registros cujo embedding é puramente sintético.

### Solução esperada

1. **Identificar registros OOV antes da predição**  
   Antes de alimentar qualquer modelo de embedding, verificar se `destino` e `area_depto` possuem
   entrada própria (não-OOV, não-AUTO) nos dicionários IK correspondentes.  
   Registros onde ao menos uma das chaves está ausente devem ser marcados com flag `is_oov = True`.

2. **Separar o pipeline de scoring**  
   - Registros `is_oov = False` → seguem o pipeline normal (modelos de embedding + ensemble).  
   - Registros `is_oov = True` → encaminhados para um pipeline de fallback que utilize apenas
     modelos **não dependentes de embedding** (ex.: HBOS, COPOD, Benford, IQR, regras de negócio).

3. **Atribuir score e flag de explicabilidade**  
   - O score de anomalia dos registros OOV deve ser calculado pelo sub-ensemble de fallback.  
   - O campo de explicabilidade deve indicar explicitamente `"oov": true` e quais dimensões
     (destino, area_depto ou ambas) estão fora do vocabulário.

4. **Consolidar resultados**  
   - Ao final do pipeline, reunir os resultados OOV e não-OOV em um único DataFrame de saída.  
   - Garantir que as colunas de score, rank e explicabilidade sejam equivalentes entre os dois
     caminhos.

5. **Atualizar métricas de cobertura**  
   - Registrar no log de pipeline a taxa de OOV por dimensão (destino, area_depto).  
   - Incluir alerta se a taxa de OOV superar 10% do total de registros do lote.

### Arquivos afetados (estimativa)

| Arquivo | Ação necessária |
| --- | --- |
| `src/score.py` ou equivalente | Adicionar etapa de separação OOV/não-OOV antes do scoring |
| `src/models/_eif.py`, `_isoforest.py`, `_knn.py`, `_lof.py` | Receber apenas subset não-OOV |
| `src/ensemble.py` ou equivalente | Tratar dois sub-conjuntos e consolidar |
| `src/train_embedding_ik.py` | Exportar lista de entidades conhecidas junto ao dicionário (já parcialmente suportado via `category_to_vector`) |
| `tests/` | Novos testes para os dois caminhos (OOV e não-OOV) |
| `src/docs/` | Documentar o mecanismo de fallback OOV |

### Critério de conclusão

- Nenhum registro chega aos modelos de embedding com o token `OOV` como única representação.
- Todos os registros recebem um score de anomalia, independentemente de estarem no vocabulário.
- A flag `is_oov` está presente na saída final e nos logs.
