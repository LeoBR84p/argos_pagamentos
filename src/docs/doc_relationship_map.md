# doc_relationship_map.md

Última versão em: 26/04/2026

## 1. Identificação

- **Arquivo:** src/relationship_map.py
- **Tipo:** Visualização — mapa de relacionamentos area_depto × destino
- **Versão:** 1.0.0

## 2. Objetivo

Gerar um HTML interativo com o grafo completo de relacionamentos entre `area_depto` e `destino`, exibindo dois tipos de conexão por par:

- **Linha sólida (Viridis):** montante total do período de treino para o par (area_depto, destino), normalizado pelo total geral de lançamentos.
- **Linha tracejada (Plasma):** peso da contribuição de `area_depto` no embedding IK do `destino` (conforme `dict_destino_ik.json`).

Adicionalmente, as `area_depto` são agrupadas por **radical** (texto antes do primeiro `/`) via nós-centros conectados por linhas pontilhadas cinza.

## 3. Posição no pipeline

train_embedding_ik.py → **relationship_map.py** (análise e visualização; independente de outros módulos de scoring)

Dependências anteriores:

- `input/processed/painel_train.parquet` disponível.
- `model_artifacts/dict_destino_ik.json` disponível (contribuições de embedding opcionais; se ausente, apenas arestas de montante são exibidas).

## 4. Dados de entrada

| Arquivo | Motivo |
| --- | --- |
| input/processed/painel_train.parquet | Base para calcular montante agregado por (area_depto, destino) |
| model_artifacts/dict_destino_ik.json | Pesos de contribuição de area_depto por destino (campo area_depto_contributions) |

## 5. Saídas produzidas

| Arquivo | Formato | Conteúdo |
| --- | --- | --- |
| output/relationship_map.html | HTML (Plotly) | Grafo interativo com nós coloridos, arestas de montante e embedding, colorbars de referência |

## 6. Funcionamento

1. Carrega `painel_train.parquet` retendo apenas `area_depto`, `destino` e a coluna de montante disponível (`mont_mi_w` → `mont_mi_wz` → `mont_mi`).
2. Agrega montante por `(area_depto, destino)` e normaliza pelo total do período.
3. Carrega `area_depto_contributions` do `dict_destino_ik.json` (tolerante a ausência).
4. Extrai radicais: texto antes do primeiro `/` em cada nome de `area_depto`.
5. Constrói grafo networkx com nós de três tipos: `area_depto`, `destino` e `radical`. Cria arestas de montante, embedding e agrupamento por radical.
6. Calcula layout via `spring_layout` (grafos pequenos) ou `spectral_layout` + `spring_layout` (grafos grandes; limiar `_MAX_SPRING_NODES = 400`).
7. Renderiza figura Plotly com traces empilhados e colorbars de referência e salva como HTML standalone.

## 7. Tipos de nó

| Tipo | Símbolo | Cor | Critério |
| --- | --- | --- | --- |
| area_depto | Círculo | Paleta qualitativa por radical | Um radical = uma cor |
| destino | Diamante | Azul-aço (#4C78A8) | Fixo |
| radical | Estrela | Vermelho coral (#E45756) | Centro de agrupamento |

## 8. Tipos de aresta

| Tipo | Estilo | Colorscale | Significado |
| --- | --- | --- | --- |
| Montante normalizado | Sólida | Viridis | Montante total (area_depto, destino) / total do período |
| Peso embedding IK | Tracejada | Plasma | Contribuição proporcional de area_depto no vetor do destino |
| Agrupamento radical | Pontilhada cinza | — | area_depto → nó-radical do seu grupo |

Arestas mais intensas (peso maior) são desenhadas com espessura maior. Cores são calculadas por binning em `_N_BINS = 15` intervalos por tipo de aresta.

## 9. Parâmetros relevantes

| Parâmetro (constante) | Valor padrão | Observação |
| --- | --- | --- |
| `_COLORSCALE_MONTANTE` | `"Viridis"` | Colorscale das arestas de montante |
| `_COLORSCALE_EMBEDDING` | `"Plasma"` | Colorscale das arestas de embedding |
| `_N_BINS` | 15 | Número de bins de cor por tipo de aresta |
| `_MAX_SPRING_NODES` | 400 | Limiar de nós para usar spectral warmstart |

## 10. Detecção automática de coluna de montante

O script detecta automaticamente a coluna de montante no painel pela seguinte ordem de preferência:

1. `mont_mi_w` (valor winsorizado — preferido para treino)
2. `mont_mi_wz` (valor winsorizado padronizado)
3. `mont_mi` (valor bruto)

Se nenhuma das três estiver disponível, o script levanta `KeyError`.

## 11. Tolerância à ausência de embeddings

Caso `dict_destino_ik.json` não exista (pipeline executada antes do treino IK), o script emite aviso via `print` e continua gerando o HTML apenas com as arestas de montante. As arestas de embedding ficam ausentes sem impactar a execução.
