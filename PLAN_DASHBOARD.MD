# PLAN_DASHBOARD.MD

## 1. Objetivo do Novo Dashboard

Criar um dashboard de nova geração para supervisão integral do pipeline de detecção de atipicidades em pagamentos, com foco em:

- Monitoramento de saúde do projeto ponta a ponta.
- Priorização de investigação por risco e impacto financeiro.
- Drill-down completo de no_doc analisados pela IA.
- Distribuição simples para outros usuários sem container.

## 2. Diretrizes de Produto e Design

- Interface orientada a decisão: cada visual deve responder uma pergunta analítica concreta.
- Layout temático por abas, com narrativa progressiva do macro para o micro.
- Design inovador: forte hierarquia visual, tipografia expressiva, painéis de contexto e trilhas de investigação.
- Transparência metodológica: sempre mostrar origem dos dados e regras de cálculo.
- Performance: pré-agregações e cache para abrir rápido mesmo com volume alto.
- Auditabilidade: filtros e exportações reproduzíveis por sessão.

## 3. Arquitetura Alvo

### 3.1 Camadas

- Camada de ingestão analítica: consolida dados de input, output e model_artifacts.
- Camada de modelo de dados do dashboard: tabelas canônicas para consulta rápida.
- Camada de visualização: abas temáticas com componentes interativos.
- Camada de empacotamento: geração de pacote zipável com índice HTML e assets.

### 3.2 Base de Consulta (gerada automaticamente na inicialização)

Na inicialização do dashboard, executar um job de preparação que:

- Lê parquets de `input/` e `input/processed/`.
- Lê parquets/csv de `output/` e `output/analyze/`.
- Lê metadados e artefatos de `model_artifacts/`.
- Materializa uma base analítica local única em `dashboard_bundle/data/dashboard.parquet particionado.

Requisitos dessa geração automática:

- Idempotente: pode rodar várias vezes sem corromper estado.
- Incremental quando possível: atualiza apenas o necessário.
- Com validação de esquema e relatório de qualidade de dados.
- Com trilha de execução em log próprio do dashboard.

### 3.3 Tabelas Canônicas Sugeridas

- `fact_pagamentos`: fatos por lançamento e documento (valor, datas, emp, unidade, destino, etc.).
- `fact_scores_modelos`: score por modelo e flags de atipicidade.
- `fact_ensemble`: decisão final por registro/no_doc com consenso de modelos.
- `fact_ia`: resultados do `analyze_ia` (motivo, confiança, modelos, contexto, textos do pagamento).
- `dim_destino_bp`: cadastro consolidado (`cpf_cnpj`, `termo`, `nome`) com regras de completude.
- `fact_drift`: métricas de drift e estabilidade temporal.
- `fact_forecast`: séries e previsões (ex.: SARIMA).
- `fact_model_health`: métricas e parâmetros ativos extraídos de `model_artifacts`.

## 4. Navegação Proposta por Abas Temáticas

## 4.1 Aba "Comando" (Visão Executiva)

Contexto:

- Acompanhamento macro do risco operacional e financeiro do período.

Apresenta:

- KPIs centrais: total de pagamentos, valor total, atípicos, taxa de atipicidade, valor em risco.
- Tendência temporal de atipicidades.
- Ranking de unidades, destinos e no_doc por criticidade.

Como mostra:

- Cards de KPI com comparação vs período anterior.
- Heatmap temporal e gráfico de tendência.
- Lista de "Top investigações do dia".

Valor ao analista:

- Direciona rapidamente para onde agir primeiro.

## 4.2 Aba "Saúde do Pipeline"

Contexto:

- Supervisão de execução técnica e completude dos dados.

Apresenta:

- Status dos artefatos esperados (input, processed, output, model_artifacts).
- Freshness dos arquivos e inconsistências de schema.
- Cobertura por etapa (ingestão, features, modelos, ensemble, IA).

Como mostra:

- Matriz de status por etapa com semáforos.
- Timeline de execução e alertas de atraso/ausência.

Valor ao analista:

- Evita análise em base incompleta e reduz risco de interpretação errada.

## 4.3 Aba "Modelos e Ensemble"

Contexto:

- Entender comportamento dos detectores e qualidade do consenso.

Apresenta:

- Taxa de sinalização por modelo.
- Interseção de modelos (quais combinam entre si).
- Distribuição de consenso por número de modelos detectores.

Como mostra:

- Sankey/UpSet para interseções.
- Barras por modelo e curva de cutoff de consenso.

Valor ao analista:

- Ajuda a calibrar confiança da decisão e detectar redundância entre modelos.

## 4.4 Aba "Risco Financeiro"

Contexto:

- Medir exposição financeira associada a atipicidades.

Apresenta:

- Valor total atípico por período, unidade e destino.
- Concentração (Pareto 80/20) por no_doc e destino.
- Casos de alto valor com baixo histórico.

Como mostra:

- Waterfall de impacto financeiro.
- Pareto interativo.
- Tabela priorizada por "score de criticidade".

Valor ao analista:

- Prioriza investigação por materialidade financeira.

## 4.5 Aba "Drift e Estabilidade"

Contexto:

- Monitorar mudanças de distribuição e possível degradação de regras/modelos.

Apresenta:

- Drift por feature crítica e por modelo.
- Mudanças de baseline entre treino e score.
- Alertas de thresholds de estabilidade.

Como mostra:

- Linha temporal de métricas de drift.
- Radar comparativo de períodos.

Valor ao analista:

- Antecipação de perda de performance e necessidade de retreino.

## 4.6 Aba "Explicabilidade"

Contexto:

- Justificar por que cada registro foi sinalizado.

Apresenta:

- Features determinantes por registro/modelo (SHAP e equivalentes).
- Regras estatísticas acionadas (faixas, distância, recência, novidade).

Como mostra:

- Gráficos de contribuição por registro.
- Explicação textual estruturada com linguagem de auditoria.

Valor ao analista:

- Facilita documentação de achados e comunicação com áreas de negócio.

## 4.7 Aba "IA - Casos no_doc"

Contexto:

- Investigação aprofundada dos no_doc processados por IA.

Apresenta:

- Lista de no_doc analisados pela IA com score de prioridade.
- Motivo de atipicidade, confiança, modelos detectores.
- Informações de pagamento: `txt_hist_completo`, `txt_hist_padrao`, `txt_referencia`, `txt_cabecalho`.
- Evidências cadastrais de destino (`cpf_cnpj`, `termo`, `nome`) e status de completude.

Como mostra:

- Tabela mestre de casos com filtros avançados.
- Painel lateral de dossiê do no_doc com trilha temporal e cruzamentos.
- Navegação "caso anterior/próximo" para revisão em lote.

Valor ao analista:

- Reduz tempo de investigação por caso e melhora qualidade do parecer.

## 4.8 Aba "Qualidade Cadastral e Relacionamentos"

Contexto:

- Avaliar confiabilidade cadastral e vínculos entre documentos/destinos.

Apresenta:

- Completude de `base_bp` por destino.
- Registros sem match cadastral e conflitos de cadastro.
- Grafo no_doc -> destino -> entidade.

Como mostra:

- Indicadores de completude por campo.
- Tabela de ausentes com reconciliação automática.
- Visual de rede para padrões suspeitos de relacionamento.

Valor ao analista:

- Evita decisões com informação cadastral incompleta e identifica padrões ocultos.

## 4.9 Aba "Forecast e Planejamento"

Contexto:

- Antecipar volume/valor e picos de risco operacional.

Apresenta:

- Projeções temporais (SARIMA e métricas de erro).
- Cenários de capacidade analítica por volume previsto.

Como mostra:

- Faixas de previsão com intervalo de confiança.
- Comparação previsto vs realizado.

Valor ao analista:

- Permite planejamento de capacidade e de monitoramento.

## 4.10 Aba "Exportação e Evidências"

Contexto:

- Entregar evidência auditável para atuação e governança.

Apresenta:

- Exportações filtradas por investigação.
- Pacote de caso com histórico, justificativas e anexos.

Como mostra:

- Gerador de relatório por lote/no_doc.
- Exportação em CSV, XLSX e PDF de sumário.

Valor ao analista:

- Acelera comunicação com auditoria, conformidade e áreas demandantes.

## 5. Experiência de Investigação de no_doc (Fluxo recomendado)

- Passo 1: selecionar no_doc na aba "IA - Casos no_doc".
- Passo 2: revisar motivo IA + consenso de modelos + criticidade financeira.
- Passo 3: validar textos de pagamento e cadastro de destino.
- Passo 4: consultar explicabilidade e histórico temporal do caso.
- Passo 5: concluir parecer e exportar evidência.

## 6. Empacotamento Sem Container (Pasta zipável)

## 6.1 Estrutura de Entrega

```text
Dashboard_Pagamentos_Package/
  index.html
  README_EXECUCAO.md
  launch_local.bat
  launch_local.sh
  app/
    main.py
    requirements.txt
    dashboard/
      ...
  data/
    dashboard.duckdb
    manifests/
      data_manifest.json
      model_manifest.json
  assets/
    css/
    js/
    img/
  reports/
    health_check.html
```

## 6.2 Papel do index.html

- Página inicial de navegação e operação.
- Mostra status do pacote, versão de dados e links para abrir painéis.
- Linka para modos de uso:
- Modo Interativo Local (executa app Python localmente).
- Modo Relatórios Estáticos (HTMLs pré-gerados para consulta offline).

## 6.3 Princípios de Portabilidade

- Sem dependência de container.
- Scripts de inicialização para Windows e Linux.
- Dependências Python definidas em `requirements.txt`.
- Verificação automática de ambiente e mensagem guiada de instalação.

## 7. Inicialização Automática da Base Analítica

Ao iniciar o dashboard (ou ao abrir o package), executar pipeline:

- Etapa 1: detectar arquivos fonte em `input`, `output`, `model_artifacts`.
- Etapa 2: validar esquema mínimo e qualidade dos campos críticos.
- Etapa 3: consolidar e normalizar chaves (`emp`, `no_doc`, `data_lancto`, `id`, `destino`).
- Etapa 4: gerar tabelas canônicas e agregados pré-computados.
- Etapa 5: salvar em `dashboard.duckdb` + manifest de versão.
- Etapa 6: publicar sumário de saúde dos dados.

Saídas da inicialização:

- `data/dashboard.parquet`
- `data/manifests/data_manifest.json`
- `reports/health_check.html`

## 8. Segurança, Governança e Auditoria

- Mascaramento de campos sensíveis em visualização padrão.
- Níveis de detalhe por perfil de usuário (quando aplicável).
- Rastreabilidade de filtros e exportações para auditoria.
- Proibição de exposição de credenciais e dados pessoais completos no pacote final.

## 9. Roadmap de Implementação

## Fase 1 - Fundação de Dados

- Criar pipeline de consolidação automática e manifests.
- Definir esquema canônico e testes de qualidade de dados.

## Fase 2 - Novo Front-end Temático

- Construir shell de navegação e design system.
- Implementar abas Comando, Saúde do Pipeline, Modelos e IA - Casos no_doc.

## Fase 3 - Profundidade Analítica

- Implementar Explainability, Drift, Risco Financeiro e Qualidade Cadastral.
- Fechar fluxo de investigação ponta a ponta por no_doc.

## Fase 4 - Empacotamento e Distribuição

- Gerar package zipável com index e scripts de execução.
- Publicar modo estático de consulta e guia de uso.

## 10. Critérios de Sucesso

- Dashboard abre com base pronta sem etapas manuais de preparação.
- Analista identifica Top 10 casos críticos em menos de 5 minutos.
- Investigação completa de um no_doc em menos de 3 minutos.
- Pacote zipável funciona em outra máquina sem container.
- Evidências exportadas reproduzem exatamente filtros e dados exibidos.
