# Dashboard Pagamentos 2.0 — Guia de Componentes

Documentação de cada aba, seus componentes visuais, o que demonstram e como o analista deve interpretá-los.

---

## KPIs de Topo (faixa superior, visível em todas as abas)

São cinco cards executivos exibidos na parte superior do dashboard, calculados sobre o período de score configurado em `config.py` (`START_SCORE` / `END_SCORE`).

### cmd_kpi_total_pagamentos

- **O que mostra:** quantidade total de lançamentos de saída no período de score.
- **Cálculo:** `COUNT(*)` sobre `fact_pagamentos` filtrado por `data_lancto` no intervalo.
- **Foco do analista:** referência de volume; variações bruscas entre períodos podem indicar sazonalidade ou erro de ingestão.

### cmd_kpi_valor_total

- **O que mostra:** soma global dos montantes (`mont_mi`) de saída no período, expressa em R$ milhões.
- **Cálculo:** `SUM(mont_mi) / 1.000.000`.
- **Foco do analista:** ordem de grandeza financeira do período sob análise.

### cmd_kpi_atipicos

- **O que mostra:** quantidade de documentos (`no_doc`) distintos sinalizados como atípicos pelo ensemble (score > 0).
- **Cálculo:** `COUNT(DISTINCT no_doc)` de `fact_ensemble` onde `score_r_pct > 0`.
- **Delta:** diferença mês-a-mês de atípicos; delta positivo significa aumento de sinalizações.
- **Foco do analista:** monitorar tendência; aumentos persistentes sugerem mudança de comportamento ou drift nos dados.

### cmd_kpi_valor_risco

- **O que mostra:** soma dos montantes (`mont_mi`) dos documentos sinalizados como atípicos, expressa em R$ milhões. Não há ponderação por score — é o valor bruto total das saídas atípicas.
- **Cálculo:** `SUM(mont_mi)` para documentos onde `score_r_pct > 0` em `fact_ensemble`, agrupados por `no_doc` em `fact_pagamentos`.
- **Delta:** variação mensal do montante total de saídas atípicas (`SUM(mont_mi)` do mês atual menos o anterior).
- **Foco do analista:** impacto financeiro bruto exposto; priorizar investigação quando delta é positivo e crescente.

### cmd_kpi_score_r_medio

- **O que mostra:** média do ScoreR real dos casos processados pela IA generativa, obtida de `fact_ia`.
- **Cálculo:** `AVG(score_r_pct)` sobre `fact_ia` (registros com score_r_pct preenchido). O ScoreR é calculado pelo módulo `outcome_reader.py` como $ScoreR = (1 - \prod(1 - w_i)) \times \varphi$, onde $w_i$ é o peso do modelo e $\varphi$ é o fator de ajuste humano.
- **Sentimento estatístico:** espera-se valores entre 20% e 80% para a média dos casos IA. Valores muito próximos de 100% indicam que todos os casos processados têm altíssima confiança de atipicidade; valores baixos indicam que a IA está processando também casos marginais.
- **Foco do analista:** se o score médio subir consistentemente, avaliar se houve drift real nos dados ou necessidade de recalibração. Se cair, verificar se o filtro `MIN_MODELS_FOR_ANALYZE_IA` está adequado.

---

## Aba Comando

**Objetivo:** visão executiva de priorização. Concentra rankings e tendências para que o gestor identifique rapidamente onde estão os maiores riscos e direcione a equipe de investigação.

### cmd_chart_tendencia_temporal

- **O que mostra:** série temporal com duplo eixo — quantidade de pagamentos (eixo esquerdo) e valor total (eixo direito) por dia.
- **Cálculo:** `COUNT(*)` e `SUM(mont_mi)` agrupados por `data_lancto`.
- **Sentimento estatístico:** espera-se comportamento cíclico semanal (menos movimentação em fins de semana/feriados). Picos isolados em dias atípicos podem indicar concentração de pagamentos fora do padrão operacional.
- **Sinal de atipicidade:** dias com volume muito acima da média móvel, especialmente se combinados com valores altos, merecem análise cruzada com o ranking de `no_doc`.
- **Foco do analista:** identificar datas com comportamento anômalo e correlacionar com eventos internos ou externos.

### cmd_heatmap_temporal

- **O que mostra:** heatmap de concentração semanal — eixo X = semana ISO, eixo Y = dia da semana, cor = quantidade de lançamentos.
- **Cálculo:** contagem de registros agrupados por semana ISO e dia da semana.
- **Sentimento estatístico:** o padrão esperado é de maior atividade em dias úteis. Células quentes em fins de semana ou feriados são incomuns.
- **Sinal de atipicidade:** concentrações inesperadas em dias ou semanas fora do padrão operacional regular.
- **Foco do analista:** mapear sazonalidade e identificar anomalias de calendário que justifiquem investigação.

### cmd_rank_unidades

- **O que mostra:** ranking das 20 unidades organizacionais (`area_depto`) com maior montante de saída no período.
- **Cálculo:** `SUM(mont_mi)` agrupado por `area_depto`, formatado em R$ milhões.
- **Foco do analista:** unidades no topo concentram risco operacional por volume; cruzar com a aba de Risco Financeiro para verificar se o volume alto também carrega score alto.

### cmd_rank_destinos

- **O que mostra:** ranking dos 20 destinos (parceiros de negócio / beneficiários) com maior montante recebido.
- **Cálculo:** `SUM(mont_mi)` agrupado por `destino`, com join em `dim_destino_bp` para trazer o nome.
- **Foco do analista:** destinos que concentram grande volume financeiro devem ter cadastro completo (verificar na aba Qualidade Cadastral). Novos destinos no topo podem indicar relacionamento recente que merece atenção.

### cmd_rank_no_doc

- **O que mostra:** top 20 situações atípicas (mesmos registros priorizados por consenso), ordenadas por `n_grupos_sinalizado` decrescente para triagem executiva.
- **Colunas:** `no_doc`, `unidade`, `nome` (de `base_bp.parquet` via `dim_destino_bp` associado por `destino`), `n_modelos_sinalizado`, `mont_mi`.
- **Cálculo:** seleção dos mesmos `no_doc` da base `fact_ia` + `fact_ensemble` com ordenação por `n_grupos_sinalizado`; em seguida, join com `dim_destino_bp` para obter `nome` do parceiro de negócio e agregação de `mont_mi` em `fact_pagamentos` por `no_doc`.
- **Sentimento estatístico:** documentos no topo foram sinalizados por mais grupos funcionais independentes, reforçando evidência de atipicidade. Consenso de 3+ grupos permanece forte sinal.
- **Foco do analista:** usar como fila inicial de priorização rápida (quem, de qual unidade e com quantos modelos sinalizando), e aprofundar na aba IA - Casos quando necessário.

---

## Aba Saúde do Pipeline

**Objetivo:** monitorar a integridade operacional do pipeline de dados — confirmar que todos os artefatos estão atualizados, que as etapas executaram sem falha e que a cobertura de testes é adequada.

### sp_matriz_status

- **O que mostra:** tabela com cada artefato-fonte (`painel_score`, `base_bp`, `analise`, `ia_report`, `pipeline_log`, `drift_log`, `coverage_index`) e seu status (ok / faltante) com hash SHA-256.
- **Foco do analista:** qualquer artefato "faltante" significa que o dado correspondente não alimentou o dashboard. Verificar se a etapa do pipeline que o gera foi executada.

### sp_metricas_resultado

- **O que mostra:** tabela com arquivo, etapa e campo `resultado` do log — descreve a ação realizada, registros criados/atualizados etc.
- **Foco do analista:** verificar se todas as etapas reportaram resultado positivo; strings de erro ou contagens zeradas merecem investigação.
- **Interação:** filtros por coluna para triagem rápida de arquivos/etapas específicas.

### sp_alerta_regressao

- **Título na aba:** Tempo médio de execução.
- **O que mostra:** duração média de execução por arquivo, calculada a partir dos logs históricos.
- **Cálculo:** média das execuções completas por arquivo (etapa `1/X` até `X/X` imediatamente anterior), com saída em `duracao_media_seg`.
- **Exibição:** coluna derivada `duracao_media_mm` (minutos apenas).
- **Foco do analista:** comparar com execuções recentes; desvios grandes sugerem regressão de performance.

---

## Aba Modelos e Ensemble

**Objetivo:** avaliar o desempenho individual e a concordância entre os modelos do ensemble. Permite entender quais modelos estão sinalizando, com que frequência, e se há consenso entre modelos de grupos funcionais diferentes.

### me_taxa_sinalizacao

- **O que mostra:** taxa de sinalização (% de registros marcados como atípicos) por modelo, colorido por grupo funcional.
- **Cálculo:** `AVG(flag_atipico) × 100` agrupado por `modelo` e `grupo_nome`.
- **Sentimento estatístico:** taxas muito altas (> 10%) sugerem modelo excessivamente sensível ou distribuição mal calibrada; taxas muito baixas (< 0,1%) sugerem modelo conservador demais ou contamination insuficiente.
- **Foco do analista:** modelos com taxas desviantes do conjunto devem ser investigados — pode ser necessário recalibrar contamination.

### me_filtro_grupo

- **O que mostra:** slider para filtrar registros sinalizados por N ou mais grupos funcionais distintos.
- **Foco do analista:** aumentar o filtro para 2+ ou 3+ elimina falsos positivos de modelos isolados. Consenso entre múltiplos grupos fortalece a evidência.

### me_consenso_curva

- **O que mostra:** curva de distribuição — quantos registros são sinalizados por 1, 2, 3... N grupos.
- **Cálculo:** `COUNT(*)` agrupado por `n_grupos_sinalizado` em `fact_ensemble`.
- **Sentimento estatístico:** espera-se uma curva decrescente (maioria sinalizada por poucos grupos). Se a curva for plana, indica alta concordância geral, o que pode ser positivo (padrões claros) ou problemático (modelos redundantes).
- **Foco do analista:** registros com consenso alto (3+ grupos) são candidatos prioritários.

### me_heatmap_concordancia_grupo

- **O que mostra:** heatmap de similaridade de Jaccard entre pares de grupos funcionais.
- **Cálculo:** para cada par de grupos, `Jaccard = |docs intersecção| / |docs união|`.
- **Sentimento estatístico:** valores altos (> 0,7) entre dois grupos indicam que detectam registros semelhantes — pode haver redundância. Valores baixos (< 0,2) indicam especialização complementar.
- **Foco do analista:** concordância alta entre grupos de famílias diferentes (ex: distribuição vs. distância) reforça a evidência; concordância alta entre modelos do mesmo grupo pode indicar que um deles é dispensável.
- **Consulta IA:** painel envia heatmap e pesos Wi para narrativa assistida.

### me_upset_modelos

- **O que mostra:** combinações de modelos que sinalizaram conjuntamente os mesmos `no_doc` (aproximação de gráfico UpSet).
- **Cálculo:** concatenação dos modelos com `flag_atipico = 1` por `no_doc`, agrupada e contada.
- **Foco do analista:** as combinações mais frequentes revelam quais modelos trabalham em bloco; combinações inesperadas podem revelar padrões novos.

### me_correlacao_intragrupo

- **O que mostra:** correlação de votos (flag_atipico) entre pares de modelos dentro do mesmo grupo funcional.
- **Cálculo:** correlação de Pearson pivoteando `flag_atipico` por `modelo` dentro de cada `grupo_id`.
- **Sentimento estatístico:** correlação alta (> 0,8) entre modelos do mesmo grupo é esperada (tecnicamente similares). Correlação baixa sugere que capturam sinais diferentes apesar da mesma família.
- **Foco do analista:** pares com correlação muito baixa dentro do mesmo grupo podem estar complementando-se — mantê-los é positivo.

### me_wi_pesos

- **O que mostra:** proxy do peso Wi (contribuição do modelo no ensemble) baseado na relação entre taxa global de consenso (k ≥ 2) e taxa individual de sinalização.
- **Cálculo:** `Wi_proxy = min(1, %docs_com_k≥2 / taxa_sinalizacao_modelo)`.
- **Sentimento estatístico:** modelos com Wi próximo de 1.0 são os mais alinhados com o consenso; modelos com Wi muito baixo sinalizam mais do que o consenso valida.
- **Foco do analista:** Wi baixo não significa modelo ruim — pode estar capturando padrões novos que outros não detectam. Avaliar em conjunto com a correlação intragrupo.

---

## Aba Drift e Estabilidade

**Objetivo:** monitorar se as distribuições dos dados mudaram entre os períodos de referência (treino) e de score (produção). Mudanças significativas (drift) podem invalidar premissas dos modelos e exigir retreino.

### de_psi_por_feature

- **O que mostra:** barra com PSI (Population Stability Index) médio por feature.
- **Cálculo:** PSI em 10 bins quantílicos entre período de referência e período corrente.
- **Sentimento estatístico:** PSI < 0,1 = estável; 0,1–0,25 = mudança moderada; > 0,25 = drift relevante.
- **Foco do analista:** features com PSI > 0,25 merecem análise — a distribuição mudou significativamente e o modelo pode estar calibrado com premissas desatualizadas.
- **Consulta IA:** painel envia amostras de drift e resumo PSI para análise assistida.

### de_ks_por_feature

- **O que mostra:** barra com estatística KS (Kolmogorov-Smirnov) média por feature.
- **Cálculo:** máxima distância entre CDFs acumuladas dos dois períodos.
- **Sentimento estatístico:** KS > 0,1 sugere separação relevante entre distribuições. Combinar com PSI para visão completa.
- **Foco do analista:** features com PSI alto + KS alto são candidatas prioritárias para análise de causa-raiz do drift.

### de_drift_temporal

- **O que mostra:** série temporal do PSI médio ao longo dos timestamps de monitoramento.
- **Sentimento estatístico:** tendência crescente indica degradação contínua; picos isolados podem ser sazonais.
- **Foco do analista:** drift persistente (vários pontos consecutivos acima de 0,25) indica necessidade de retreino.

### de_taxa_modelo_temporal

- **O que mostra:** série temporal da taxa de sinalização (%) por modelo agrupada por mês.
- **Sentimento estatístico:** espera-se estabilidade mês a mês. Oscilações bruscas em um modelo específico podem indicar que ele é mais sensível a drift em determinadas features.
- **Foco do analista:** comparar modelos que oscilam com os que permanecem estáveis — os estáveis podem servir de âncora de referência.

### de_radar_periodos

- **O que mostra:** radar polar comparando as taxas de sinalização de todos os modelos entre dois períodos selecionados pelo analista.
- **Sentimento estatístico:** sobreposição de linhas indica estabilidade; divergência indica que pelo menos um modelo mudou seu perfil de detecção.
- **Foco do analista:** selecionar períodos pré e pós evento (ex: mudança de política, recalibração) para medir impacto.

### de_referencia_treino

- **O que mostra:** tabela de referência com parâmetros de treino armazenados em `ref_ruler_scaler` (limites IQR, scalers, regras).
- **Foco do analista:** consulta técnica — verificar se os limites de treino ainda são razoáveis frente à distribuição corrente.

### de_alertas_estabilidade

- **O que mostra:** tabela detalhada dos registros de drift (últimos 100).
- **Foco do analista:** detalhe por feature e timestamp para diagnóstico fino.

---

## Aba Explicabilidade

**Objetivo:** responder "por quê?" — para cada caso atípico, mostrar quais features contribuíram, quais regras foram acionadas, como o registro se posiciona no espaço de embeddings e gerar narrativas de auditoria automatizadas.

### ex_radar_embedding

- **O que mostra:** radar polar com 6 eixos de distância de embedding para um `no_doc` selecionado.
- **Eixos:** `area_depto_ik`, `area_depto_autoencoder`, `area_depto_tcnautoencoder`, `destino_ik`, `destino_autoencoder`, `destino_tcnautoencoder`.
- **Cálculo:** distância euclidiana ao centroide do embedding correspondente, extraída de `fact_ia.embedding_context_json`.
- **Sentimento estatístico:** distâncias altas em múltiplos eixos indicam que o registro está longe do comportamento típico tanto da unidade quanto do destino. Se a distância é alta apenas em eixos de destino, o destino é raro/novo; se apenas nos de unidade, a unidade está agindo fora do padrão.
- **Foco do analista:** radar "expandido" (distâncias altas em vários eixos) = caso prioritário. Radar "pontual" (distância alta em 1 eixo) = investigar aquele eixo específico.
- **Consulta IA:** painel envia contexto de embeddings e regras para narrativa.

### ex_scatter_embedding_2d

- **O que mostra:** projeção 2D determinística dos embeddings — eixo X = média das distâncias de unidade, eixo Y = média das distâncias de destino, colorido por `area_depto`.
- **Sentimento estatístico:** pontos isolados no canto superior direito estão longe tanto do padrão de unidade quanto de destino — são os mais atípicos no espaço de embeddings.
- **Foco do analista:** look for clusters isolados ou pontos desgarrados; cruzar com o radar individual.

### ex_texto_explicacao

- **O que mostra:** narrativa textual automática para o registro de maior score, combinando montante, limites IQR e consenso de grupos.
- **Foco do analista:** texto-base para relatório de auditoria; pode ser editado e complementado.

### ex_evidencias_por_caso

- **O que mostra:** para um `no_doc` selecionado — gráfico de barras com evidência por modelo (flag + degree), gráfico de barras com cenários contrafactuais (valor atual vs. limites IQR e desvios).
- **Sentimento estatístico:** quando múltiplos modelos mostram evidência alta e o valor está fora dos limites IQR, a atipicidade é robusta. Quando a evidência é concentrada em poucos modelos, a atipicidade é mais frágil.
- **Foco do analista:** usar como material comprobatório para o dossiê do caso.

---

## Aba Análise da IA

**Objetivo:** investigar individualmente cada documento contábil processado pela IA generativa (Bedrock), com dossiê lateral, textos do pagamento, cadastro do destino e timeline do caso.

### ia_filtro_grupo

- **O que mostra:** slider para filtrar casos por mínimo de grupos funcionais sinalizados.
- **Foco do analista:** começar com 1 para visão ampla; aumentar para 2+ para focar em casos com mais consenso.

### ia_tabela_mestre

- **O que mostra:** fila priorizada de casos no_doc com `score_r_pct`, `n_modelos_sinalizado`, `n_grupos_sinalizado`, `grupos_detectaram`, `valor_ponderado_risco`, `confianca_ia` e `motivo_atipicidade`.
- **Cálculo:** join de `fact_ia` com `fact_ensemble` ordenado por score e confiança IA decrescentes.
- **Sentimento estatístico:** a confiança IA complementa o score numérico — casos onde a IA atribuiu alta confiança E o score numérico é alto são os mais relevantes.
- **Foco do analista:** trabalhar a fila de cima para baixo. O `motivo_atipicidade` fornece a narrativa da IA para triagem rápida.

### ia_navegacao_caso

- **O que mostra:** botões "Caso anterior" / "Próximo caso" e seletor de `no_doc`.
- **Foco do analista:** permite navegar sequencialmente pela fila como uma lista de trabalho.

### ia_dossie_lateral

- **O que mostra:** resumo lateral com `motivo_atipicidade` e `confianca_ia` da IA para o caso selecionado.
- **Foco do analista:** leitura rápida do parecer da IA; complementar com informações das seções abaixo.

### ia_textos_pagamento

- **O que mostra:** campos textuais do documento contábil — `txt_hist_completo`, `txt_hist_padrao`, `txt_referencia`, `txt_cabecalho`.
- **Foco do analista:** os textos de histórico e referência contêm informações sobre a finalidade do pagamento. Campos em branco indicam lacunas no preenchimento pelo operador — isso por si só é um sinal de risco operacional.

### ia_cadastro_destino

- **O que mostra:** informações cadastrais do destino — `cpf_cnpj`, `termo`, `nome`, `completude_total` (0 a 3).
- **Foco do analista:** completude < 3 indica cadastro incompleto; cpf_cnpj vazio impede identificação do beneficiário.

### ia_timeline_caso

- **O que mostra:** timeline do `no_doc` ao longo do tempo — `data_lancto`, `mont_mi`, `score_r_pct`, `n_grupos_sinalizado`.
- **Foco do analista:** verificar se o documento tem lançamentos múltiplos e como o score evoluiu.

### ia_consulta_ia_caso

- **O que mostra:** painel unificado de consulta à IA generativa (Bedrock) com seleção múltipla de componentes de referência.
- **Seleção de componentes:** o analista pode escolher um ou mais handlers (`ia_tabela_mestre`, `ia_dossie_lateral`, `ia_textos_pagamento`, `ia_cadastro_destino`, `ia_timeline_caso`) para que os dados daquelas seções sejam enviados como contexto junto com a pergunta.
- **Foco do analista:** selecionar os componentes mais relevantes para a pergunta; quanto mais contexto selecionado, mais precisa a resposta da IA. A resposta é registrada no log de consultas.

---

## Padrão de Consulta IA (ia_consulta)

Todas as abas que possuem painel de consulta IA seguem o mesmo padrão unificado:

1. **Seleção de componentes:** um `multiselect` lista todos os handlers (componentes visuais) da aba. O analista escolhe quais seções deseja incluir como contexto.
2. **Pergunta ad-hoc:** campo de texto livre para a pergunta.
3. **Envio:** ao clicar "Consultar IA", os dados dos componentes selecionados + metadados de `ref_component_context` (descrição, cálculo, guia de análise) são enviados junto com a pergunta para a LLM.
4. **Resposta e log:** a resposta é exibida na tela e registrada em `log/dashboard_ia_queries.jsonl` com timestamp, tab_id, componentes selecionados, pergunta, contexto enviado e resposta.

**Benefício:** permite ao analista contextualizar a IA com exatamente os dados relevantes para sua dúvida, sem ruído de informações desnecessárias.

---

---

## Aba Exportação e Evidências

**Objetivo:** exportar os dados filtrados para uso externo — geração de relatórios, pacotes de evidências para auditoria e registro de sessão.

### exp_gerador_relatorio

- **O que mostra:** tabela prévia dos 100 primeiros registros do ensemble ordenados por score.
- **Foco do analista:** revisar antes de exportar.

### exp_formatos

- **O que mostra:** botões de download em CSV (separador `;`) e XLSX.
- **Foco do analista:** escolher formato conforme a necessidade — CSV para ingestão em outros sistemas, XLSX para análise manual.

### exp_pacote_caso

- **O que mostra:** download de pacote ZIP contendo `evidencias.csv` + `metadata.json` com timestamp, total de linhas e lista de documentos selecionados.
- **Foco do analista:** pacote auto-contido para anexar a processos de auditoria ou investigação.

### exp_log_sessao

- **O que mostra:** registro das exportações realizadas na sessão atual (timestamp, linhas exportadas, quantidade de documentos).
- **Foco do analista:** rastreabilidade — quem exportou o quê e quando, dentro da sessão.
