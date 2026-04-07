from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ComponentContext:
    """Representa o contexto estruturado enviado para IA por componente visual."""

    component_id: str
    component_type: str
    tab_id: str
    display_name: str
    description: str
    data_source: str
    calculation: str
    analysis_guide: str
    related_components: str
    filters_applicable: str
    caveats: str = ""


def _todo_context(component_id: str, tab_id: str) -> ComponentContext:
    """Retorna placeholder com TODO para componentes ainda não detalhados."""
    return ComponentContext(
        component_id=component_id,
        component_type="TODO",
        tab_id=tab_id,
        display_name=component_id,
        description="TODO: descrever semantica do componente",
        data_source="TODO: mapear fontes e joins",
        calculation="TODO: documentar formulas/agregacoes",
        analysis_guide="TODO: orientar interpretacao",
        related_components="TODO",
        filters_applicable="TODO",
        caveats="TODO",
    )


def get_component_context_registry() -> list[ComponentContext]:
    """Retorna catálogo de contexto IA por componente conforme plano do dashboard."""
    critical = [
        ComponentContext(
            component_id="cmd_kpi_valor_risco",
            component_type="card_kpi",
            tab_id="tab_comando",
            display_name="Valor Ponderado em Risco",
            description="Soma de score_r_pct x mont_mi para priorização financeira.",
            data_source="fact_ensemble",
            calculation="SUM(COALESCE(valor_ponderado_risco,0))",
            analysis_guide="Valores altos indicam maior exposição financeira; cruzar com ranking de no_doc.",
            related_components="cmd_rank_no_doc,rf_tabela_criticidade,rf_scatter_risco_valor",
            filters_applicable="periodo,area_depto,destino",
            caveats="Dependente da qualidade de score_r_pct e mont_mi na base consolidada.",
        ),
        ComponentContext(
            component_id="ia_tabela_mestre",
            component_type="table_detail",
            tab_id="tab_ia_casos",
            display_name="Tabela Mestre IA",
            description="Fila priorizada de casos no_doc processados por IA com consenso e risco.",
            data_source="fact_ia LEFT JOIN fact_ensemble ON no_doc",
            calculation="ORDER BY score_r_pct DESC, confianca_ia DESC",
            analysis_guide="Priorizar topo da lista e validar n_grupos_sinalizado antes de concluir parecer.",
            related_components="ia_dossie_lateral,ia_timeline_caso,rf_tabela_criticidade",
            filters_applicable="min_grupos,score_r_pct,no_doc",
            caveats="Duplicidades por no_doc dependem do consolidado em fact_ensemble.",
        ),
        ComponentContext(
            component_id="rf_scatter_risco_valor",
            component_type="chart_scatter",
            tab_id="tab_risco_financeiro",
            display_name="Dispersão Risco x Valor",
            description="Scatter de score_r_pct versus mont_mi com tamanho por valor_ponderado_risco.",
            data_source="fact_ensemble agregado por no_doc",
            calculation="MAX(score_r_pct), SUM(mont_mi), SUM(valor_ponderado_risco) por no_doc",
            analysis_guide="Quadrante superior direito representa casos de maior criticidade operacional.",
            related_components="rf_tabela_criticidade,rf_pareto_no_doc,cmd_rank_no_doc",
            filters_applicable="periodo,area_depto,destino",
            caveats="Agregação por no_doc pode ocultar variações internas entre lançamentos.",
        ),
        ComponentContext(
            component_id="ex_radar_embedding",
            component_type="chart_radar",
            tab_id="tab_explicabilidade",
            display_name="Radar de Distância de Embeddings",
            description="Distâncias aos centroides em 6 eixos de embeddings por registro.",
            data_source="fact_ia.embedding_context_json",
            calculation="extração JSON -> eixos area_depto/destino x ik/autoencoder/tcnautoencoder",
            analysis_guide="Distâncias altas e is_oov sugerem novidade/categoria rara para investigação.",
            related_components="ex_scatter_embedding_2d,ps_embedding_distancia,qc_destinos_oov",
            filters_applicable="no_doc,unidade,destino",
            caveats="Dependente da integridade do payload embedding_context_json.",
        ),
        ComponentContext(
            component_id="me_heatmap_concordancia_grupo",
            component_type="chart_heatmap",
            tab_id="tab_modelos_ensemble",
            display_name="Heatmap de Concordância Inter-Grupo",
            description="Similaridade de Jaccard entre grupos funcionais do ensemble.",
            data_source="fact_ensemble.grupos_detectaram",
            calculation="Jaccard(pair) = |interseção docs| / |união docs|",
            analysis_guide="Concordância alta entre grupos fortalece evidência; baixa sugere especialização.",
            related_components="me_consenso_curva,me_correlacao_intragrupo,me_upset_modelos",
            filters_applicable="min_grupos,periodo",
            caveats="Depende da correta taxonomia de grupos em dim_grupo_modelo.",
        ),
        ComponentContext(
            component_id="cmd_rank_no_doc",
            component_type="table_rank",
            tab_id="tab_comando",
            display_name="Ranking de no_doc",
            description="Ranking executivo por score_r_pct e valor_ponderado_risco para priorização de investigação.",
            data_source="fact_ensemble agregado por no_doc",
            calculation="MAX(score_r_pct), SUM(valor_ponderado_risco), MAX(n_grupos_sinalizado)",
            analysis_guide="Casos no topo combinam risco alto e impacto financeiro; usar como entrada para IA de caso.",
            related_components="cmd_kpi_valor_risco,rf_tabela_criticidade,ia_tabela_mestre",
            filters_applicable="periodo,area_depto,destino,n_grupos",
            caveats="Ordenação pode variar quando há empates em score_r_pct.",
        ),
        ComponentContext(
            component_id="sp_gantt_execucao",
            component_type="chart_timeline",
            tab_id="tab_saude_pipeline",
            display_name="Gantt de Execução do Pipeline",
            description="Linha do tempo de etapas executadas com início e fim por arquivo/etapa.",
            data_source="fact_pipeline_log",
            calculation="timeline(inicio, fim) por arquivo + etapa",
            analysis_guide="Duracões crescentes sinalizam gargalo; comparar execução entre arquivos e etapas.",
            related_components="sp_alerta_regressao,sp_metricas_resultado,sp_freshness",
            filters_applicable="arquivo,etapa,janela_tempo",
            caveats="Depende de preenchimento consistente de inicio/fim nos logs.",
        ),
        ComponentContext(
            component_id="qc_grafo_rede",
            component_type="graph_network",
            tab_id="tab_qualidade_cadastral",
            display_name="Rede no_doc-destino-cpf_cnpj",
            description="Rede de relacionamento entre documento, destino e entidade cadastral para evidenciar conexões suspeitas.",
            data_source="fact_ensemble LEFT JOIN dim_destino_bp",
            calculation="nós por tipo + arestas no_doc->destino e destino->cpf_cnpj",
            analysis_guide="Convergência de múltiplos no_doc no mesmo destino/cpf_cnpj indica possível concentração de risco.",
            related_components="qc_conflitos,qc_sem_match,rf_scatter_risco_valor",
            filters_applicable="top_score,area_depto,destino",
            caveats="Layout simplificado por camadas não representa distância semântica entre nós.",
        ),
        ComponentContext(
            component_id="de_psi_por_feature",
            component_type="chart_bar",
            tab_id="tab_drift_estabilidade",
            display_name="PSI por Feature",
            description="Monitora mudança de distribuição entre período de referência e período corrente por feature-chave.",
            data_source="fact_drift (source=build_calc) derivado de fact_ensemble",
            calculation="PSI em 10 bins quantílicos do período de referência",
            analysis_guide="PSI > 0,25 sugere drift relevante; cruzar com KS para avaliar separação de distribuições.",
            related_components="de_ks_por_feature,de_drift_temporal,de_referencia_treino",
            filters_applicable="feature,period_ref,period_cmp",
            caveats="Comparação limitada aos dois períodos mensais mais recentes.",
        ),
    ]

    todo_ids = [
        ("cmd_kpi_total_pagamentos", "tab_comando"),
        ("cmd_kpi_valor_total", "tab_comando"),
        ("cmd_kpi_atipicos", "tab_comando"),
        ("cmd_kpi_score_r_medio", "tab_comando"),
        ("cmd_chart_tendencia_temporal", "tab_comando"),
        ("cmd_heatmap_temporal", "tab_comando"),
        ("cmd_rank_unidades", "tab_comando"),
        ("cmd_rank_destinos", "tab_comando"),
        ("cmd_rank_no_doc", "tab_comando"),
        ("sp_matriz_status", "tab_saude_pipeline"),
        ("sp_gantt_execucao", "tab_saude_pipeline"),
        ("sp_alerta_regressao", "tab_saude_pipeline"),
        ("sp_freshness", "tab_saude_pipeline"),
        ("sp_cobertura_etapas", "tab_saude_pipeline"),
        ("sp_metricas_resultado", "tab_saude_pipeline"),
        ("sp_coverage_pytest", "tab_saude_pipeline"),
        ("sp_coverage_tendencia", "tab_saude_pipeline"),
        ("me_taxa_sinalizacao", "tab_modelos_ensemble"),
        ("me_upset_modelos", "tab_modelos_ensemble"),
        ("me_correlacao_intragrupo", "tab_modelos_ensemble"),
        ("me_consenso_curva", "tab_modelos_ensemble"),
        ("me_wi_pesos", "tab_modelos_ensemble"),
        ("me_filtro_grupo", "tab_modelos_ensemble"),
        ("rf_waterfall_impacto", "tab_risco_financeiro"),
        ("rf_pareto_destinos", "tab_risco_financeiro"),
        ("rf_pareto_no_doc", "tab_risco_financeiro"),
        ("rf_tabela_criticidade", "tab_risco_financeiro"),
        ("rf_alto_valor_baixo_hist", "tab_risco_financeiro"),
        ("de_psi_por_feature", "tab_drift_estabilidade"),
        ("de_ks_por_feature", "tab_drift_estabilidade"),
        ("de_drift_temporal", "tab_drift_estabilidade"),
        ("de_taxa_modelo_temporal", "tab_drift_estabilidade"),
        ("de_radar_periodos", "tab_drift_estabilidade"),
        ("de_alertas_estabilidade", "tab_drift_estabilidade"),
        ("de_referencia_treino", "tab_drift_estabilidade"),
        ("ex_contrib_features", "tab_explicabilidade"),
        ("ex_desvio_referencia", "tab_explicabilidade"),
        ("ex_regras_acionadas", "tab_explicabilidade"),
        ("ex_scatter_embedding_2d", "tab_explicabilidade"),
        ("ex_texto_explicacao", "tab_explicabilidade"),
        ("ia_filtro_grupo", "tab_ia_casos"),
        ("ia_dossie_lateral", "tab_ia_casos"),
        ("ia_textos_pagamento", "tab_ia_casos"),
        ("ia_cadastro_destino", "tab_ia_casos"),
        ("ia_timeline_caso", "tab_ia_casos"),
        ("ia_navegacao_caso", "tab_ia_casos"),
        ("ia_consulta_ia_caso", "tab_ia_casos"),
        ("qc_completude_campos", "tab_qualidade_cadastral"),
        ("qc_sem_match", "tab_qualidade_cadastral"),
        ("qc_conflitos", "tab_qualidade_cadastral"),
        ("qc_grafo_rede", "tab_qualidade_cadastral"),
        ("qc_destinos_oov", "tab_qualidade_cadastral"),
        ("ps_busca", "tab_pesquisa_score"),
        ("ps_filtros_avancados", "tab_pesquisa_score"),
        ("ps_resultado_busca", "tab_pesquisa_score"),
        ("ps_detalhe_registro", "tab_pesquisa_score"),
        ("ps_contexto_ruler", "tab_pesquisa_score"),
        ("ps_embedding_distancia", "tab_pesquisa_score"),
        ("exp_gerador_relatorio", "tab_exportacao"),
        ("exp_formatos", "tab_exportacao"),
        ("exp_pacote_caso", "tab_exportacao"),
        ("exp_log_sessao", "tab_exportacao"),
    ]

    critical_ids = {c.component_id for c in critical}
    todos = [_todo_context(cid, tab_id) for cid, tab_id in todo_ids if cid not in critical_ids]
    return critical + todos
