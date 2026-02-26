"""Dashboard Tab para Forecast de Série Temporal - Previsão e Detecção de Situações Atípicas.

Apresenta:
- Previsões mensais por série (unidade x fornecedor) via ARIMA/SARIMA ou TSB
- Comparação realizados vs. previstos
- Scores de anomalia com classificação (normal/atenção/anomalia)
- Análise de erro relativo e z-score
- Agregação hierárquica (bottom/unidade/fornecedor/geral)
"""

from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from pathlib import Path
import os

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# ============================================================================
# LAYOUT
# ============================================================================

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Forecast de Série Temporal - Previsão e Detecção de Situações Atípicas", className="text-primary"), width=12)
    ], className="mb-4"),

    # Info Alert
    dbc.Row([
        dbc.Col(
            dbc.Alert(
                [
                    html.Strong("O que é Forecast Temporal:"),
                    html.Ul([
                        html.Li("Modelagem de séries temporais univariadas por série (unidade x fornecedor) com 3 estratégias:"),
                        html.Ul([
                            html.Li([html.Strong("SARIMA: "), "Para séries com ≥18 meses e padrões regulares. Ordem selecionada por grid search com validação de resíduos."]),
                            html.Li([html.Strong("ARIMA: "), "Para séries com 6-17 meses ou quando SARIMA falha. Fallback automático para (0,1,1)."]),
                            html.Li([html.Strong("TSB (Temporal Simple Baseline): "), "Para séries intermitentes (<6 não-zeros, gaps >4 meses, ou <50% densidade). Calcula p(ativação) e q(valor|ativo)."]),
                        ]),
                        html.Li([html.Strong("Estratégia de Fallback: "), "Se ajuste falha: (1) Mediana dos últimos 6 meses se modelo converge com forecast ruim; (2) Zero se últimos 6 meses=0; (3) Mediana se série intermitente extrema."]),
                        html.Li([html.Strong("Status Não Verificado: "), "Atribuído quando série não tem dados suficientes (hist<2 meses) ou foi para TSB/fallback."]),
                        html.Li("Score: Erro relativo simétrico padronizado (z-score) contra histórico de treino."),
                        html.Li("Classificação: normal (|z|<1), atenção (1≤|z|<2), anomalia (|z|≥2), não verificado (série sem modelo estável)."),
                        html.Li("Reconciliação: Bottom-up por unidade, fornecedor e total geral."),
                    ], className="mb-0")
                ],
                color="info", className="mb-3", style={"fontSize": "12px"}
            ), width=12
        )
    ]),

    # Summary Cards
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Total de Séries Modeladas", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-series-count", style={"fontSize": "16px", "fontWeight": "bold", "color": "#00A8E8", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Anomalias Detectadas", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-anomalies-count", style={"fontSize": "16px", "fontWeight": "bold", "color": "#F25F5C", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Atenção", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-attention-count", style={"fontSize": "16px", "fontWeight": "bold", "color": "#FFD166", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Normal", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-normal-count", style={"fontSize": "16px", "fontWeight": "bold", "color": "#00CC66", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Não Verificado", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-notverified-count", style={"fontSize": "16px", "fontWeight": "bold", "color": "#999999", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Séries Únicas", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="sarima-unique-series", style={"fontSize": "16px", "fontWeight": "bold", "color": "#666666", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
    ], className="mb-4"),

    # Filters and Visualization
    dbc.Row([
        dbc.Col([
            dbc.Label("Selecionar Unidade:", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id='sarima-unidade-filter',
                placeholder="Todas as unidades",
                clearable=True,
                style={"marginBottom": "1rem"}
            )
        ], width=4),
        dbc.Col([
            dbc.Label("Selecionar Fornecedor:", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id='sarima-fornecedor-filter',
                placeholder="Todos os fornecedores",
                clearable=True,
                style={"marginBottom": "1rem"}
            )
        ], width=4),
        dbc.Col([
            dbc.Label("Filtrar por Classificação:", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id='sarima-classification-filter',
                options=[
                    {"label": "Todas", "value": "all"},
                    {"label": "Anomalia", "value": "anomalia"},
                    {"label": "Atenção", "value": "atenção"},
                    {"label": "Normal", "value": "normal"},
                    {"label": "Não Verificado", "value": "não verificado"}
                ],
                value="all",
                clearable=False,
                style={"marginBottom": "1rem"}
            )
        ], width=4)
    ], className="mb-3"),

    # Classification Distribution
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='sarima-classification-dist', style={'height': '350px'})
        ], width=6),
        dbc.Col([
            dcc.Graph(id='sarima-error-dist', style={'height': '350px'})
        ], width=6)
    ], className="mb-4"),

    # Time Series: Real vs Forecast
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='sarima-forecast-series', style={'height': '400px'})
        ], width=12)
    ], className="mb-4"),

    # Z-Score Distribution
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='sarima-zscore-dist', style={'height': '350px'})
        ], width=12)
    ], className="mb-4"),

    # Detailed Table
    dbc.Row([
        dbc.Col([
            html.H4("Scores Detalhados (Por Série Mensal)", className="mt-4 mb-3"),
            dash_table.DataTable(
                id='sarima-scores-table',
                columns=[
                    {"name": "Mês", "id": "mes"},
                    {"name": "Unidade", "id": "nome_lotacao"},
                    {"name": "Fornecedor", "id": "destino"},
                    {"name": "Realizado (R$)", "id": "y_real", "type": "numeric", "format": {"specifier": ",.2f"}},
                    {"name": "Previsto (R$)", "id": "y_prev", "type": "numeric", "format": {"specifier": ",.2f"}},
                    {"name": "Erro Relativo", "id": "err_rel", "type": "numeric", "format": {"specifier": ".4f"}},
                    {"name": "Z-Score", "id": "z_score", "type": "numeric", "format": {"specifier": ".4f"}},
                    {"name": "Classificação", "id": "nivel_anomalia"},
                ],
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'left', 'fontFamily': 'Arial', 'fontSize': '12px'},
                style_header={
                    'backgroundColor': '#00A8E8',
                    'fontWeight': 'bold',
                    'color': 'white'
                },
                style_data_conditional=[
                    {
                        'if': {'column_id': 'nivel_anomalia', 'filter_query': '{nivel_anomalia} = "anomalia"'},
                        'backgroundColor': '#FFE6E6',
                        'color': '#FF0055'
                    },
                    {
                        'if': {'column_id': 'nivel_anomalia', 'filter_query': '{nivel_anomalia} = "atenção"'},
                        'backgroundColor': '#FFF8E6',
                        'color': '#FF9900'
                    },
                    {
                        'if': {'column_id': 'nivel_anomalia', 'filter_query': '{nivel_anomalia} = "normal"'},
                        'backgroundColor': '#E6F9E6',
                        'color': '#00CC66'
                    },
                    {
                        'if': {'column_id': 'nivel_anomalia', 'filter_query': '{nivel_anomalia} = "não verificado"'},
                        'backgroundColor': '#F5F5F5',
                        'color': '#999999'
                    },
                ],
                page_size=15,
                sort_action='native',
                filter_action='native'
            )
        ], width=12)
    ]),

    html.Div(id="sarima-dummy", style={"display": "none"})
], fluid=True)


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def convert_br_currency_to_float(value) -> float:
    """
    Converter valor em formato monetário brasileiro para float.
    Ex: "4.214,96" -> 4214.96
    
    Args:
        value: String em formato brasileiro ou número
        
    Returns:
        Float ou NaN
    """
    if pd.isna(value):
        return np.nan
    
    # Se já é número, retornar como está
    if isinstance(value, (int, float)):
        return float(value)
    
    # Se é string, converter
    if isinstance(value, str):
        value = value.strip()
        if not value or value == '':
            return np.nan
        
        # Formato brasileiro: "4.214,96" -> 4214.96
        try:
            # Remove espaços
            value = value.replace(' ', '')
            # Verifica se tem vírgula (separador decimal brasileiro)
            if ',' in value:
                # Remove pontos (milhares) e substitui vírgula por ponto
                value = value.replace('.', '').replace(',', '.')
            return float(value)
        except:
            return np.nan
    
    return np.nan


def load_sarima_data() -> pd.DataFrame:
    """
    Carregar dados de score do SARIMA.
    
    Returns:
        DataFrame com scores SARIMA ou DataFrame vazio se arquivo não existir
    """
    sarima_file = Path(os.getcwd()) / 'output' / 'sarima_pagamentos_anomalias.csv'
    
    if not sarima_file.exists():
        logger.warning(f"Arquivo SARIMA não encontrado: {sarima_file}")
        return pd.DataFrame()
    
    try:
        logger.info(f"Carregando SARIMA: {sarima_file}")
        df = pd.read_csv(str(sarima_file), sep=';')
        
        # Garantir que nome_lotacao e destino sejam sempre string
        for col in ['nome_lotacao', 'destino']:
            if col in df.columns:
                df[col] = df[col].astype(str)
        
        # Converter campos monetários que podem estar em formato brasileiro
        for col in ['y_real', 'y_prev']:
            if col in df.columns:
                df[col] = df[col].apply(convert_br_currency_to_float)
        
        # Converter outros campos numéricos
        for col in ['err_rel', 'z_score', 'ci_lower', 'ci_upper']:
            if col in df.columns:
                df[col] = df[col].apply(convert_br_currency_to_float)
        
        logger.info(f"SARIMA carregado: {len(df)} linhas")
        return df
    except Exception as e:
        logger.error(f"Erro ao carregar SARIMA: {e}")
        return pd.DataFrame()


# ============================================================================
# CALLBACKS
# ============================================================================

@callback(
    [
        Output('sarima-series-count', 'children'),
        Output('sarima-anomalies-count', 'children'),
        Output('sarima-attention-count', 'children'),
        Output('sarima-normal-count', 'children'),
        Output('sarima-notverified-count', 'children'),
        Output('sarima-unique-series', 'children'),
        Output('sarima-unidade-filter', 'options'),
        Output('sarima-fornecedor-filter', 'options'),
    ],
    Input('sarima-dummy', 'children')
)
def update_summary(dummy):
    """Atualizar resumo e dropdowns."""
    df = load_sarima_data()
    
    if df.empty:
        return [
            "—", "—", "—", "—", "—", "—",
            [], []
        ]
    
    # Contar transações por classificação
    anomalies = (df['nivel_anomalia'] == 'anomalia').sum()
    attention = (df['nivel_anomalia'] == 'atenção').sum()
    normal = (df['nivel_anomalia'] == 'normal').sum()
    not_verified = (df['nivel_anomalia'] == 'não verificado').sum()
    
    # Contar séries únicas (agregadas)
    df_unique = df.groupby(['mes', 'nome_lotacao', 'destino']).first().reset_index()
    series_count = df_unique.groupby(['nome_lotacao', 'destino']).size().shape[0]
    unique_series_with_month = len(df_unique)
    
    # Opções de filtro
    unidades = [{"label": u, "value": u} for u in sorted(df['nome_lotacao'].unique())]
    fornecedores = [{"label": f, "value": f} for f in sorted(df['destino'].unique())]
    
    return [
        str(series_count),
        str(anomalies),
        str(attention),
        str(normal),
        str(not_verified),
        str(unique_series_with_month),
        unidades,
        fornecedores
    ]


@callback(
    [
        Output('sarima-classification-dist', 'figure'),
        Output('sarima-error-dist', 'figure'),
        Output('sarima-zscore-dist', 'figure'),
        Output('sarima-forecast-series', 'figure'),
        Output('sarima-scores-table', 'data'),
    ],
    [
        Input('sarima-unidade-filter', 'value'),
        Input('sarima-fornecedor-filter', 'value'),
        Input('sarima-classification-filter', 'value'),
    ]
)
def update_visualizations(selected_unidade, selected_fornecedor, selected_classification):
    """Atualizar gráficos e tabelas."""
    df = load_sarima_data()
    
    if df.empty:
        return [
            go.Figure().add_annotation(text="Sem dados"),
            go.Figure().add_annotation(text="Sem dados"),
            go.Figure().add_annotation(text="Sem dados"),
            go.Figure().add_annotation(text="Sem dados"),
            []
        ]
    
    # Filtrar por unidade
    if selected_unidade:
        df = df[df['nome_lotacao'] == selected_unidade]
    
    # Filtrar por fornecedor
    if selected_fornecedor:
        df = df[df['destino'] == selected_fornecedor]
    
    # Filtrar por classificação
    if selected_classification and selected_classification != 'all':
        df = df[df['nivel_anomalia'] == selected_classification]
    
    # 1. Distribuição de Classificação
    class_counts = df['nivel_anomalia'].value_counts()
    fig_class = px.bar(
        x=class_counts.index,
        y=class_counts.values,
        labels={'x': 'Classificação', 'y': 'Quantidade'},
        color=class_counts.index,
        color_discrete_map={
            'anomalia': '#FF0055',
            'atenção': '#FFD166',
            'normal': '#00CC66',
            'não verificado': '#999999'
        },
        title='Distribuição de Classificação de Anomalias'
    )
    fig_class.update_layout(showlegend=False)
    
    # 2. Distribuição de Erro Relativo
    fig_err = px.histogram(
        df,
        x='err_rel',
        nbins=30,
        title='Distribuição de Erro Relativo',
        labels={'err_rel': 'Erro Relativo', 'count': 'Frequência'},
        color_discrete_sequence=['#00A8E8']
    )
    
    # 3. Distribuição de Z-Score
    fig_z = px.histogram(
        df,
        x='z_score',
        nbins=30,
        title='Distribuição de Z-Score',
        labels={'z_score': 'Z-Score', 'count': 'Frequência'},
        color_discrete_sequence=['#118AB2']
    )
    fig_z.add_vline(x=-2, line_dash="dash", line_color="red", annotation_text="Limite Anomalia")
    fig_z.add_vline(x=-1, line_dash="dash", line_color="orange", annotation_text="Limite Atenção")
    fig_z.add_vline(x=1, line_dash="dash", line_color="orange")
    fig_z.add_vline(x=2, line_dash="dash", line_color="red")
    
    # 4. Série temporal: Real vs Previsto (se houver)
    if not df.empty and 'mes' in df.columns:
        df_ts = df.sort_values('mes')
        
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=df_ts['mes'],
            y=df_ts['y_real'],
            mode='lines+markers',
            name='Realizado',
            line=dict(color='#00A8E8', width=2),
            marker=dict(size=6)
        ))
        fig_ts.add_trace(go.Scatter(
            x=df_ts['mes'],
            y=df_ts['y_prev'],
            mode='lines+markers',
            name='Previsto',
            line=dict(color='#F25F5C', width=2, dash='dash'),
            marker=dict(size=6)
        ))
        
        fig_ts.update_layout(
            title='Série Temporal: Realizado vs Previsto',
            xaxis_title='Mês',
            yaxis_title='Valor (R$)',
            hovermode='x unified',
            height=400
        )
    else:
        fig_ts = go.Figure().add_annotation(text="Sem dados temporais")
    
    # 5. Tabela de detalhes (agregada por série mensal, sem repetição)
    # Select only columns that exist in the dataframe
    available_cols = ['mes', 'nome_lotacao', 'destino', 'y_real', 'y_prev', 'err_rel', 'z_score', 'nivel_anomalia']
    existing_cols = [col for col in available_cols if col in df.columns]
    
    # Agrupar por série (mes, nome_lotacao, destino) para eliminar duplicatas de transações
    # Pegar primeiro registro de cada série (scores são idênticos para mesma série)
    df_distinct = df.groupby(['mes', 'nome_lotacao', 'destino'], as_index=False).first()
    table_data = df_distinct[existing_cols].head(100).to_dict('records')
    
    return [
        fig_class,
        fig_err,
        fig_z,
        fig_ts,
        table_data
    ]
