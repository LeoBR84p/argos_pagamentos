from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.dashboard import data_loader, config

MODEL_NAME = 'Isolation Forest'

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2(f"Detalhes do Modelo: {MODEL_NAME}", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Distribuição do Grau de Atipicidade"),
                dbc.CardBody(dcc.Graph(id='iso-score-dist', style={'height': '400px'}))
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Grau de Atipicidade vs Valor Financeiro"),
                dbc.CardBody(dcc.Graph(id='iso-score-scatter', style={'height': '400px'}))
            ])
        ], width=6),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Top Atipicidades", className="mb-3"),
            dash_table.DataTable(
                id='iso-table',
                columns=[
                    {"name": "ID", "id": "id"},
                    {"name": "Empresa", "id": "emp"},
                    {"name": "Documento", "id": "no_doc"},
                    {"name": "Lotação", "id": "nome_lotacao"},
                    {"name": "Data", "id": "data_lancto"},
                    {"name": "Valor Financeiro", "id": "mont_mi"},
                    {"name": "Tipo Doc", "id": "doc_tipo"},
                    {"name": "Grau de Atipicidade", "id": "anomaly_score"},
                ],
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'left', 'fontFamily': 'Arial'},
                style_header={
                    'backgroundColor': 'rgb(230, 230, 230)',
                    'fontWeight': 'bold'
                },
                page_size=10
            )
        ], width=12)
    ]),
    html.Div(id="iso-dummy", style={"display": "none"})
], fluid=True)


def get_iso_forest_figures():
    """Obtem iso forest figures."""
    df = data_loader.get_model_data(MODEL_NAME)
    
    if df.empty:
        print(f"WARNING: {MODEL_NAME} retornou DataFrame vazio")
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados", height=400)
        return empty_fig, empty_fig, []

    # 1. Score Distribution
    if 'anomaly_score' in df.columns:
        fig_dist = px.histogram(df, x='anomaly_score', nbins=50, title="Distribuição do Grau de Atipicidade", template=config.PLOTLY_TEMPLATE, labels={'anomaly_score': 'Grau de Atipicidade', 'count': 'Frequência'})
        fig_dist.update_layout(height=400, xaxis_title="Grau de Atipicidade", yaxis_title="Frequência")
    else:
        fig_dist = go.Figure()
        fig_dist.update_layout(title="Coluna de score não encontrada", height=400)

    # 2. Scatter Plot
    if 'anomaly_score' in df.columns and config.VALUE_COL in df.columns:
        df_plot = df.copy()
        df_plot['anomaly_score_inv'] = df_plot['anomaly_score'] * -1
        
        fig_scatter = px.scatter(
            df_plot,
            x=config.VALUE_COL,
            y='anomaly_score',
            color='anomaly_score_inv',
            title="Grau de Atipicidade vs Valor Financeiro",
            template=config.PLOTLY_TEMPLATE,
            hover_data=['id', 'no_doc', 'nome_lotacao'],
            color_continuous_scale='RdYlGn_r',
            labels={config.VALUE_COL: 'Valor Financeiro', 'anomaly_score': 'Grau de Atipicidade', 'anomaly_score_inv': 'Intensidade (invertido)'}
        )
        fig_scatter.update_layout(height=400, xaxis_title="Valor Financeiro", yaxis_title="Grau de Atipicidade")
    else:
        fig_scatter = go.Figure()
        fig_scatter.update_layout(title="Dados insuficientes para scatter plot", height=400)

    # 3. Table Data
    # Isolation Forest usa -1 para anomalias e 1 para normais
    if 'anomaly_label' in df.columns:
        df_anom = df[df['anomaly_label'] == -1].copy()
    else:
        df_anom = df.sort_values(by='anomaly_score', ascending=False).head(100).copy()
    
    # Format
    if 'data_lancto' in df_anom.columns:
         df_anom['data_lancto'] = pd.to_datetime(df_anom['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
    
    if 'mont_mi' in df_anom.columns:
         df_anom['mont_mi'] = pd.to_numeric(df_anom['mont_mi'], errors='coerce')
         df_anom['mont_mi'] = df_anom['mont_mi'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')
         
    if 'anomaly_score' in df_anom.columns:
        df_anom['anomaly_score'] = pd.to_numeric(df_anom['anomaly_score'], errors='coerce')
        df_anom['anomaly_score'] = df_anom['anomaly_score'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else 'N/A')

    # Select only columns that exist
    desired_cols = ['id', 'emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'doc_tipo', 'anomaly_score']
    available_cols = [col for col in desired_cols if col in df_anom.columns]
    table_data = df_anom[available_cols].to_dict('records') if available_cols else []

    return fig_dist, fig_scatter, table_data

@callback(
    [Output("iso-score-dist", "figure"),
     Output("iso-score-scatter", "figure"),
     Output("iso-table", "data")],
    [Input("iso-dummy", "children")]
)
def update_iso_view(_):
    """Atualiza iso view."""
    return get_iso_forest_figures()
