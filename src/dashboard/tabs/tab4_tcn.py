from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.dashboard import data_loader, config

MODEL_NAME = 'TCN'

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2(f"Detalhes do Modelo: {MODEL_NAME}", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Distribuição do Grau de Atipicidade"),
                dbc.CardBody(dcc.Graph(id='tcn-score-dist', style={'height': '400px'}))
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Grau de Atipicidade vs Valor Financeiro"),
                dbc.CardBody(dcc.Graph(id='tcn-score-scatter', style={'height': '400px'}))
            ])
        ], width=6),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Top Atipicidades", className="mb-3"),
            dash_table.DataTable(
                id='tcn-table',
                columns=[
                    {"name": "ID", "id": "id"},
                    {"name": "Empresa", "id": "emp"},
                    {"name": "Documento", "id": "no_doc"},
                    {"name": "Lotação", "id": "nome_lotacao"},
                    {"name": "Data", "id": "data_lancto"},
                    {"name": "Valor Financeiro", "id": "mont_mi"},
                    {"name": "Grau de Atipicidade", "id": "reconstruction_error"},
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
    html.Div(id="tcn-dummy", style={"display": "none"})
], fluid=True)


def get_tcn_figures():
    """Obtem tcn figures."""
    df = data_loader.get_model_data(MODEL_NAME)
    
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados", height=400)
        return empty_fig, empty_fig, []

    # Normalização 0-1 do erro
    if 'reconstruction_error' in df.columns:
        # Convert reconstruction_error from string (possibly Brazilian format) to numeric
        if df['reconstruction_error'].dtype == 'object':
            # Check if it's Brazilian format (has comma as decimal)
            sample_vals = df['reconstruction_error'].dropna().astype(str)
            if len(sample_vals) > 0 and ',' in sample_vals.iloc[0]:
                # Brazilian format: remove dot (thousands) and replace comma (decimal) with dot
                df['reconstruction_error'] = (
                    df['reconstruction_error']
                    .astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                )
                df['reconstruction_error'] = pd.to_numeric(df['reconstruction_error'], errors='coerce')
            else:
                # English format or numeric: convert directly
                df['reconstruction_error'] = pd.to_numeric(df['reconstruction_error'], errors='coerce')
        else:
            df['reconstruction_error'] = pd.to_numeric(df['reconstruction_error'], errors='coerce')
        
        # Only compute grau_anomalia if we have valid numeric values
        if df['reconstruction_error'].notna().any():
            err_min = df['reconstruction_error'].min()
            err_max = df['reconstruction_error'].max()
            denom = (err_max - err_min) if (err_max - err_min) != 0 else 1
            df['grau_anomalia'] = (df['reconstruction_error'] - err_min) / denom
        else:
            df['grau_anomalia'] = None
    else:
        df['grau_anomalia'] = None

    # 1. Score Distribution
    if 'grau_anomalia' in df.columns and df['grau_anomalia'].notna().any():
        fig_dist = px.histogram(df, x='grau_anomalia', nbins=50, title="Distribuição do Grau de Atipicidade", template=config.PLOTLY_TEMPLATE, labels={'grau_anomalia': 'Grau de Atipicidade', 'count': 'Frequência'})
        fig_dist.update_layout(height=400, xaxis_title="Grau de Atipicidade", yaxis_title="Frequência")
    else:
        fig_dist = go.Figure()
        fig_dist.update_layout(title="Coluna de erro não encontrada", height=400)

    # 2. Scatter Plot
    if 'grau_anomalia' in df.columns and config.VALUE_COL in df.columns and df['grau_anomalia'].notna().any():
        fig_scatter = px.scatter(
            df,
            x=config.VALUE_COL,
            y='grau_anomalia',
            color='grau_anomalia',
            title="Grau de Atipicidade vs Valor Financeiro",
            template=config.PLOTLY_TEMPLATE,
            hover_data=['id', 'no_doc', 'nome_lotacao'],
            color_continuous_scale='RdYlGn_r',
            labels={config.VALUE_COL: 'Valor Financeiro', 'grau_anomalia': 'Grau de Atipicidade'}
        )
        fig_scatter.update_layout(height=400, xaxis_title="Valor Financeiro", yaxis_title="Grau de Atipicidade")
    else:
        fig_scatter = go.Figure()
        fig_scatter.update_layout(title="Dados insuficientes para scatter plot", height=400)

    # 3. Table Data
    if 'anomaly_label' in df.columns:
        df_anom = df[df['anomaly_label'] == 1].copy()
    else:
        df_anom = df.sort_values(by='reconstruction_error', ascending=False).head(100).copy()
    
    # Format
    if 'data_lancto' in df_anom.columns:
         df_anom['data_lancto'] = pd.to_datetime(df_anom['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
    
    if 'mont_mi' in df_anom.columns:
         df_anom['mont_mi'] = pd.to_numeric(df_anom['mont_mi'], errors='coerce')
         df_anom['mont_mi'] = df_anom['mont_mi'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')
         
    if 'grau_anomalia' in df_anom.columns:
        df_anom['grau_anomalia'] = pd.to_numeric(df_anom['grau_anomalia'], errors='coerce')
        df_anom['reconstruction_error'] = df_anom['grau_anomalia'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")

    table_data = df_anom[['id', 'emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'reconstruction_error']].to_dict('records')

    return fig_dist, fig_scatter, table_data

@callback(
    [Output("tcn-score-dist", "figure"),
     Output("tcn-score-scatter", "figure"),
     Output("tcn-table", "data")],
    [Input("tcn-dummy", "children")]
)
def update_tcn_view(_):
    """Atualiza tcn view."""
    return get_tcn_figures()
