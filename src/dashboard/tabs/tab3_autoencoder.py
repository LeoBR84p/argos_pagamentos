from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.dashboard import data_loader, config

MODEL_NAME = 'Autoencoder'

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2(f"Detalhes do Modelo: {MODEL_NAME}", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Distribuição do Grau de Atipicidade"),
                dbc.CardBody(dcc.Graph(id='ae-score-dist', style={'height': '400px'}))
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Grau de Atipicidade vs Valor Financeiro"),
                dbc.CardBody(dcc.Graph(id='ae-score-scatter', style={'height': '400px'}))
            ])
        ], width=6),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Top Atipicidades", className="mb-3"),
            dash_table.DataTable(
                id='ae-table',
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
    html.Div(id="ae-dummy", style={"display": "none"})
], fluid=True)

# Executar ao carregar a página
@callback(
    [Output("ae-score-dist", "figure"),
     Output("ae-score-scatter", "figure"),
     Output("ae-table", "data")],
    Input("ae-dummy", "children"),
    prevent_initial_call=False
)
def update_ae_view(_):
    """Atualiza ae view."""
    try:
        return get_autoencoder_figures()
    except Exception as e:
        print(f"Erro no callback Autoencoder: {e}")
        import traceback
        traceback.print_exc()
        empty_fig = go.Figure()
        empty_fig.update_layout(title=f"Erro: {str(e)}", height=400)
        return empty_fig, empty_fig, []


def get_autoencoder_figures():
    """Obtem autoencoder figures."""
    df = data_loader.get_model_data(MODEL_NAME)
    
    print(f"DEBUG: Autoencoder DataFrame shape: {df.shape}")
    print(f"DEBUG: Autoencoder columns: {list(df.columns)[:10]}")  # Primeiras 10 colunas
    
    if df.empty:
        print("⚠️  Autoencoder: DataFrame vazio!")
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados", height=400)
        return empty_fig, empty_fig, []

    # Normalização 0-1 do erro de reconstrução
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
         def format_mont(x):
             """Formata mont."""
             try:
                 if isinstance(x, str):
                     # Converter de string brasileira para float
                     x = float(x.replace('.', '').replace(',', '.'))
                 elif pd.isna(x):
                     return "N/A"
                 else:
                     x = float(x)
                 # Formatar com separadores brasileiros
                 return f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.')
             except Exception as e:
                 print(f"Erro formatando mont_mi: {x} - {e}")
                 return str(x)
         df_anom['mont_mi'] = df_anom['mont_mi'].apply(format_mont)
         
    if 'grau_anomalia' in df_anom.columns:
        def format_error(x):
            """Formata error."""
            try:
                if pd.isna(x):
                    return "N/A"
                return f"{float(x):.4f}"
            except Exception as e:
                print(f"Erro formatando grau_anomalia: {x} - {e}")
                return str(x)
        df_anom['reconstruction_error'] = df_anom['grau_anomalia'].apply(format_error)

    table_data = df_anom[['id', 'emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'reconstruction_error']].to_dict('records')

    return fig_dist, fig_scatter, table_data
