from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import os
from src.dashboard import data_loader, config
from src.config import DIST_QUARTIL_CFG

MODEL_NAME = 'IQR'

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2(f"Detalhes do Modelo: Distribuição Interquartil", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Boxplots - Top 5 Lotações com Mais Atipicidades"),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            dcc.Dropdown(
                                id='iqr-lotacoes-dropdown',
                                options=[],
                                value='all',
                                clearable=False,
                                placeholder="Selecione uma lotação ou Todas"
                            )
                        ], width=6)
                    ], className="mb-3"),
                    dcc.Graph(id='iqr-boxplots', style={'height': '500px'})
                ])
            ])
        ], width=12),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Atipicidades Detectadas", className="mb-3"),
            dash_table.DataTable(
                id='iqr-table',
                columns=[
                    {"name": "ID", "id": "id"},
                    {"name": "Empresa", "id": "emp"},
                    {"name": "Documento", "id": "no_doc"},
                    {"name": "Lotação", "id": "nome_lotacao"},
                    {"name": "Data", "id": "data_lancto"},
                    {"name": "Valor", "id": "mont_mi"},
                    {"name": "Tipo Doc", "id": "doc_tipo"},
                    {"name": "Limite Superior", "id": "upper_bound"},
                ],
                style_table={'overflowX': 'auto'},
                style_cell={'textAlign': 'left', 'fontFamily': 'Arial'},
                style_header={
                    'backgroundColor': 'rgb(230, 230, 230)',
                    'fontWeight': 'bold'
                },
                page_size=15
            )
        ], width=12)
    ]),
    html.Div(id="iqr-dummy", style={"display": "none"})
], fluid=True)


def _build_lotacao_options(df_anomalies: pd.DataFrame) -> list:
    """Cria opções para o dropdown: 'Todas' + top 5 lotações."""
    if 'nome_lotacao' not in df_anomalies.columns:
        return [{'label': 'Todas', 'value': 'all'}]
    top_lotacoes = df_anomalies['nome_lotacao'].value_counts().head(5).index.tolist()
    options = [{'label': 'Todas', 'value': 'all'}]
    options.extend({'label': lot, 'value': lot} for lot in top_lotacoes)
    return options


def get_iqr_figures(selected_lotacao: str | None):
    """Obtem iqr figures."""
    df_anomalies = data_loader.get_model_data(MODEL_NAME)
    lotacao_options = _build_lotacao_options(df_anomalies)

    if df_anomalies.empty:
        print(f"WARNING: {MODEL_NAME} retornou DataFrame vazio")
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados de atipicidades", height=500)
        return empty_fig, [], lotacao_options, 'all'

    # Identificar top 5 lotações com mais atipicidades
    if 'nome_lotacao' in df_anomalies.columns:
        top_lotacoes = df_anomalies['nome_lotacao'].value_counts().head(5).index.tolist()
    else:
        fig = go.Figure().update_layout(title="Coluna nome_lotacao não encontrada", height=500)
        return fig, [], lotacao_options, 'all'

    # Filtrar conforme seleção (ou manter todas)
    if selected_lotacao and selected_lotacao != 'all':
        top_lotacoes = [lot for lot in top_lotacoes if lot == selected_lotacao]
        df_anomalies = df_anomalies[df_anomalies['nome_lotacao'] == selected_lotacao]

    # Carregar dados base para os boxplots
    try:
        base_path = os.path.join(config.DATA_PATH, '..', '..', 'input', 'basepagamentos.csv')
        base_path = os.path.normpath(base_path)
        
        df_base = pd.read_csv(base_path, sep=';', decimal=',')
        
        # Filtrar por datas do config
        df_base['data_lancto'] = pd.to_datetime(df_base['data_lancto'], dayfirst=True, errors='coerce')
        start_date = pd.to_datetime(DIST_QUARTIL_CFG.date_start, dayfirst=True)
        end_date = pd.to_datetime(DIST_QUARTIL_CFG.date_end, dayfirst=True)
        
        df_base = df_base[(df_base['data_lancto'] >= start_date) & (df_base['data_lancto'] <= end_date)]
        
        # Converter mont_mi
        if df_base['mont_mi'].dtype == 'object':
            df_base['mont_mi'] = df_base['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
        
        # Filtrar apenas as top 5 lotações
        df_base_filtered = df_base[df_base['nome_lotacao'].isin(top_lotacoes)].copy()
        
        # Criar boxplots
        fig = go.Figure()
        
        for lotacao in top_lotacoes:
            df_lot = df_base_filtered[df_base_filtered['nome_lotacao'] == lotacao]
            df_anom_lot = df_anomalies[df_anomalies['nome_lotacao'] == lotacao]
            
            # Adicionar boxplot
            fig.add_trace(go.Box(
                y=df_lot['mont_mi'],
                name=lotacao,
                boxmean='sd',
                marker_color='lightblue'
            ))
            
            # Adicionar pontos de anomalias
            if not df_anom_lot.empty and 'mont_mi' in df_anom_lot.columns:
                # Converter mont_mi das atipicidades se necessário
                if df_anom_lot['mont_mi'].dtype == 'object':
                    df_anom_lot['mont_mi'] = df_anom_lot['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
                
                fig.add_trace(go.Scatter(
                    x=[lotacao] * len(df_anom_lot),
                    y=df_anom_lot['mont_mi'],
                    mode='markers',
                    name=f'{lotacao} - Atipicidades',
                    marker=dict(color='red', size=8, symbol='x'),
                    showlegend=False
                ))
        
        fig.update_layout(
            title="Distribuição de Valores por Lotação (com Atipicidades Marcadas)",
            yaxis_title="Valor (R$)",
            xaxis_title="Lotação",
            height=500,
            template=config.PLOTLY_TEMPLATE,
            showlegend=False
        )
        
    except Exception as e:
        print(f"Erro ao carregar dados base: {e}")
        fig = go.Figure()
        fig.update_layout(title=f"Erro ao carregar dados: {str(e)}", height=500)

    # Preparar dados da tabela
    df_table = df_anomalies.copy()
    
    # Formatar colunas
    if 'data_lancto' in df_table.columns:
        df_table['data_lancto'] = pd.to_datetime(df_table['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
    
    if 'mont_mi' in df_table.columns:
        if df_table['mont_mi'].dtype == 'object':
            df_table['mont_mi'] = df_table['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
        df_table['mont_mi'] = pd.to_numeric(df_table['mont_mi'], errors='coerce')
        df_table['mont_mi'] = df_table['mont_mi'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')
    
    if 'upper_bound' in df_table.columns:
        if df_table['upper_bound'].dtype == 'object':
            df_table['upper_bound'] = df_table['upper_bound'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
        df_table['upper_bound'] = pd.to_numeric(df_table['upper_bound'], errors='coerce')
        df_table['upper_bound'] = df_table['upper_bound'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')

    # Select only columns that exist
    desired_cols = ['id', 'emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'doc_tipo', 'upper_bound']
    available_cols = [col for col in desired_cols if col in df_table.columns]
    table_data = df_table[available_cols].to_dict('records') if available_cols else []

    return fig, table_data, lotacao_options, (selected_lotacao or 'all')

@callback(
    [Output("iqr-boxplots", "figure"),
     Output("iqr-table", "data"),
     Output("iqr-lotacoes-dropdown", "options"),
     Output("iqr-lotacoes-dropdown", "value")],
    [Input("iqr-dummy", "children"),
     Input("iqr-lotacoes-dropdown", "value")]
)
def update_iqr_view(_, selected_lotacao):
    """Atualiza iqr view."""
    return get_iqr_figures(selected_lotacao)
