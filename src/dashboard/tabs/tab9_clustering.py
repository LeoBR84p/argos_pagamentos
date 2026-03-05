from dash import dcc, html, callback, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from src.dashboard import data_loader, config

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Agrupamento de Anomalias (Clustering)", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.Label("Algoritmo:"),
            dcc.Dropdown(
                id='cluster-algo',
                options=[{'label': 'K-Means', 'value': 'KMeans'}, {'label': 'DBSCAN', 'value': 'DBSCAN'}],
                value='KMeans',
                clearable=False,
                style={'color': 'black'}
            ),
            html.Br(),
            html.Label("Número de Clusters (K) / Epsilon:"),
            dcc.Input(id='cluster-param', type='number', value=3, style={'color': 'black'}),
            html.Br(),
            html.Br(),
            dbc.Button("Executar Clustering", id='run-clustering', color="success", className="me-1")
        ], width=4)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dcc.Graph(id='cluster-plot', style={'height': '600px'})
        ], width=8),
        dbc.Col([
            html.H4("Perfil dos Clusters"),
            html.Div(id='cluster-profile')
        ], width=4)
    ]),
    
    dbc.Row([
        dbc.Col([
            html.H4("Anomalias por Cluster", className="mt-4 mb-3"),
            dash_table.DataTable(
                id='cluster-anomalies-table',
                columns=[
                    {"name": "Cluster", "id": "Cluster"},
                    {"name": "Empresa", "id": "emp"},
                    {"name": "Documento", "id": "no_doc"},
                    {"name": "Lotação", "id": "nome_lotacao"},
                    {"name": "Data", "id": "data_lancto"},
                    {"name": "Valor", "id": "mont_mi"},
                    {"name": "Tipo Doc", "id": "doc_tipo"},
                    {"name": "Modelo", "id": "detected_by"},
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
    ])
], fluid=True)


def get_clustering_figures(algo, param):
    df = data_loader.load_data()
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados disponíveis", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        return empty_fig, "Sem dados.", []

    # Filter only anomalies for clustering? Or all?
    # Usually we want to cluster anomalies to find patterns.
    # Let's try to filter by anomaly label if possible, else use all.
    if config.ANOMALY_LABEL_COL in df.columns:
        # Assuming 1 or 'ANOMALIA'
        if df[config.ANOMALY_LABEL_COL].dtype == 'object':
             df_cluster = df[df[config.ANOMALY_LABEL_COL] == 'ANOMALIA'].copy()
        else:
             df_cluster = df[df[config.ANOMALY_LABEL_COL] == 1].copy()
        
        if len(df_cluster) < 10: # Fallback if too few anomalies
            df_cluster = df.copy()
    else:
        df_cluster = df.copy()

    # Usar somente as 13 features do modelo (consistência com abas de features/PCA)
    feature_cols = [
        'days_since_last_payment',
        'days_since_penultimate_payment',
        'day_of_month_regularity',
        'deviation_from_monthly',
        'deviation_from_weekly',
        'amount_z_score',
        'ratio_to_last_amount',
        'coefficient_of_variation_amount',
        'is_new_destination',
        'total_payments_to_dest_so_far',
        'doc_manual',
        'doc_auto',
        'log_mont_mi'
    ]
    feature_cols = [c for c in feature_cols if c in df_cluster.columns]
    
    if len(feature_cols) < 2:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Features insuficientes", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        return empty_fig, "Features insuficientes.", []

    X = df_cluster[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    labels = []
    if algo == 'KMeans':
        k = int(param) if param else 3
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
    elif algo == 'DBSCAN':
        eps = float(param) if param else 0.5
        dbscan = DBSCAN(eps=eps)
        labels = dbscan.fit_predict(X_scaled)

    df_cluster['Cluster'] = labels.astype(str)

    # Visualize with PCA
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    fig = px.scatter(
        x=components[:, 0], y=components[:, 1],
        color=df_cluster['Cluster'],
        title=f"Clusters ({algo}) visualizados via PCA",
        template=config.PLOTLY_TEMPLATE,
        hover_data=[df_cluster['id']] if 'id' in df_cluster.columns else None
    )
    fig.update_layout(height=600, autosize=False)

    # Cluster Profile (Mean values)
    profile = df_cluster.groupby('Cluster')[feature_cols].mean().reset_index()
    
    # Create a simple table or text summary
    profile_html = dbc.Table.from_dataframe(profile.round(2), striped=True, bordered=True, hover=True, responsive=True)

    # Prepare anomalies table data
    table_df = df_cluster.copy()
    
    # Ordenar por cluster
    table_df = table_df.sort_values('Cluster')
    
    # Formatar colunas
    if 'data_lancto' in table_df.columns:
        table_df['data_lancto'] = pd.to_datetime(table_df['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
    
    if 'mont_mi' in table_df.columns:
        if table_df['mont_mi'].dtype == 'object':
            table_df['mont_mi'] = table_df['mont_mi'].astype(str).str.replace('.', '', regex=False).str.replace(',', '.', regex=False).astype(float)
        table_df['mont_mi'] = pd.to_numeric(table_df['mont_mi'], errors='coerce')
        table_df['mont_mi'] = table_df['mont_mi'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')
    
    # Selecionar colunas para a tabela
    table_cols = ['Cluster', 'emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'doc_tipo', 'detected_by']
    available_cols = [col for col in table_cols if col in table_df.columns]
    
    table_data = table_df[available_cols].to_dict('records')

    return fig, profile_html, table_data

@callback(
    [Output('cluster-plot', 'figure'),
     Output('cluster-profile', 'children'),
     Output('cluster-anomalies-table', 'data')],
    [Input('run-clustering', 'n_clicks')],
    [State('cluster-algo', 'value'),
     State('cluster-param', 'value')]
)
def update_clustering(n_clicks, algo, param):
    return get_clustering_figures(algo, param)
