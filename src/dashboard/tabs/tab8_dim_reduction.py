from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from src.dashboard import data_loader, config

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Redução de Dimensionalidade (PCA & t-SNE)", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Button("Executar Análise", id='run-dim-red', color="primary", className="mb-4")
        ], width=12)
    ]),

    dbc.Row([
        dbc.Col([
            html.H4("PCA (Amostras)"),
            dcc.Graph(id='pca-plot', style={'height': '500px'})
        ], width=8),
        dbc.Col([
            html.H4("Scree Plot / Variância Explicada"),
            dcc.Graph(id='pca-variance-plot', style={'height': '500px'})
        ], width=4)
    ]),

    dbc.Row([
        dbc.Col([
            html.H4("Loadings dos Componentes (PCA)"),
            dcc.Graph(id='pca-loadings-table', style={'height': '500px'})
        ], width=12)
    ]),
    
    html.Hr(),
    
    dbc.Row([
        dbc.Col([
            html.H4("t-SNE (Variáveis)"),
            dcc.Graph(id='tsne-plot', style={'height': '600px'})
        ], width=8),
        dbc.Col([
            html.H4("Agrupamento de Variáveis"),
            dcc.Graph(id='tsne-table', style={'height': '600px'})
        ], width=4)
    ])
], fluid=True)


def get_dim_reduction_figures():
    df = data_loader.load_data()
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados disponíveis", height=500, template=config.PLOTLY_TEMPLATE)
        return empty_fig, empty_fig, empty_fig, empty_fig, empty_fig

    # Selecionar apenas as 13 features usadas pelo modelo (consistência com aba de features)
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
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    if len(feature_cols) < 2:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Insuficientes features para análise", height=500, template=config.PLOTLY_TEMPLATE)
        return empty_fig, empty_fig, empty_fig, empty_fig, empty_fig

    # Convert feature columns to numeric (handle Brazilian format)
    for col in feature_cols:
        if df[col].dtype == 'object':
            sample_vals = df[col].dropna().astype(str)
            if len(sample_vals) > 0 and ',' in sample_vals.iloc[0]:
                df[col] = (
                    df[col].astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                )
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Prepare data
    X = df[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Determinar número de fatores com base nos autovalores > 1 (análise fatorial)
    corr = np.corrcoef(X_scaled, rowvar=False)
    eig_vals = np.linalg.eigvalsh(corr)[::-1]
    n_factors = int(np.sum(eig_vals > 1))
    if n_factors < 1:
        n_factors = 1
    n_factors = min(n_factors, len(feature_cols))

    # --- PCA (Samples) ---
    pca = PCA(n_components=n_factors)
    components_pca = pca.fit_transform(X_scaled)
    
    # Color by score or anomaly
    color_col = config.SCORE_COL if config.SCORE_COL in df.columns else None
    
    fig_pca = px.scatter(
        x=components_pca[:, 0], y=components_pca[:, 1],
        color=df[color_col] if color_col else None,
        title="PCA: PC1 vs PC2 (Amostras)",
        labels={'x': 'PC1', 'y': 'PC2'},
        template=config.PLOTLY_TEMPLATE,
        hover_data=[df['id']] if 'id' in df.columns else None
    )
    fig_pca.update_layout(height=500, autosize=False)
    
    # Variance Plot
    explained_variance = pca.explained_variance_ratio_
    cumulative = explained_variance.cumsum()
    fig_var = go.Figure()
    fig_var.add_bar(x=[f'PC{i+1}' for i in range(len(explained_variance))], y=explained_variance, name='Variância Individual', marker_color=config.COLORS['primary'])
    fig_var.add_scatter(x=[f'PC{i+1}' for i in range(len(explained_variance))], y=cumulative, name='Variância Acumulada', mode='lines+markers', line=dict(color=config.COLORS['secondary']))
    fig_var.update_layout(title=f"Scree Plot - Variância Explicada ({len(explained_variance)} componentes)", template=config.PLOTLY_TEMPLATE, height=500, autosize=False, yaxis_title="Proporção da Variância")

    # --- t-SNE (Variables) ---
    # Transpose X to get variables as rows
    X_vars = X_scaled.T # Shape: (n_features, n_samples)
    
    # t-SNE on variables
    tsne = TSNE(n_components=2, perplexity=min(30, len(feature_cols)-1), max_iter=1000, random_state=42)
    components_tsne = tsne.fit_transform(X_vars)
    
    # Clustering on t-SNE results (Variables)
    from sklearn.cluster import KMeans
    # Determine k (heuristic: sqrt(n_features) or fixed small number like 4-5)
    n_clusters = max(2, int(np.sqrt(len(feature_cols))))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(components_tsne)
    
    # Create DataFrame for Plot and Table
    tsne_df = pd.DataFrame({
        'Feature': feature_cols,
        'TSNE1': components_tsne[:, 0],
        'TSNE2': components_tsne[:, 1],
        'Cluster': clusters.astype(str) # Convert to string for discrete color
    })
    
    # Sort by Cluster for the table
    tsne_df['Cluster_Int'] = tsne_df['Cluster'].astype(int)
    tsne_df = tsne_df.sort_values('Cluster_Int')
    
    fig_tsne = px.scatter(
        tsne_df,
        x='TSNE1', y='TSNE2',
        color='Cluster',
        # text='Feature', # Removed as requested
        title="t-SNE (Variáveis)",
        template=config.PLOTLY_TEMPLATE,
        hover_data=['Feature'] # Show feature name on hover
    )
    # fig_tsne.update_traces(textposition='top center') # Removed
    fig_tsne.update_layout(height=600, autosize=False)
    
    # Table: Variable Name, Cluster Number, Color
    fig_table = go.Figure(data=[go.Table(
        header=dict(values=['Variável', 'Cluster'],
                    fill_color='paleturquoise',
                    align='left'),
        cells=dict(values=[tsne_df['Feature'], tsne_df['Cluster']],
                   fill_color='lavender',
                   align='left'))
    ])
    fig_table.update_layout(title="Agrupamento de Variáveis", height=600, autosize=False)

    # PCA loadings table
    loadings = pca.components_.T  # features x components
    comp_labels = [f'PC{i+1}' for i in range(loadings.shape[1])]
    top_components = min(loadings.shape[1], 5)
    loadings_df = pd.DataFrame(loadings[:, :top_components], columns=comp_labels[:top_components], index=feature_cols)
    loadings_df = loadings_df.round(3).reset_index().rename(columns={'index': 'Feature'})
    fig_loadings = go.Figure(data=[go.Table(
        header=dict(values=loadings_df.columns, fill_color='paleturquoise', align='left'),
        cells=dict(values=[loadings_df[col] for col in loadings_df.columns], fill_color='lavender', align='left')
    )])
    fig_loadings.update_layout(title="Loadings dos Componentes (PCA)", height=500, autosize=False, template=config.PLOTLY_TEMPLATE)

    return fig_pca, fig_var, fig_tsne, fig_table, fig_loadings

@callback(
    [Output('pca-plot', 'figure'),
     Output('pca-variance-plot', 'figure'),
     Output('tsne-plot', 'figure'),
     Output('tsne-table', 'figure'),
     Output('pca-loadings-table', 'figure')],
    [Input('run-dim-red', 'n_clicks')]
)
def update_dim_reduction(n_clicks):
    return get_dim_reduction_figures()
