from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.dashboard import data_loader, config

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Explicabilidade - Análise SHAP", className="text-primary"), width=12)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            html.H4("Selecione o Modelo:", className="mb-3"),
            dcc.Dropdown(
                id='shap-model-selector',
                options=[
                    {'label': 'Autoencoder', 'value': 'Autoencoder'},
                    {'label': 'TCN Autoencoder', 'value': 'TCN'}
                ],
                value='TCN',
                clearable=False
            )
        ], width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Importância Média das Features (SHAP)"),
                dbc.CardBody(dcc.Graph(id='shap-importance', style={'height': '500px'}))
            ])
        ], width=12),
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Distribuição dos Valores SHAP por Feature"),
                dbc.CardBody(dcc.Graph(id='shap-distribution', style={'height': '500px'}))
            ])
        ], width=12),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("SHAP Summary Plot (Beeswarm)"),
                dbc.CardBody(dcc.Graph(id='shap-summary', style={'height': '600px'}))
            ])
        ], width=12)
    ]),
], fluid=True)


def get_explainability_figures(model_name):
    df = data_loader.get_model_data(model_name)
    
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados disponíveis", height=500)
        return empty_fig, empty_fig, empty_fig
    
    # Identificar colunas SHAP
    shap_cols = [c for c in df.columns if c.startswith('shap_')]
    
    if not shap_cols:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="Valores SHAP não encontrados para este modelo",
            height=500,
            template=config.PLOTLY_TEMPLATE
        )
        return empty_fig, empty_fig, empty_fig
    
    # Convert SHAP columns to numeric (handle Brazilian format with comma as decimal)
    for col in shap_cols:
        if df[col].dtype == 'object':
            # Check if it's Brazilian format
            sample_vals = df[col].dropna().astype(str)
            if len(sample_vals) > 0 and ',' in sample_vals.iloc[0]:
                # Brazilian format: remove dot (thousands) and replace comma (decimal) with dot
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.replace('.', '', regex=False)
                    .str.replace(',', '.', regex=False)
                )
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Remover linhas com todos os SHAP values NaN
    df_shap = df[shap_cols].dropna(how='all')
    
    if df_shap.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="Nenhum valor SHAP válido encontrado",
            height=500,
            template=config.PLOTLY_TEMPLATE
        )
        return empty_fig, empty_fig, empty_fig
    
    # 1. Gráfico de Importância Média (Mean Absolute SHAP)
    mean_shap = df_shap.abs().mean().sort_values(ascending=True)
    
    # Remover prefixo 'shap_' dos nomes
    feature_names = [name.replace('shap_', '') for name in mean_shap.index]
    
    fig_importance = go.Figure(go.Bar(
        x=mean_shap.values,
        y=feature_names,
        orientation='h',
        marker_color='steelblue'
    ))
    
    fig_importance.update_layout(
        title=f"Importância Média das Features - {model_name}",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="Feature",
        height=500,
        template=config.PLOTLY_TEMPLATE,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    # 2. Gráfico de Distribuição (Violin Plot das top 10 features)
    top_features = mean_shap.tail(10).index.tolist()
    
    fig_distribution = go.Figure()
    
    for feat in top_features:
        feat_name = feat.replace('shap_', '')
        values = df_shap[feat].dropna()
        
        if len(values) > 0:
            fig_distribution.add_trace(go.Violin(
                y=values,
                name=feat_name,
                box_visible=True,
                meanline_visible=True
            ))
    
    fig_distribution.update_layout(
        title=f"Distribuição dos Valores SHAP (Top 10 Features) - {model_name}",
        yaxis_title="SHAP Value",
        xaxis_title="Feature",
        height=500,
        template=config.PLOTLY_TEMPLATE,
        showlegend=False
    )
    
    # 3. Summary Plot (Beeswarm-style)
    summary_df_rows = []
    top_features_ordered = mean_shap.index.tolist()
    # Sample to keep performance reasonable
    sample_df = df.copy()
    if len(sample_df) > 5000:
        sample_df = sample_df.sample(5000, random_state=42)

    for shap_col in top_features:
        base_feat = shap_col.replace('shap_', '')
        shap_vals = sample_df[shap_col]
        color_vals = sample_df[base_feat] if base_feat in sample_df.columns else shap_vals
        summary_df_rows.append(pd.DataFrame({
            'feature': base_feat,
            'shap': shap_vals,
            'value': color_vals
        }))

    summary_df = pd.concat(summary_df_rows) if summary_df_rows else pd.DataFrame(columns=['feature', 'shap', 'value'])

    fig_summary = go.Figure()
    if not summary_df.empty:
        # Order features by mean absolute shap
        summary_df['feature'] = pd.Categorical(summary_df['feature'], categories=[f.replace('shap_', '') for f in top_features_ordered], ordered=True)
        fig_summary = px.strip(
            summary_df,
            x='shap',
            y='feature',
            color='value',
            template=config.PLOTLY_TEMPLATE,
            title="SHAP Summary (Beeswarm)",
            labels={'shap': 'Valor SHAP', 'feature': 'Feature', 'value': 'Valor da Feature'}
        )
        fig_summary.update_traces(jitter=0.3, marker_size=6, opacity=0.6)
        fig_summary.update_layout(height=600)
    else:
        fig_summary.update_layout(title="Sem dados SHAP para summary plot", height=600, template=config.PLOTLY_TEMPLATE)

    return fig_importance, fig_distribution, fig_summary

@callback(
    [Output('shap-importance', 'figure'),
     Output('shap-distribution', 'figure'),
     Output('shap-summary', 'figure')],
    [Input('shap-model-selector', 'value')]
)
def update_shap_analysis(model_name):
    return get_explainability_figures(model_name)
