from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from src.dashboard import data_loader, config

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Análise de Features e Colinearidade", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col(
            dbc.Card([
                dbc.CardHeader("Dicionário das 13 Features"),
                dbc.CardBody([
                    html.Div(id='features-dictionary')
                ])
            ])
        , width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Matriz de Correlação"),
            dcc.Graph(id='feature-correlation-matrix', style={'height': '600px'})
        ], width=12)
    ]),

    dbc.Row([
        dbc.Col([
            html.H4("Variance Inflation Factor (VIF)", className="mt-4"),
            dcc.Graph(id='vif-plot', style={'height': '600px'})
        ], width=6),
        dbc.Col([
            html.H4("Análise Fatorial (Cargas)", className="mt-4"),
            dcc.Graph(id='fa-table', style={'height': '600px'})
        ], width=6)
    ]),
    html.Div(id="dummy-input-features", style={"display": "none"})
], fluid=True)


def get_features_figures():
    df = data_loader.load_data()
    
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados disponíveis", height=600, template=config.PLOTLY_TEMPLATE)
        return None, empty_fig, empty_fig, empty_fig

    # Dicionário das features
    feature_dict = [
        {"Feature": "days_since_last_payment", "Definição": "Dias desde o último pagamento ao mesmo destino.", "Unidade": "dias", "Exemplo": "28"},
        {"Feature": "days_since_penultimate_payment", "Definição": "Dias desde o penúltimo pagamento.", "Unidade": "dias", "Exemplo": "57"},
        {"Feature": "day_of_month_regularity", "Definição": "Distância do dia do mês em relação à média histórica.", "Unidade": "dias", "Exemplo": "2.6"},
        {"Feature": "deviation_from_monthly", "Definição": "Desvio em relação ao ciclo mensal (30 dias).", "Unidade": "dias", "Exemplo": "2"},
        {"Feature": "deviation_from_weekly", "Definição": "Desvio em relação ao ciclo semanal (7 dias).", "Unidade": "dias", "Exemplo": "21"},
        {"Feature": "amount_z_score", "Definição": "Z-score do valor frente à média/DP recente.", "Unidade": "adimensional", "Exemplo": "3.6"},
        {"Feature": "ratio_to_last_amount", "Definição": "Razão entre valor atual e anterior.", "Unidade": "adimensional", "Exemplo": "1.03"},
        {"Feature": "coefficient_of_variation_amount", "Definição": "Coeficiente de variação dos valores recentes.", "Unidade": "adimensional", "Exemplo": "0.02"},
        {"Feature": "is_new_destination", "Definição": "Indicador se é o primeiro pagamento ao destino.", "Unidade": "0/1", "Exemplo": "0"},
        {"Feature": "total_payments_to_dest_so_far", "Definição": "Contador acumulado de pagamentos ao destino.", "Unidade": "contagem", "Exemplo": "5"},
        {"Feature": "doc_manual", "Definição": "Indicador de documento manual (DA, DO, GR).", "Unidade": "0/1", "Exemplo": "0"},
        {"Feature": "doc_auto", "Definição": "Indicador de documento automático (LN, LC, NP).", "Unidade": "0/1", "Exemplo": "1"},
        {"Feature": "log_mont_mi", "Definição": "Log do valor do pagamento (TCN).", "Unidade": "log(R$)", "Exemplo": "7.38"},
    ]

    dict_table = dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in ["Feature", "Definição", "Unidade", "Exemplo"]],
        data=feature_dict,
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'left', 'fontFamily': 'Arial', 'whiteSpace': 'normal', 'height': 'auto'},
        style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'},
        page_size=13
    )

    # Usar apenas as 13 features utilizadas pelo TCN Autoencoder
    allowed_features = [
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

    feature_cols = [f for f in allowed_features if f in df.columns]
    
    if len(feature_cols) < 2:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Insuficientes features para análise", height=600, template=config.PLOTLY_TEMPLATE)
        return dict_table, empty_fig, empty_fig, empty_fig

    # Convert feature columns to numeric (handle Brazilian format with comma as decimal)
    for col in feature_cols:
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

    # Correlation Matrix
    corr = df[feature_cols].corr()
    fig_corr = px.imshow(
        corr, 
        text_auto='.2f', 
        title="Matriz de Correlação (Pearson)", 
        template=config.PLOTLY_TEMPLATE,
        color_continuous_scale='RdBu_r',
        aspect="auto"
    )
    fig_corr.update_layout(height=600)

    # VIF Calculation
    try:
        inv_corr = np.linalg.inv(corr.values)
        vif_values = np.diag(inv_corr)
        vif_df = pd.DataFrame({'Feature': feature_cols, 'VIF': vif_values})
        
        # Ordenar por VIF
        vif_df = vif_df.sort_values('VIF', ascending=True)
        
        # Determinar range do eixo X (fixo)
        max_vif = vif_df['VIF'].max()
        if max_vif <= 20:
            x_range = [0, 20]
        elif max_vif <= 50:
            x_range = [0, 50]
        else:
            x_range = [0, 100]
        
        colors = []
        for v in vif_df['VIF']:
            if v <= 5:
                colors.append(config.COLORS['success'])
            elif v <= 10:
                colors.append(config.COLORS['warning'])
            else:
                colors.append(config.COLORS['danger'])

        fig_vif = go.Figure(go.Bar(
            x=vif_df['VIF'],
            y=vif_df['Feature'],
            orientation='h',
            marker_color=colors
        ))
        
        fig_vif.add_vline(x=5, line_dash="dash", line_color="orange", annotation_text="Threshold 5")
        fig_vif.add_vline(x=10, line_dash="dash", line_color="red", annotation_text="Threshold 10")
        
        fig_vif.update_layout(
            title="VIF - Variance Inflation Factor (Multicolinearidade)",
            xaxis_title="VIF",
            yaxis_title="Feature",
            height=600,  # Altura fixa
            autosize=False,  # Desabilitar redimensionamento automático
            template=config.PLOTLY_TEMPLATE,
            xaxis={'range': x_range, 'fixedrange': True},
            yaxis={'categoryorder': 'total ascending', 'fixedrange': True},  # Fixar eixo Y também
            legend_title_text="Faixas: verde<=5, laranja<=10, vermelho>10"
        )
    except Exception as e:
        fig_vif = go.Figure()
        fig_vif.update_layout(
            title=f"Erro ao calcular VIF: {str(e)[:50]}",
            height=400,
            template=config.PLOTLY_TEMPLATE
        )

    # Factor Analysis
    try:
        from sklearn.decomposition import FactorAnalysis
        from sklearn.preprocessing import StandardScaler

        # Standardize data for FA (though correlation matrix is often used, sklearn FA works on X)
        # But we can also just use the correlation matrix if we had a tool for it. 
        # Sklearn FA expects X.
        X = df[feature_cols].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Calculate Eigenvalues of Correlation Matrix to determine n_components
        eig_vals = np.linalg.eigvalsh(corr)
        eig_vals = eig_vals[::-1] # Sort descending
        n_factors = np.sum(eig_vals > 1)
        if n_factors == 0:
            n_factors = 1 # Fallback

        fa = FactorAnalysis(n_components=n_factors, random_state=42)
        fa.fit(X_scaled)
        
        loadings = fa.components_.T # Shape: (n_features, n_factors)
        
        # Create Table Data
        # Columns: Feature, Factor 1, Factor 2, ...
        # Bold logic: We can't easily bold individual cells in Plotly Table based on value condition without complex cell formatting arrays.
        # But we can try to format the text.
        
        header_values = ['Feature'] + [f'Factor {i+1} (Eig={eig_vals[i]:.2f})' for i in range(n_factors)]
        
        cells_values = [feature_cols]
        
        # Format loadings
        for i in range(n_factors):
            col_loadings = loadings[:, i]
            formatted_col = []
            for val in col_loadings:
                # Bold if eigenvalue > 1? The user said "indicando em negrito aquelas que possuem autovalor acima de 1".
                # All factors shown here have eigenvalue > 1 (by our selection).
                # So maybe bold the HIGH loadings?
                # Or maybe the user meant "Show ALL factors, and bold the columns with Eig > 1"?
                # Given "tabela com a carga... indicando em negrito aquelas que possuem autovalor acima de 1", 
                # and "aquelas" likely refers to "variável" (variable) or "carga" (loading) or "análise" (analysis)?
                # "Variáveis que possuem autovalor" is wrong.
                # "Fatores que possuem autovalor" is correct.
                # If I show ONLY factors with Eig > 1, then they are ALL "bold".
                # I will show ALL factors (up to a limit, say 5 or all if small) and bold the headers of those with Eig > 1?
                # Or maybe I stick to: Show factors with Eig > 1. And bold the *loadings* that are significant (>0.4).
                
                # Let's try to interpret "indicando em negrito aquelas que possuem autovalor acima de 1" as "Bold the factors (columns) that have Eig > 1".
                # So I should run FA with more components (e.g. all) and then bold the columns.
                # But FA with 'all' components is just PCA/Rotation.
                # Let's stick to showing factors with Eig > 1 as that is the standard "Factor Analysis" result.
                # And I will bold the *loadings* > 0.5 to make it readable.
                
                text_val = f"{val:.3f}"
                if abs(val) > 0.5:
                    formatted_col.append(f"<b>{text_val}</b>")
                else:
                    formatted_col.append(text_val)
            cells_values.append(formatted_col)

        fig_fa = go.Figure(data=[go.Table(
            header=dict(
                values=header_values,
                fill_color='paleturquoise',
                align='left',
                font=dict(color='black', size=12, family="Arial", weight='bold') # Bold headers
            ),
            cells=dict(
                values=cells_values,
                fill_color='lavender',
                align='left',
                font=dict(color='black', size=11)
            )
        )])
        
        fig_fa.update_layout(
            title=f"Cargas Fatoriais (Factors w/ Eigenvalue > 1: {n_factors})",
            height=600,
            template=config.PLOTLY_TEMPLATE
        )

    except Exception as e:
        fig_fa = go.Figure()
        fig_fa.update_layout(title=f"Erro na Análise Fatorial: {str(e)}", height=400)

    return dict_table, fig_corr, fig_vif, fig_fa

@callback(
    [Output('features-dictionary', 'children'),
     Output('feature-correlation-matrix', 'figure'),
     Output('vif-plot', 'figure'),
     Output('fa-table', 'figure')],
    [Input('dummy-input-features', 'children')]
)
def update_features_tab(_):
    return get_features_figures()
