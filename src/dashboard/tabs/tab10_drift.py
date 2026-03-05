from dash import dcc, html, callback, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from src.dashboard import data_loader, config
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Monitoramento de Drift (Autoencoder)", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            html.H4("Distribuição de Frequência: log_mont_mi (Treino vs Validação vs Score)", className="mt-4"),
            dcc.Graph(id='drift-log-dist', style={'height': '600px'})
        ], width=12)
    ]),

    dbc.Row([
        dbc.Col([
            html.H4("Gráfico A: P50/P90/P99 (log_mont_mi) e PSI", className="mt-4"),
            dcc.Graph(id='drift-metrics-a', style={'height': '600px'})
        ], width=12)
    ]),

    dbc.Row([
        dbc.Col([
            html.H4("Gráfico B: Erro Médio AE e P90 do Erro AE", className="mt-4"),
            dcc.Graph(id='drift-metrics-b', style={'height': '600px'})
        ], width=12)
    ]),
    html.Div(id="dummy-input-drift-v2", style={"display": "none"})
], fluid=True)


def compute_psi(base: pd.Series, target: pd.Series, buckets: int = 10) -> float:
    """Calcula PSI entre distribuições base e alvo usando buckets iguais.
    Retorna np.nan se base ou target estiver vazio."""
    base = base.dropna()
    target = target.dropna()
    if base.empty or target.empty:
        return np.nan
    # Buckets base
    quantiles = np.linspace(0, 1, buckets + 1)
    cuts = base.quantile(quantiles).values
    # Garantir limites estritamente crescentes
    cuts = pd.Series(cuts).drop_duplicates().values
    if len(cuts) <= 2:
        return np.nan
    base_bins = pd.cut(base, bins=cuts, include_lowest=True)
    tgt_bins = pd.cut(target, bins=cuts, include_lowest=True)
    base_pct = base_bins.value_counts(normalize=True).sort_index()
    tgt_pct = tgt_bins.value_counts(normalize=True).sort_index()
    # Alinha índices
    all_idx = base_pct.index.union(tgt_pct.index)
    base_pct = base_pct.reindex(all_idx, fill_value=0.0001)
    tgt_pct = tgt_pct.reindex(all_idx, fill_value=0.0001)
    psi = np.sum((tgt_pct - base_pct) * np.log(tgt_pct / base_pct))
    return float(psi)


def get_drift_figures():
    df = data_loader.load_drift_data()
    
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados disponíveis (Base Pagamentos)", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        empty_metrics_a = go.Figure(); empty_metrics_a.update_layout(title="Sem métricas A", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        empty_metrics_b = go.Figure(); empty_metrics_b.update_layout(title="Sem métricas B", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        return empty_fig, empty_metrics_a, empty_metrics_b

    feature = 'log_mont_mi'
    
    if feature not in df.columns or config.DATE_COL not in df.columns:
        empty_fig = go.Figure()
        empty_fig.update_layout(title=f"Feature {feature} não encontrada", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        return empty_fig

    # Importar datas do autoencoder config (centralizado em src.config)
    try:
        from src.config import AUTOENCODER_CFG
        train_start = pd.to_datetime(AUTOENCODER_CFG.train_start_date, dayfirst=True)
        train_end = pd.to_datetime(AUTOENCODER_CFG.train_end_date, dayfirst=True)
        score_start = pd.to_datetime(AUTOENCODER_CFG.score_start_date, dayfirst=True)
        score_end = pd.to_datetime(AUTOENCODER_CFG.score_end_date, dayfirst=True)
        val_ratio = AUTOENCODER_CFG.val_split_ratio

        # Calcular data de início da validação (split temporal)
        total_train_days = (train_end - train_start).days
        train_days = int(total_train_days * (1 - val_ratio))
        val_start = train_start + pd.Timedelta(days=train_days)

    except Exception as e:
        print(f"Erro ao importar config do AE (src.config): {e}")
        # Fallback
        mid_point = df[config.DATE_COL].quantile(0.5)
        train_start = df[config.DATE_COL].min()
        train_end = mid_point
        val_start = mid_point 
        score_start = mid_point
        score_end = df[config.DATE_COL].max()

    # Filtrar DataFrames
    # Train: [train_start, val_start)
    # Val: [val_start, train_end]
    # Score: [score_start, score_end]
    
    df_train = df[(df[config.DATE_COL] >= train_start) & (df[config.DATE_COL] < val_start)]
    df_val = df[(df[config.DATE_COL] >= val_start) & (df[config.DATE_COL] <= train_end)]
    df_score = df[(df[config.DATE_COL] >= score_start) & (df[config.DATE_COL] <= score_end)]
    
    # Criar Distplot (Histograma + KDE)
    hist_data = []
    group_labels = []
    colors = []
    
    if not df_train.empty:
        hist_data.append(df_train[feature].dropna())
        group_labels.append('Treino')
        colors.append('#00A8E8') # Primary Blue
        
    if not df_val.empty:
        hist_data.append(df_val[feature].dropna())
        group_labels.append('Validação')
        colors.append('#00CC66') # Success Green
        
    if not df_score.empty:
        hist_data.append(df_score[feature].dropna())
        group_labels.append('Score (Produção)')
        colors.append('#F25F5C') # Secondary Red/Orange

    if not hist_data:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Sem dados nos períodos definidos", height=600, autosize=False, template=config.PLOTLY_TEMPLATE)
        return empty_fig

    # Create distplot with custom bin_size
    fig = ff.create_distplot(hist_data, group_labels, show_hist=False, show_rug=False, colors=colors)
    
    fig.update_layout(
        title=f"Comparação de Distribuição de Frequência: {feature}",
        xaxis_title=feature,
        yaxis_title="Densidade",
        template=config.PLOTLY_TEMPLATE,
        height=600,
        autosize=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    # Métricas temporais: p50/p90/p99 log_mont_mi, erro médio AE, PSI mensal
    metrics_fig_a = go.Figure(); metrics_fig_b = go.Figure()
    try:
        df_base = df[[config.DATE_COL, feature]].dropna().copy()
        df_base.set_index(config.DATE_COL, inplace=True)
        freq = 'M'
        p50 = df_base[feature].resample(freq).quantile(0.5)
        p90 = df_base[feature].resample(freq).quantile(0.9)
        p99 = df_base[feature].resample(freq).quantile(0.99)

        # Erro médio do AE por período
        ae_df = data_loader.get_model_data('Autoencoder')
        ae_mean = pd.Series(dtype=float)
        if not ae_df.empty and 'reconstruction_error' in ae_df.columns and config.DATE_COL in ae_df.columns:
            ae_df = ae_df.copy()
            ae_df[config.DATE_COL] = pd.to_datetime(ae_df[config.DATE_COL], dayfirst=True, errors='coerce')
            ae_df = ae_df.dropna(subset=[config.DATE_COL, 'reconstruction_error'])
            
            # Convert reconstruction_error to numeric (handle Brazilian format)
            if ae_df['reconstruction_error'].dtype == 'object':
                sample_vals = ae_df['reconstruction_error'].dropna().astype(str)
                if len(sample_vals) > 0 and ',' in sample_vals.iloc[0]:
                    ae_df['reconstruction_error'] = (
                        ae_df['reconstruction_error'].astype(str)
                        .str.replace('.', '', regex=False)
                        .str.replace(',', '.', regex=False)
                    )
                ae_df['reconstruction_error'] = pd.to_numeric(ae_df['reconstruction_error'], errors='coerce')
            else:
                ae_df['reconstruction_error'] = pd.to_numeric(ae_df['reconstruction_error'], errors='coerce')
            
            ae_df = ae_df.set_index(config.DATE_COL)
            ae_mean = ae_df['reconstruction_error'].resample(freq).mean()

        # PSI mensal: baseline = treino (train_start a val_start)
        base_series = df_train.set_index(config.DATE_COL)[feature].dropna()
        psi_series = pd.Series(dtype=float)
        if not base_series.empty:
            grouped = df_base[feature].resample(freq)
            psi_vals = {}
            for period, series in grouped:
                if series.empty:
                    continue
                psi_val = compute_psi(base_series, series)
                psi_vals[period] = psi_val
            if psi_vals:
                psi_series = pd.Series(psi_vals)

        # Gráfico A: P50/P90/P99 com PSI (eixo secundário) + linha PSI=0.25
        metrics_fig_a = make_subplots(specs=[[{"secondary_y": True}]])
        metrics_fig_a.add_trace(go.Scatter(x=p50.index, y=p50, mode='lines+markers', name='P50 log_mont_mi', line=dict(color=config.COLORS['primary'])), secondary_y=False)
        metrics_fig_a.add_trace(go.Scatter(x=p90.index, y=p90, mode='lines+markers', name='P90 log_mont_mi', line=dict(color=config.COLORS['info'])), secondary_y=False)
        metrics_fig_a.add_trace(go.Scatter(x=p99.index, y=p99, mode='lines+markers', name='P99 log_mont_mi', line=dict(color=config.COLORS['danger'])), secondary_y=False)

        if not psi_series.empty:
            metrics_fig_a.add_trace(go.Scatter(x=psi_series.index, y=psi_series, mode='lines+markers', name='PSI (log_mont_mi)', line=dict(color=config.COLORS['warning'], dash='dash')), secondary_y=True)
            # Linha de referência PSI=0.25
            if len(psi_series.index) > 0:
                metrics_fig_a.add_trace(go.Scatter(
                    x=psi_series.index,
                    y=[0.25] * len(psi_series.index),
                    mode='lines',
                    name='Limite PSI 0.25',
                    line=dict(color='#000000', dash='dot')
                ), secondary_y=True)

        metrics_fig_a.update_layout(
            title="P50/P90/P99 (log_mont_mi) e PSI (mensal)",
            template=config.PLOTLY_TEMPLATE,
            height=600,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        metrics_fig_a.update_yaxes(title_text="log_mont_mi", secondary_y=False)
        metrics_fig_a.update_yaxes(title_text="PSI", secondary_y=True)

        # Gráfico B: Erro médio AE + P90 do erro AE
        metrics_fig_b = go.Figure()
        if not ae_mean.empty:
            metrics_fig_b.add_trace(go.Scatter(x=ae_mean.index, y=ae_mean, mode='lines+markers', name='Erro Médio AE', line=dict(color=config.COLORS['secondary'])))
        if not ae_df.empty:
            ae_p90 = ae_df['reconstruction_error'].resample(freq).quantile(0.9)
            metrics_fig_b.add_trace(go.Scatter(x=ae_p90.index, y=ae_p90, mode='lines+markers', name='P90 Erro AE', line=dict(color=config.COLORS['danger'])))
        metrics_fig_b.update_layout(
            title="Erro Médio AE e P90 do Erro AE (mensal)",
            template=config.PLOTLY_TEMPLATE,
            height=600,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title="Erro de Reconstrução"
        )
    except Exception as e:
        metrics_fig_a = go.Figure(); metrics_fig_a.update_layout(title=f"Erro ao calcular métricas A: {e}", height=600, template=config.PLOTLY_TEMPLATE)
        metrics_fig_b = go.Figure(); metrics_fig_b.update_layout(title=f"Erro ao calcular métricas B: {e}", height=600, template=config.PLOTLY_TEMPLATE)

    return fig, metrics_fig_a, metrics_fig_b

@callback(
    [Output('drift-log-dist', 'figure'),
     Output('drift-metrics-a', 'figure'),
     Output('drift-metrics-b', 'figure')],
    [Input('dummy-input-drift-v2', 'children')]
)
def update_drift_tab(_):
    return get_drift_figures()
