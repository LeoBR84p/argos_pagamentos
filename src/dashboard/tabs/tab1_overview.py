from dash import dcc, html, callback, Input, Output, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.dashboard import data_loader, config

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Visão Geral e Resumo Executivo", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col(
            dbc.Alert(
                [
                    html.Strong("Como interpretar rapidamente:"),
                    html.Ul([
                        html.Li("Benford: chi-quadrado baixo indica aderência; alerta quando alto."),
                        html.Li("Consenso: mais modelos = maior confiança; filtre por consenso mínimo."),
                        html.Li("Série temporal: eventos com ≥3 modelos marcados em laranja."),
                    ], className="mb-0")
                ],
                color="info", className="mb-3", style={"fontSize": "13px"}
            ), width=12
        )
    ]),
    
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Total de Registros", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="total-records", style={"fontSize": "16px", "fontWeight": "bold", "color": "#00A8E8", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Total de Registros Atípicos", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="total-anomalies", style={"fontSize": "16px", "fontWeight": "bold", "color": "#F25F5C", "margin": "0.5rem 0"}),
                html.Div(id="total-anomalies-pct", style={"fontSize": "12px", "color": "#666", "margin": "0.25rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=3),
         dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Valor Total (R$)", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="total-value", style={"fontSize": "16px", "fontWeight": "bold", "color": "#00CC66", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=3),
         dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Valor Atípico (R$)", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="anomalous-value", style={"fontSize": "16px", "fontWeight": "bold", "color": "#E67E22", "margin": "0.5rem 0"}),
                html.Div(id="anomalous-value-pct", style={"fontSize": "12px", "color": "#666", "margin": "0.25rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=3),
    ], className="mb-3"),

    dbc.Row([
        dbc.Col([
            dbc.Checklist(
                id="hide-sarima-checkbox",
                options=[{"label": " Ocultar SARIMA", "value": "hide"}],
                value=[],
                inline=True,
                style={"fontSize": "13px", "marginLeft": "1rem"}
            )
        ], width=12)
    ], className="mb-3"),

    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Registros Normais", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="normal-records", style={"fontSize": "16px", "fontWeight": "bold", "color": "#00CC66", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Detectado por 5 Modelos", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="consensus-5", style={"fontSize": "16px", "fontWeight": "bold", "color": "#343A40", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Detectado por 4 Modelos", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="consensus-4", style={"fontSize": "16px", "fontWeight": "bold", "color": "#343A40", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Detectado por 3 Modelos", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="consensus-3", style={"fontSize": "16px", "fontWeight": "bold", "color": "#343A40", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Detectado por 2 Modelos", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="consensus-2", style={"fontSize": "16px", "fontWeight": "bold", "color": "#343A40", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.P("Detectado por 1 Modelo", style={"fontSize": "14px", "fontWeight": "600", "margin": "0"}),
                html.Div(id="consensus-1", style={"fontSize": "16px", "fontWeight": "bold", "color": "#343A40", "margin": "0.5rem 0"})
            ])
        ], color="light", inverse=False, style={"border": "1px solid #ddd"}), width=2),
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dcc.Graph(id='anomalies-by-model', style={'height': '400px'})
        ], width=6),
        dbc.Col([
            dbc.Row([
                dbc.Col([
                    dcc.Dropdown(
                        id='anomaly-agg',
                        options=[
                            {"label": "Diário", "value": "D"},
                            {"label": "Semanal", "value": "W"},
                            {"label": "Mensal", "value": "M"},
                        ],
                        value="D",
                        clearable=False,
                        style={"marginBottom": "0.5rem"}
                    )
                ], width=12)
            ]),
            dcc.Graph(id='anomalies-over-time', style={'height': '360px'})
        ], width=6)
    ]),

    dbc.Row([
        dbc.Col(dcc.Graph(id='benford-first-digit', style={'height': '320px'}), width=4),
        dbc.Col(dcc.Graph(id='benford-first-two-digits', style={'height': '320px'}), width=4),
        dbc.Col(dcc.Graph(id='benford-second-digit', style={'height': '320px'}), width=4),
    ], className="mt-4"),
    
    dbc.Row([
        dbc.Col([
            html.H4("Registros Atípicos com Consenso (>=3 Modelos)", className="mt-4 mb-3"),
            dash_table.DataTable(
                id='consensus-table',
                columns=[
                    {"name": "Empresa", "id": "emp"},
                    {"name": "Documento", "id": "no_doc"},
                    {"name": "Lotação", "id": "nome_lotacao"},
                    {"name": "Data", "id": "data_lancto"},
                    {"name": "Valor", "id": "mont_mi"},
                    {"name": "Tipo Doc", "id": "doc_tipo"},
                    {"name": "Modelos", "id": "detected_by"},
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
    html.Div(id="dummy-input", style={"display": "none"})
], fluid=True)


def get_overview_figures(agg_freq: str = "D", hide_sarima: bool = False):
    # Load Base Data for Total Records and Total Value
    """Obtem overview figures."""
    df_base = data_loader.load_base_data()
    
    if df_base.empty:
        total_records = 0
        total_val = 0
    else:
        total_records = len(df_base)
        total_val = df_base['mont_mi'].sum()

    # Load Ensemble Data for Anomalies
    df_ensemble = data_loader.load_data()
    
    # Filter out SARIMA if checkbox is checked
    if hide_sarima and not df_ensemble.empty and 'detected_by' in df_ensemble.columns:
        # Remove "SARIMA" from detected_by field
        df_ensemble['detected_by'] = df_ensemble['detected_by'].astype(str).str.replace('SARIMA', '', case=False, regex=False)
        # Clean up extra commas and spaces
        df_ensemble['detected_by'] = df_ensemble['detected_by'].str.replace(r',\s*,', ',', regex=True)
        df_ensemble['detected_by'] = df_ensemble['detected_by'].str.replace(r'^,|,$', '', regex=True)
        df_ensemble['detected_by'] = df_ensemble['detected_by'].str.strip()
        # Remove records where detected_by becomes empty (only SARIMA detected them)
        df_ensemble = df_ensemble[df_ensemble['detected_by'].str.len() > 0].copy()
    
    consensus_counts = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0}
    normal_records = 0
    table_data = []

    if df_ensemble.empty:
        total_anomalies = 0
        anom_val = 0
        anomalies = pd.DataFrame()
    else:
        # Recalculate model_count BEFORE using the data
        if 'detected_by' in df_ensemble.columns:
            def count_models(x):
                """Executa count models."""
                if pd.isna(x) or not str(x).strip(): return 0
                return len([m.strip() for m in str(x).split(',') if m.strip()])
            df_ensemble['model_count'] = df_ensemble['detected_by'].apply(count_models)
        
        total_anomalies = len(df_ensemble)
        anom_val = df_ensemble[config.VALUE_COL].sum()
        anomalies = df_ensemble
        
        # Calculate normal records
        normal_records = total_records - total_anomalies
        
        # Calculate Consensus Counts and Table Data
        if 'model_count' in df_ensemble.columns:
            counts = df_ensemble['model_count'].value_counts()
            for k, v in counts.items():
                k_int = int(k)  # Ensure key is integer
                if k_int in consensus_counts:
                    consensus_counts[k_int] = int(v)
            
            # Prepare Table Data (Consensus >= 3)
            consensus_df = df_ensemble[df_ensemble['model_count'] >= 3].copy()
            
            if not consensus_df.empty:
                # Sort by: 1) model_count (desc), 2) error columns (desc), 3) mont_mi (desc)
                sort_cols = ['model_count']
                sort_ascending = [False]
                
                # Check for error columns
                error_cols = ['reconstruction_error', 'error', 'score', 'anomaly_score', 'z_score']
                error_col_found = None
                for col in error_cols:
                    if col in consensus_df.columns:
                        error_col_found = col
                        break
                
                if error_col_found:
                    sort_cols.append(error_col_found)
                    sort_ascending.append(False)
                
                if 'mont_mi' in consensus_df.columns:
                    sort_cols.append('mont_mi')
                    sort_ascending.append(False)
                
                consensus_df = consensus_df.sort_values(by=sort_cols, ascending=sort_ascending)
                
                # Format Date and Value for Table
                if 'data_lancto' in consensus_df.columns:
                     consensus_df['data_lancto'] = pd.to_datetime(consensus_df['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
                
                if 'mont_mi' in consensus_df.columns:
                     consensus_df['mont_mi'] = pd.to_numeric(consensus_df['mont_mi'], errors='coerce')
                     consensus_df['mont_mi'] = consensus_df['mont_mi'].apply(lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.') if pd.notna(x) else 'N/A')

                # Select only columns that exist
                desired_cols = ['emp', 'no_doc', 'nome_lotacao', 'data_lancto', 'mont_mi', 'doc_tipo', 'detected_by']
                available_cols = [col for col in desired_cols if col in consensus_df.columns]
                table_data = consensus_df[available_cols].to_dict('records') if available_cols else []

    def format_currency_millions(val):
        """Formata currency millions."""
        val_mi = val / 1_000_000
        return f"R$ {val_mi:,.2f} Mi".replace(",", "X").replace(".", ",").replace("X", ".")

    # Graph 1: Anomalies by Model (From individual files)
    model_counts = {}
    for model_name, model_key in config.MODELS.items():
        if model_key == 'ensemble': continue
        df_model = data_loader.get_model_data(model_name)
        if not df_model.empty:
            model_counts[model_name] = len(df_model)
    
    if model_counts:
        df_counts = pd.DataFrame(list(model_counts.items()), columns=['Model', 'Count'])
        fig_models = px.bar(df_counts, x='Model', y='Count', title="Registros Atípicos por Modelo (Individual)", template=config.PLOTLY_TEMPLATE)
        fig_models.update_traces(marker_color=config.COLORS['primary'])
        fig_models.update_layout(
            title_font_size=16, 
            height=400,
            hovermode='x unified',
            xaxis_title='Modelo',
            yaxis_title='Quantidade de Registros Atípicos'
        )
        # Enable legend click to show/hide traces
        fig_models.update_layout(clickmode='event+select')
    else:
        fig_models = go.Figure()
        fig_models.update_layout(title="Dados de modelos individuais não encontrados", template=config.PLOTLY_TEMPLATE, title_font_size=16, height=400)

    # Graph 2: Time Series (From Ensemble)
    def build_time_series(freq: str):
        """Constroi time series."""
        if anomalies.empty:
            fig_empty = go.Figure()
            fig_empty.update_layout(title="Sem dados temporais de anomalias", template=config.PLOTLY_TEMPLATE, title_font_size=16, height=360)
            return fig_empty
        
        df_time = anomalies.copy()
        
        # Check if date column exists and has data
        if config.DATE_COL not in df_time.columns or df_time[config.DATE_COL].isna().all():
            fig_empty = go.Figure()
            fig_empty.update_layout(title="Sem dados de data disponíveis", template=config.PLOTLY_TEMPLATE, title_font_size=16, height=360)
            return fig_empty
        
        df_time[config.DATE_COL] = pd.to_datetime(df_time[config.DATE_COL], dayfirst=True, errors='coerce')
        
        # Remove rows with NaT dates and check if any data remains
        df_time_valid = df_time[df_time[config.DATE_COL].notna()].copy()
        if df_time_valid.empty:
            fig_empty = go.Figure()
            title_text = f"Sem dados temporais válidos ({len(df_time)} registros sem data válida)"
            fig_empty.update_layout(title=title_text, template=config.PLOTLY_TEMPLATE, title_font_size=16, height=360)
            return fig_empty
        
        anom_time = df_time_valid.set_index(config.DATE_COL).resample(freq).size().reset_index(name='Frequência')

        # Eventos com >=3 modelos
        events = pd.DataFrame()
        if 'model_count' in df_time_valid.columns:
            events = df_time_valid[df_time_valid['model_count'] >= 3].copy()
        elif 'detected_by' in df_time_valid.columns:
            events = df_time_valid[df_time_valid['detected_by'].fillna('').apply(lambda x: len([m.strip() for m in str(x).split(',') if m.strip()]) >= 3)]
        if not events.empty:
            # Filtrar valores NaT antes de resample
            events_valid = events[events[config.DATE_COL].notna()].copy()
            if not events_valid.empty:
                events = events_valid.set_index(config.DATE_COL).resample(freq).size().reset_index(name='Eventos_3p')
            else:
                events = pd.DataFrame()

        fig_time = px.scatter(anom_time, x=config.DATE_COL, y='Frequência', title=f"Evolução Temporal da Qtd de Valores Atípicos", template=config.PLOTLY_TEMPLATE)
        fig_time.update_traces(marker_color=config.COLORS['danger'], marker_size=8)
        fig_time.update_layout(title_font_size=16, height=360)
        fig_time.add_trace(go.Scatter(x=anom_time[config.DATE_COL], y=anom_time['Frequência'], mode='lines', line=dict(color=config.COLORS['danger'], width=1), showlegend=False))

        if not events.empty and 'Eventos_3p' in events.columns:
            fig_time.add_trace(go.Scatter(
                x=events[config.DATE_COL],
                y=events['Eventos_3p'],
                mode='markers',
                marker=dict(color=config.COLORS['warning'], size=10, symbol='diamond'),
                name='Eventos (≥3 modelos)'
            ))
        return fig_time



    # Benford charts
    benford_df = data_loader.load_benford_data()

    # Valores críticos de chi-quadrado com α=0.05 (significância 5%)
    # df = número de categorias - 1
    BENFORD_CRITICAL_VALUES = {
        'primeiro_digito': 15.507,          # df=8 (9 dígitos: 1-9)
        'segundo_digito_isolado': 16.919,   # df=9 (10 dígitos: 0-9)
        'segundo_digito': 112.022            # df=89 (90 combinações: 10-99)
    }

    def build_benford_fig(df_benford, label, title, x_title):
        """Constroi benford fig."""
        fig = go.Figure()
        data = df_benford[df_benford['label'] == label]
        if data.empty:
            fig.update_layout(title=f"Sem dados Benford para {title}", template=config.PLOTLY_TEMPLATE, title_font_size=14, height=320)
            return fig
        data = data.sort_values('digit')
        # Métrica de aderência (qui-quadrado simples sobre proporções)
        chi2 = float(((data['observed'] - data['theoretical']) ** 2 / data['theoretical'].replace(0, 1e-9)).sum())
        # Comparar com valor crítico de chi-quadrado apropriado para o tipo de teste
        critical_value = BENFORD_CRITICAL_VALUES.get(label, 15.507)  # padrão é 1º dígito
        status = "OK" if chi2 <= critical_value else "Alerta"
        title_with_metric = f"{title} | χ²={chi2:.3f} ({status})"
        fig.add_bar(x=data['digit'], y=data['theoretical'], name='Teórico', marker_color=config.COLORS['info'])
        fig.add_bar(x=data['digit'], y=data['observed'], name='Observado', marker_color=config.COLORS['primary'])
        fig.update_layout(
            title=title_with_metric,
            template=config.PLOTLY_TEMPLATE,
            barmode='group',
            legend_title_text='',
            title_font_size=14,
            height=320,
            margin=dict(l=40, r=20, t=50, b=40),
            title_font_color=config.COLORS['warning'] if status == "Alerta" else None
        )
        fig.update_xaxes(title_text=x_title)
        fig.update_yaxes(title_text='Probabilidade')
        return fig

    fig_benford_first = build_benford_fig(benford_df, 'primeiro_digito', 'Benford - 1º Dígito', 'Dígito')
    fig_benford_first_two = build_benford_fig(benford_df, 'segundo_digito', 'Benford - 1º e 2º Dígitos', 'Dígito (10-99)')
    fig_benford_second_only = build_benford_fig(benford_df, 'segundo_digito_isolado', 'Benford - 2º Dígito', 'Dígito')

    # Calcular percentuais
    pct_anomalies = (total_anomalies / total_records * 100) if total_records > 0 else 0
    pct_value = (anom_val / total_val * 100) if total_val > 0 else 0

    return (f"{total_records:,}".replace(",", "."), 
            f"{total_anomalies:,}".replace(",", "."),
            f"({pct_anomalies:.2f}%)",
            format_currency_millions(total_val), 
            format_currency_millions(anom_val),
            f"({pct_value:.2f}%)",
            str(normal_records),
            str(consensus_counts[5]),
            str(consensus_counts[4]),
            str(consensus_counts[3]),
            str(consensus_counts[2]),
            str(consensus_counts[1]),
            fig_models,
            build_time_series(agg_freq),
            fig_benford_first,
            fig_benford_first_two,
            fig_benford_second_only,
            table_data)

@callback(
    [Output("total-records", "children"),
     Output("total-anomalies", "children"),
     Output("total-anomalies-pct", "children"),
     Output("total-value", "children"),
     Output("anomalous-value", "children"),
     Output("anomalous-value-pct", "children"),
     Output("normal-records", "children"),
     Output("consensus-5", "children"),
     Output("consensus-4", "children"),
     Output("consensus-3", "children"),
     Output("consensus-2", "children"),
     Output("consensus-1", "children"),
     Output("anomalies-by-model", "figure"),
     Output("anomalies-over-time", "figure"),
     Output("benford-first-digit", "figure"),
     Output("benford-first-two-digits", "figure"),
     Output("benford-second-digit", "figure"),
     Output("consensus-table", "data")],
    [Input("dummy-input", "children"),
     Input("anomaly-agg", "value"),
     Input("hide-sarima-checkbox", "value")]
)
def update_overview(_, agg_freq, hide_sarima):
    """Atualiza overview."""
    hide_sarima_flag = "hide" in (hide_sarima or [])
    return get_overview_figures(agg_freq or "D", hide_sarima_flag)
