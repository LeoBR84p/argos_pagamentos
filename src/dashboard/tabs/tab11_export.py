from dash import dcc, html, callback, Input, Output, State, no_update
import dash_bootstrap_components as dbc
import pandas as pd
from helpers import _format_brl_series
import os
import tempfile
import base64
import threading
import time
from fpdf import FPDF
from src.dashboard import data_loader, config

# Global state for PDF generation
pdf_progress = {"status": "idle", "percent": 0, "message": "", "result": None}
generation_thread = None

layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Exportação e Relatórios", className="text-primary"), width=12)
    ], className="mb-4"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Exportar Dados"),
                dbc.CardBody([
                    html.P("Baixe os dados completos ou filtrados em formato CSV."),
                    dbc.Button("Download CSV", id="btn_csv", color="success"),
                    dcc.Download(id="download-dataframe-csv")
                ])
            ], color="dark", inverse=True)
        ], width=6),
        
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Gerar Relatório PDF"),
                dbc.CardBody([
                    html.P("Gere um relatório executivo com os principais gráficos de todas as abas."),
                    dbc.Button("Gerar PDF Completo", id="btn_pdf", color="danger"),
                    html.Div([
                        dbc.Alert("Atenção: Por favor, aguarde nesta página até a conclusão da exportação.", color="warning", className="mb-2"),
                        dbc.Progress(id="pdf-progress-bar", value=0, striped=True, animated=True, className="mb-2"),
                        html.Div(id="pdf-status-text", className="text-white small")
                    ], id="progress-container", style={"display": "none"}, className="mt-3"),
                    dcc.Download(id="download-pdf"),
                    dcc.Interval(id="pdf-interval", interval=1000, n_intervals=0, disabled=True)
                ])
            ], color="dark", inverse=True)
        ], width=6)
    ])
], fluid=True)

@callback(
    Output("download-dataframe-csv", "data"),
    Input("btn_csv", "n_clicks"),
    prevent_initial_call=True,
)
def export_csv(n_clicks):
    df = data_loader.load_data()
    if df.empty:
        return None

    csv_df = _to_brazilian_csv_frame(df)
    return dcc.send_data_frame(csv_df.to_csv, "anomalias_export.csv", index=False, sep=';')


def _to_brazilian_csv_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica formatação brasileira nas colunas numéricas-alvo para exportação CSV."""
    out = df.copy()
    fixed_format_columns = {"mont_mi", "avg", "median", "atipico_degree"}
    shap_columns = [col for col in out.columns if col.lower().startswith("shap")]
    columns_to_format = [
        col for col in out.columns if col in fixed_format_columns or col in shap_columns
    ]
    for col in columns_to_format:
        out[col] = _format_brl_series(out[col])
    return out

def generate_pdf_thread():
    global pdf_progress
    pdf_progress = {"status": "running", "percent": 0, "message": "Iniciando...", "result": None}
    
    try:
        # Import figure generation functions here to avoid circular imports
        from src.dashboard.tabs.tab1_overview import get_overview_figures
        from src.dashboard.tabs.tab2_iso_forest import get_iso_forest_figures
        from src.dashboard.tabs.tab3_autoencoder import get_autoencoder_figures
        from src.dashboard.tabs.tab4_tcn import get_tcn_figures
        from src.dashboard.tabs.tab5_dist_quartil import get_iqr_figures
        from src.dashboard.tabs.tab6_explainability import get_explainability_figures
        from src.dashboard.tabs.tab7_features import get_features_figures
        from src.dashboard.tabs.tab8_dim_reduction import get_dim_reduction_figures
        from src.dashboard.tabs.tab9_clustering import get_clustering_figures
        from src.dashboard.tabs.tab10_drift import get_drift_figures

        # Create a temporary directory for images
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            # Title Page
            pdf.add_page()
            pdf.set_font("Arial", "B", 24)
            pdf.cell(0, 20, "Relatório Fluxo de Pagamentos", ln=True, align="C")
            pdf.set_font("Arial", "", 12)
            pdf.cell(0, 10, "Relatório gerado automaticamente", ln=True, align="C")
            pdf.ln(20)

            # Helper to add section
            def add_section(title, figures):
                pdf.add_page()
                pdf.set_font("Arial", "B", 16)
                pdf.cell(0, 10, title, ln=True, align="L")
                pdf.ln(5)
                
                for i, fig in enumerate(figures):
                    if fig and hasattr(fig, 'write_image'):
                        img_path = os.path.join(temp_dir, f"{title.replace(' ', '_')}_{i}.png")
                        try:
                            # Increase scale for better quality
                            fig.write_image(img_path, engine="kaleido", width=800, height=500, scale=2)
                            pdf.image(img_path, x=10, w=190)
                            pdf.ln(5)
                        except Exception as e:
                            pdf.set_font("Arial", "I", 10)
                            pdf.cell(0, 10, f"Erro ao gerar imagem: {str(e)}", ln=True)

            # 1. Overview
            pdf_progress["message"] = "Gerando Visão Geral..."
            pdf_progress["percent"] = 10
            overview_data = get_overview_figures()
            if len(overview_data) >= 10:
                add_section("Visão Geral", [overview_data[8], overview_data[9]])

            # 2. Isolation Forest
            pdf_progress["message"] = "Gerando Isolation Forest..."
            pdf_progress["percent"] = 20
            iso_figs = get_iso_forest_figures()
            add_section("Isolation Forest", [iso_figs[0], iso_figs[1]])

            # 3. Autoencoder
            pdf_progress["message"] = "Gerando Autoencoder..."
            pdf_progress["percent"] = 30
            ae_figs = get_autoencoder_figures()
            add_section("Autoencoder", [ae_figs[0], ae_figs[1]])

            # 4. TCN
            pdf_progress["message"] = "Gerando TCN..."
            pdf_progress["percent"] = 40
            tcn_figs = get_tcn_figures()
            add_section("TCN Autoencoder", [tcn_figs[0], tcn_figs[1]])

            # 5. Distribuição Quartil
            pdf_progress["message"] = "Gerando Distribuição Quartil..."
            pdf_progress["percent"] = 50
            iqr_figs = get_iqr_figures()
            add_section("Distribuição Quartil", [iqr_figs[0]])

            # 6. Explainability
            pdf_progress["message"] = "Gerando Explicabilidade..."
            pdf_progress["percent"] = 60
            shap_figs = get_explainability_figures('TCN')
            add_section("Explicabilidade (SHAP - TCN)", [shap_figs[0], shap_figs[1]])

            # 7. Features
            pdf_progress["message"] = "Gerando Features..."
            pdf_progress["percent"] = 70
            feat_figs = get_features_figures()
            add_section("Features e Colinearidade", [feat_figs[0], feat_figs[1], feat_figs[2]])

            # 8. Dim Reduction
            pdf_progress["message"] = "Gerando Redução de Dimensionalidade..."
            pdf_progress["percent"] = 80
            dim_figs = get_dim_reduction_figures()
            add_section("Redução de Dimensionalidade", [dim_figs[0], dim_figs[1], dim_figs[2], dim_figs[3]])

            # 9. Clustering
            pdf_progress["message"] = "Gerando Clustering..."
            pdf_progress["percent"] = 90
            cluster_figs = get_clustering_figures('KMeans', 3)
            add_section("Clustering (KMeans k=3)", [cluster_figs[0]])

            # 10. Drift
            pdf_progress["message"] = "Gerando Drift..."
            pdf_progress["percent"] = 95
            drift_fig = get_drift_figures()
            add_section("Monitoramento de Drift", [drift_fig])

            # Finalize
            pdf_progress["message"] = "Finalizando PDF..."
            pdf_progress["percent"] = 100
            pdf_output = pdf.output(dest='S').encode('latin-1')
            
            pdf_progress["result"] = pdf_output
            pdf_progress["status"] = "completed"
            pdf_progress["message"] = "Concluído!"

    except Exception as e:
        import traceback
        traceback.print_exc()
        pdf_progress["status"] = "error"
        pdf_progress["message"] = f"Erro: {str(e)}"

@callback(
    [Output("progress-container", "style"),
     Output("pdf-interval", "disabled"),
     Output("btn_pdf", "disabled")],
    Input("btn_pdf", "n_clicks"),
    prevent_initial_call=True
)
def start_pdf_generation(n_clicks):
    global generation_thread, pdf_progress
    
    if n_clicks and (generation_thread is None or not generation_thread.is_alive()):
        generation_thread = threading.Thread(target=generate_pdf_thread)
        generation_thread.start()
        return {"display": "block"}, False, True
    
    return no_update, no_update, no_update

@callback(
    [Output("pdf-progress-bar", "value"),
     Output("pdf-progress-bar", "label"),
     Output("pdf-status-text", "children"),
     Output("download-pdf", "data"),
     Output("pdf-interval", "disabled", allow_duplicate=True),
     Output("btn_pdf", "disabled", allow_duplicate=True),
     Output("progress-container", "style", allow_duplicate=True)],
    Input("pdf-interval", "n_intervals"),
    prevent_initial_call=True
)
def update_progress(n):
    global pdf_progress
    
    percent = pdf_progress["percent"]
    message = pdf_progress["message"]
    status = pdf_progress["status"]
    
    if status == "completed":
        pdf_data = dcc.send_bytes(pdf_progress["result"], "relatorio_fluxo_pagamentos.pdf")
        # Reset state
        pdf_progress = {"status": "idle", "percent": 0, "message": "", "result": None}
        return 100, "100%", "Download pronto!", pdf_data, True, False, {"display": "none"}
        
    elif status == "error":
        return 100, "Erro", message, None, True, False, {"display": "block"}
        
    else:
        return percent, f"{percent}%", message, None, False, True, {"display": "block"}

