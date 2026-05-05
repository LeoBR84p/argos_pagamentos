from nicegui import ui
from argos.layout import build_layout


@ui.page("/")
def home_page():
    build_layout(page_title="Argos — Pagamentos")
    with ui.column().classes("w-full q-pa-lg"):
        ui.label("Argos — Detecção de Anomalias em Pagamentos").classes("text-h4 text-weight-bold")
        ui.separator()
        ui.markdown("""
Use o menu lateral para navegar entre os módulos:

| Módulo | Descrição |
|--------|-----------|
| 🗄️ **ETL** | Extração SAP FBL1N, transformação e carga de dados brutos |
| 🧠 **Treino** | Análise de variáveis, drift, treinamento e benchmark de modelos |
| 🎯 **Score** | Geração de scores de anomalia e verificação de erros |
| 🔍 **Análise** | Visualização de anomalias, histórico e consulta IA |

O painel de **Jobs** (ícone ⚙ no canto superior direito) mostra execuções em andamento.
        """)
