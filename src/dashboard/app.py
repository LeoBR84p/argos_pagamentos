import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
from src.dashboard import config
from src.dashboard.tabs import (
    tab1_overview, 
    tab2_iso_forest, tab3_autoencoder, tab4_tcn, tab5_dist_quartil,
    tab6_explainability,
    tab7_features, tab8_dim_reduction, tab9_clustering,
    tab10_drift, tab11_export, tab12_detalhamento, tab13_sarima
)

# Initialize App with Light Theme
app = dash.Dash(__name__, external_stylesheets=[config.THEME], suppress_callback_exceptions=True)
server = app.server

# Configure Favicon
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        <link rel="icon" type="image/png" href="./assets/icon.ico">
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Sidebar Style (Light)
SIDEBAR_STYLE = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "16rem",
    "padding": "2rem 1rem",
    "background-color": "#F8F9FA", # Light Grey
    "color": "#2C3E50",
    "overflowY": "auto" # Add scroll if too many items
}

# Content Style
CONTENT_STYLE = {
    "margin-left": "18rem",
    "margin-right": "2rem",
    "padding": "2rem 1rem",
    "background-color": "#FFFFFF",
}

sidebar = html.Div(
    [
        html.Div([
            html.Img(src="./assets/name.png", style={"height": "80px", "marginBottom": "0.5rem"})
        ], style={"textAlign": "center"}),
        html.Hr(),
        html.P(
            "Saídas de Caixa", className="lead", style={"textAlign": "center"}
        ),
        dbc.Nav(
            [
                dbc.NavLink("Visão Geral", href="/", active="exact"),
                dbc.NavLink("Isolation Forest", href="/iso_forest", active="exact"),
                dbc.NavLink("Autoencoder", href="/autoencoder", active="exact"),
                dbc.NavLink("TCN Autoencoder", href="/tcn", active="exact"),
                dbc.NavLink("Dist. Quartil", href="/dist_quartil", active="exact"),
                dbc.NavLink("SARIMA Forecast", href="/sarima", active="exact"),
                dbc.NavLink("Explicabilidade (SHAP)", href="/explainability", active="exact"),
                dbc.NavLink("Features", href="/features", active="exact"),
                dbc.NavLink("Redução Dim.", href="/dim_reduction", active="exact"),
                dbc.NavLink("Clustering", href="/clustering", active="exact"),
                dbc.NavLink("Drift", href="/drift", active="exact"),
                dbc.NavLink("Exportação", href="/export", active="exact"),
                dbc.NavLink("Detalhamento", href="/detalhamento", active="exact"),
            ],
            vertical=True,
            pills=True,
        ),
    ],
    style=SIDEBAR_STYLE,
)

content = html.Div(id="page-content", style=CONTENT_STYLE)

app.layout = html.Div([dcc.Location(id="url"), sidebar, content])

@app.callback(Output("page-content", "children"), [Input("url", "pathname")])
def render_page_content(pathname):
    """Executa render page content."""
    if pathname == "/":
        return tab1_overview.layout
    elif pathname == "/iso_forest":
        return tab2_iso_forest.layout
    elif pathname == "/autoencoder":
        return tab3_autoencoder.layout
    elif pathname == "/tcn":
        return tab4_tcn.layout
    elif pathname == "/dist_quartil":
        return tab5_dist_quartil.layout
    elif pathname == "/sarima":
        return tab13_sarima.layout
    elif pathname == "/explainability":
        return tab6_explainability.layout
    elif pathname == "/features":
        return tab7_features.layout
    elif pathname == "/dim_reduction":
        return tab8_dim_reduction.layout
    elif pathname == "/clustering":
        return tab9_clustering.layout
    elif pathname == "/drift":
        return tab10_drift.layout
    elif pathname == "/export":
        return tab11_export.layout
    elif pathname == "/detalhamento":
        return tab12_detalhamento.layout
    return dbc.Container(
        [
            html.H1("404: Not found", className="text-danger"),
            html.Hr(),
            html.P(f"The pathname {pathname} was not recognised..."),
        ], fluid=True
    )

if __name__ == "__main__":
    app.run_server(debug=True, port=8050)
