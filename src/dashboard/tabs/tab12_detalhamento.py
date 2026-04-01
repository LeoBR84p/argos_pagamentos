import dash
from dash import dcc, html, Input, Output, State, callback, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
import os
import json

# --- Data Loading ---
def load_data():
    """Carrega data."""
    base_path = 'input/basepagamentos.csv'
    ensemble_path = 'output/ensemble_pagamentos_anomalias.csv'
    
    if not os.path.exists(base_path) or not os.path.exists(ensemble_path):
        return pd.DataFrame(), pd.DataFrame()

    try:
        # Tentar UTF-8 com BOM, fallback para latin1
        try:
            df_base = pd.read_csv(base_path, sep=';', encoding='utf-8-sig', on_bad_lines='skip', low_memory=False)
        except:
            df_base = pd.read_csv(base_path, sep=';', encoding='latin1', on_bad_lines='skip', low_memory=False)
        
        try:
            df_ensemble = pd.read_csv(ensemble_path, sep=';', encoding='utf-8-sig')
        except:
            df_ensemble = pd.read_csv(ensemble_path, sep=';', encoding='latin1')
        
        # ========== NORMALIZAR NOMES DE COLUNAS IMEDIATAMENTE ==========
        df_base.columns = [_normalize_string(col) for col in df_base.columns]
        df_ensemble.columns = [_normalize_string(col) for col in df_ensemble.columns]
        
        # ========== GARANTIR data_lancto ESTÁ PREENCHIDA ==========
        # Se data_lancto vem vazio ou não existe em ensemble, fazer merge com base
        if 'data_lancto' not in df_ensemble.columns:
            # Coluna não existe, criar
            df_ensemble['data_lancto'] = None
        
        # Contar quantas estão vazias
        empty_count = df_ensemble['data_lancto'].isna().sum()
        
        if empty_count > 0:
            # Há dados vazios, fazer merge com base
            # Verificar se temos as colunas necessárias
            required_cols = ['id', 'emp', 'no_doc']
            missing_in_ensemble = [c for c in required_cols if c not in df_ensemble.columns]
            missing_in_base = [c for c in required_cols if c not in df_base.columns]
            
            if not missing_in_ensemble and not missing_in_base and 'data_lancto' in df_base.columns:
                # Preparar df_base para merge
                df_base_merge = df_base[['id', 'emp', 'no_doc', 'data_lancto']].drop_duplicates()
                
                # Fazer merge: left porque queremos manter todos os registros do ensemble
                df_ensemble = df_ensemble.merge(df_base_merge, on=['id', 'emp', 'no_doc'], 
                                               how='left', suffixes=('_ens', '_base'))
                
                # Consolidar data_lancto
                if 'data_lancto_ens' in df_ensemble.columns:
                    # Preferir data_lancto_ens, se vazio usar data_lancto_base
                    df_ensemble['data_lancto'] = df_ensemble['data_lancto_ens'].fillna(df_ensemble['data_lancto_base'])
                    df_ensemble = df_ensemble.drop(columns=['data_lancto_ens', 'data_lancto_base'], errors='ignore')
                elif 'data_lancto_base' in df_ensemble.columns:
                    # Apenas rename se não existir _ens
                    df_ensemble = df_ensemble.rename(columns={'data_lancto_base': 'data_lancto'})
        
        # ========== VERIFICAÇÃO FINAL ==========
        # Se ainda há NaN em data_lancto, isso é um problema
        null_count = df_ensemble['data_lancto'].isna().sum()
        if null_count > 0:
            print(f"[WARNING] Ainda há {null_count} registros com data_lancto vazio após merge")
            print(f"[DEBUG] Amostra de registros com data_lancto vazio:")
            null_records = df_ensemble[df_ensemble['data_lancto'].isna()][['id', 'emp', 'no_doc', 'data_lancto']].head()
            print(null_records)
        
        # Normalizar valores de string
        for col in df_base.select_dtypes(include=['object']).columns:
            df_base[col] = df_base[col].apply(lambda x: _normalize_string(x) if pd.notna(x) else x)
        for col in df_ensemble.select_dtypes(include=['object']).columns:
            df_ensemble[col] = df_ensemble[col].apply(lambda x: _normalize_string(x) if pd.notna(x) else x)
        
        return df_base, df_ensemble
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame(), pd.DataFrame()


def _normalize_string(s: str) -> str:
    """Remove BOM, caracteres de controle e normaliza encoding."""
    if not isinstance(s, str):
        return s
    # Remove BOM
    s = s.lstrip('\ufeff')
    # Tenta decodificar se for str mal-encodificada
    try:
        if '\xc3' in repr(s):  # Possível duplo-encoding UTF-8
            s = s.encode('latin1').decode('utf-8', errors='ignore')
    except:
        pass
    return s

df_base, df_ensemble = load_data()

# --- Layout ---
layout = dbc.Container([
    html.H3("Detalhamento de Atipicidades (Multimodelo)", className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            html.Div(id='table-container-detalhamento')
        ], width=12)
    ]),
    
    # Modal for details
    dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle("Detalhes do Documento")),
        dbc.ModalBody(id='modal-body-detalhamento'),
        dbc.ModalFooter(
            dbc.Button("Fechar", id="close-modal-detalhamento", className="ms-auto", n_clicks=0)
        ),
    ], id="modal-detalhamento", size="xl", is_open=False),
    
], fluid=True)


# --- Callbacks ---
@callback(
    Output('table-container-detalhamento', 'children'),
    Input('url', 'pathname') # Trigger on page load/nav
)
def update_table(pathname):
    """Atualiza table."""
    if df_ensemble.empty:
        return dbc.Alert("Dados de atipicidades não encontrados.", color="danger")
    
    # Calculate model_count from detected_by; exibir apenas atipicidades detectadas por >= 3 modelos
    if 'detected_by' in df_ensemble.columns:
        def count_models(x):
            """Executa count models."""
            if pd.isna(x) or not str(x).strip():
                return 0
            return len([m.strip() for m in str(x).split(',') if m.strip()])

        df_ensemble['model_count'] = df_ensemble['detected_by'].apply(count_models)
        df_filtered = df_ensemble[df_ensemble['model_count'] >= 3].copy()
    elif 'model_count' in df_ensemble.columns:
        # Fallback to existing column if detected_by is missing
        df_ensemble['model_count'] = pd.to_numeric(df_ensemble['model_count'], errors='coerce').fillna(0)
        df_filtered = df_ensemble[df_ensemble['model_count'] >= 3].copy()
    else:
        return dbc.Alert("Colunas 'detected_by' ou 'model_count' não encontradas.", color="warning")

    if df_filtered.empty:
        return dbc.Alert("Nenhuma atipicidade detectada por múltiplos modelos encontrada.", color="info")

    # Sort by: 1) model_count (desc), 2) error column if exists (desc), 3) mont_mi (desc)
    sort_cols = ['model_count']
    sort_ascending = [False]
    
    # Check if error-related columns exist
    error_cols = ['reconstruction_error', 'error', 'score', 'anomaly_score']
    error_col_found = None
    for col in error_cols:
        if col in df_filtered.columns:
            error_col_found = col
            break
    
    if error_col_found:
        sort_cols.append(error_col_found)
        sort_ascending.append(False)
    
    # Always sort by mont_mi as final criteria
    if 'mont_mi' in df_filtered.columns:
        sort_cols.append('mont_mi')
        sort_ascending.append(False)
    
    df_filtered = df_filtered.sort_values(by=sort_cols, ascending=sort_ascending)

    # Select columns to display - BEFORE formatting
    display_cols = ['emp', 'no_doc', 'nome_lotacao', 'destino', 'data_lancto', 'mont_mi']
    
    # Ensure columns exist
    display_cols = [c for c in display_cols if c in df_filtered.columns]
    
    # Format date and value columns (BEFORE creating table)
    try:
        if 'data_lancto' in df_filtered.columns:
            df_filtered = df_filtered.copy()  # Make copy to avoid SettingWithCopyWarning
            df_filtered['data_lancto'] = pd.to_datetime(df_filtered['data_lancto'], dayfirst=True, errors='coerce').dt.strftime('%d/%m/%Y')
        
        if 'mont_mi' in df_filtered.columns:
            # Convert localized format (1.234,56) to standard float then format
            mont_mi_str = df_filtered['mont_mi'].astype(str)
            # Remove formatting: 1.234,56 → 1234.56
            mont_mi_numeric = mont_mi_str.str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
            df_filtered['mont_mi'] = pd.to_numeric(mont_mi_numeric, errors='coerce').apply(
                lambda x: f"R$ {x:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.')
                if pd.notna(x) else "N/D"
            )
    except Exception as e:
        # Log error but continue with unformatted data
        import traceback
        logger = __import__('src.utils.logger', fromlist=['setup_logger']).setup_logger(__name__)
        logger.error(f"Erro ao formatar colunas detalhamento: {e}")
        traceback.print_exc()
    
    # Validate that 'emp' and 'no_doc' exist for the composite key
    if 'emp' not in df_filtered.columns or 'no_doc' not in df_filtered.columns:
        return dbc.Alert("Colunas 'emp' ou 'no_doc' não encontradas. Não é possível criar chave composta.", color="warning")
    
    table_header = [html.Thead(html.Tr([html.Th(col) for col in display_cols] + [html.Th("Ações")]))]
    
    table_rows = []
    for idx, row in df_filtered.iterrows():
        row_data = []
        for col in display_cols:
            val = row[col]
            # Convert NaN/NaT to display string
            if pd.isna(val):
                display_val = "N/D"
            else:
                display_val = str(val)
            row_data.append(html.Td(display_val))
        
        # [FIX] CORREÇÃO: Usar chave composta [no_doc + emp]
        composite_key = f"{row['no_doc']}_{row['emp']}"
        action_btn = dbc.Button(
            "Ver Detalhes", 
            id={'type': 'btn-detalhes', 'index': composite_key}, 
            color="primary", 
            size="sm"
        )
        row_data.append(html.Td(action_btn))
        table_rows.append(html.Tr(row_data))
        
    return dbc.Table(table_header + [html.Tbody(table_rows)], striped=True, bordered=True, hover=True)


@callback(
    Output("modal-detalhamento", "is_open"),
    Output("modal-body-detalhamento", "children"),
    [Input({'type': 'btn-detalhes', 'index': dash.ALL}, 'n_clicks'),
     Input("close-modal-detalhamento", "n_clicks")],
    [State("modal-detalhamento", "is_open")],
    prevent_initial_call=True
)
def toggle_modal(n_clicks_detalhes, n_clicks_close, is_open):
    """Executa toggle modal."""
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if "close-modal-detalhamento" in button_id:
        return False, dash.no_update
    
    # If a detail button was clicked
    if "btn-detalhes" in button_id:
        # Evitar disparo automático: só abre se algum botão teve n_clicks
        if not n_clicks_detalhes or all(v in [None, 0] for v in n_clicks_detalhes):
            return is_open, dash.no_update
        try:
            # Parser do ID composto
            prop_id_dict = json.loads(button_id)
            composite_key = prop_id_dict['index']
            
            # Split the composite key: "no_doc_emp"
            # Use rsplit com maxsplit=1 para caso no_doc contenha underscores
            parts = composite_key.rsplit('_', 1)
            if len(parts) != 2:
                return is_open, html.Div(f"Erro: Chave inválida '{composite_key}'")
            
            target_no_doc, target_emp = parts
            
            return True, generate_details_view(target_no_doc, target_emp)
            
        except json.JSONDecodeError:
            return is_open, html.Div(f"Erro ao decodificar ID do botão: {button_id}")
        except Exception as e:
            return is_open, html.Div(f"Erro ao processar detalhes: {str(e)}")

    return is_open, dash.no_update

def _format_value(val, col_name: str = None) -> str:
    """Formata valor para exibição."""
    if pd.isna(val):
        return ""
    sval = _normalize_string(str(val)).strip()
    if sval.lower() in ['nan', 'none', 'null', '']:
        return ""
    
    # Formatar data_lancto como dd/mm/aaaa
    if col_name and col_name.lower() == 'data_lancto':
        try:
            dt = pd.to_datetime(sval, dayfirst=True, errors='coerce')
            if pd.notna(dt):
                return dt.strftime('%d/%m/%Y')
        except:
            pass
    
    # Formatar mont_mi como padrão numérico brasileiro (1.234.567,89)
    if col_name and col_name.lower() == 'mont_mi':
        try:
            fval = float(sval.replace(',', '.'))
            return f"{fval:,.2f}".replace(',', 'X').replace('.', ',').replace('X', '.')
        except:
            pass
    
    return sval


def _should_display_value(val) -> bool:
    """Verifica se um valor deve ser exibido (não é vazio ou 0,00)."""
    if pd.isna(val):
        return False
    sval = _normalize_string(str(val)).strip()
    if sval.lower() in ['nan', 'none', 'null', '']:
        return False
    # Verificar se é 0,00 (em diferentes formatos)
    try:
        fval = float(sval.replace(',', '.'))
        if abs(fval) < 0.001:  # Próximo de 0
            return False
    except:
        pass
    return True


def generate_details_view(no_doc, emp):
    """
    Exibe detalhes do documento com campos específicos em ordem definida.
    
    Args:
        no_doc (str): Número do documento
        emp (str): Código da empresa
    
    Returns:
        dbc.Table: Tabela com dados organizados
    """
    
    df_base_filtered = df_base[
        (df_base['no_doc'].astype(str) == str(no_doc)) & 
        (df_base['emp'].astype(str) == str(emp))
    ]
    
    df_ensemble_filtered = df_ensemble[
        (df_ensemble['no_doc'].astype(str) == str(no_doc)) & 
        (df_ensemble['emp'].astype(str) == str(emp))
    ]
    
    if df_base_filtered.empty and df_ensemble_filtered.empty:
        return html.Div(
            f"Documento não encontrado (no_doc={no_doc}, emp={emp}).",
            className="alert alert-warning"
        )
    
    base_row = df_base_filtered.iloc[0] if not df_base_filtered.empty else None
    ensemble_row = df_ensemble_filtered.iloc[0] if not df_ensemble_filtered.empty else None
    
    # Lista ordenada de campos com prefixo e nome
    ordered_fields = [
        ('Ensemble', 'detected_by', False),  # always show
        ('Base', 'id', False),
        ('Base', 'data_lancto', False),
        ('Base', 'mont_mi', False),
        ('Base', 'doc_tipo', False),
        ('Base', 'no_doc', False),
        ('Base', 'user', False),
        ('Base', 'Histórico Padrão', False),  # Campo customizado
        ('Base', 'destino', False),
        ('Base', 'Conta do Razão', False),  # Campo customizado
        ('Base', 'nome_lotacao', False),
        ('Ensemble', 'days_since_last_payment', False),
        ('Ensemble', 'days_since_penultimate_payment', False),
        ('Ensemble', 'day_of_month_regularity', False),
        ('Ensemble', 'deviation_from_monthly', False),
        ('Ensemble', 'deviation_from_weekly', False),
        ('Ensemble', 'ratio_to_last_amount', False),
        ('Ensemble', 'is_new_destination', False),
        ('Ensemble', 'total_payments_to_dest_so_far', False),
        ('Ensemble', 'doc_manual', False),
        ('Ensemble', 'doc_auto', False),
        ('Ensemble', 'reconstruction_error', False),
        ('Ensemble', 'shap_days_since_last_payment', True),  # Condicional
        ('Ensemble', 'shap_days_since_penultimate_payment', True),
        ('Ensemble', 'shap_day_of_month_regularity', True),
        ('Ensemble', 'shap_deviation_from_monthly', True),
        ('Ensemble', 'shap_deviation_from_weekly', True),
        ('Ensemble', 'shap_amount_z_score', True),
        ('Ensemble', 'shap_ratio_to_last_amount', True),
        ('Ensemble', 'shap_coefficient_of_variation_amount', True),
        ('Ensemble', 'shap_is_new_destination', True),
        ('Ensemble', 'shap_total_payments_to_dest_so_far', True),
        ('Ensemble', 'shap_doc_manual', True),
        ('Ensemble', 'shap_doc_auto', True),
    ]
    
    # Mapeamento de campos customizados (não existem no DF)
    custom_fields = {
        'Histórico Padrão': None,
        'Conta do Razão': None,
    }
    
    combined_data = []
    
    for prefix, col_name, is_conditional in ordered_fields:
        if col_name in custom_fields:
            # Campos customizados: pular
            continue
        
        if prefix == 'Base' and base_row is not None:
            if col_name not in base_row.index:
                continue
            val = base_row[col_name]
        elif prefix == 'Ensemble' and ensemble_row is not None:
            if col_name not in ensemble_row.index:
                continue
            val = ensemble_row[col_name]
        else:
            continue
        
        # Aplicar filtro condicional
        if is_conditional and not _should_display_value(val):
            continue
        
        formatted_val = _format_value(val, col_name)
        if not formatted_val and not is_conditional:
            # Para campos não-condicionais, exibir vazio
            formatted_val = ""
        
        if formatted_val or not is_conditional:
            label = f"{prefix} {col_name}"
            combined_data.append([label, formatted_val])
    
    # Create DataFrame for display
    df_display = pd.DataFrame(combined_data, columns=['Campo', 'Valor'])
    
    return dbc.Table.from_dataframe(df_display, striped=True, bordered=True, hover=True)
