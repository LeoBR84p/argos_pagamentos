"""
Padronização de Output para Modelos de Anomalia
Define a estrutura e colunas esperadas de cada modelo
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime
from pathlib import Path
import os

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# Colunas obrigatórias em cada output
REQUIRED_COLUMNS = {
    'id',  # ID único do registro
    'data_lancto',  # Data do lançamento
    'mont_mi',  # Valor do pagamento
    'nome_lotacao',  # Lotação
    'emp',  # Empresa
    'no_doc',  # Número do documento
    'destino',  # Destino
    'user',  # Usuário
    'doc_tipo',  # Tipo de documento
    'anomaly_score',  # Score de anomalia [0-1]
    'anomaly_label',  # 1 = anomalia, 0 = normal
}

# Colunas opcionais específicas de cada modelo
OPTIONAL_COLUMNS_BY_MODEL = {
    'autoencoder': ['reconstruction_error', 'shap_*'],  # shap_* são prefixos
    'tcn': ['reconstruction_error', 'shap_*'],
    'iso_forest': ['isolation_score'],
    'dist_quartil': ['quartil_bounds'],  # Para referência
    'ensemble': ['ensemble_score', 'detected_by'],  # detected_by = lista de modelos que detectaram
}

class AnomalyOutputStandardizer:
    """
    Padroniza outputs de diferentes modelos de anomalia
    Garante consistência de colunas, tipos e formatos
    """
    
    @staticmethod
    def validate_output(df: pd.DataFrame, model_name: str) -> tuple[bool, List[str]]:
        """
        Valida se output segue o padrão
        
        Returns:
            (is_valid, list_of_issues)
        """
        issues = []
        
        # Verificar colunas obrigatórias
        missing_cols = REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            issues.append(f"Colunas obrigatórias faltando: {missing_cols}")
        
        # Verificar tipos de dados
        if 'data_lancto' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['data_lancto']):
                issues.append("Coluna 'data_lancto' não é datetime")
        
        if 'mont_mi' in df.columns:
            if df['mont_mi'].dtype not in ['float64', 'float32', 'int64', 'int32']:
                issues.append("Coluna 'mont_mi' não é numérica")
        
        if 'anomaly_score' in df.columns:
            # Score deve estar entre 0 e 1
            if (df['anomaly_score'] < 0).any() or (df['anomaly_score'] > 1).any():
                issues.append("anomaly_score deve estar entre 0 e 1")
        
        if 'anomaly_label' in df.columns:
            # Label deve ser 0 ou 1
            if not set(df['anomaly_label'].unique()).issubset({0, 1}):
                issues.append("anomaly_label deve ser 0 ou 1")
        
        # Verificar NaN em colunas críticas
        critical_cols = ['id', 'data_lancto', 'mont_mi', 'anomaly_score']
        for col in critical_cols:
            if col in df.columns and df[col].isna().any():
                issues.append(f"Coluna '{col}' contém NaN")
        
        return len(issues) == 0, issues
    
    @staticmethod
    def standardize_output(
        df: pd.DataFrame,
        model_name: str,
        rename_cols: Optional[Dict[str, str]] = None,
        normalize_score: bool = True
    ) -> pd.DataFrame:
        """
        Padroniza output de um modelo
        
        Args:
            df: DataFrame com anomalias
            model_name: Nome do modelo (autoencoder, tcn, iso_forest, dist_quartil)
            rename_cols: Dicionário de renomeação de colunas
            normalize_score: Se True, normaliza anomaly_score para [0-1]
        
        Returns:
            DataFrame padronizado
        """
        result = df.copy()
        
        # 1. Renomear colunas se necessário
        if rename_cols:
            result = result.rename(columns=rename_cols)
        
        # 2. Garantir colunas obrigatórias
        for col in REQUIRED_COLUMNS:
            if col not in result.columns:
                if col == 'anomaly_score':
                    result[col] = 0.5  # Default
                elif col == 'anomaly_label':
                    result[col] = 1  # Assume todas são anomalias se não especificado
                else:
                    result[col] = None
        
        # 3. Normalizar score se necessário
        if normalize_score and 'anomaly_score' in result.columns:
            score = result['anomaly_score']
            if (score > 1).any() or (score < 0).any():
                # Normalizar para [0, 1]
                score_min = score.min()
                score_max = score.max()
                if score_max > score_min:
                    result['anomaly_score'] = (score - score_min) / (score_max - score_min)
                else:
                    result['anomaly_score'] = 0.5
        
        # 4. Converter tipos de dados
        # IMPORTANTE: Converter mont_mi detectando FORMATO POR LINHA
        # Formato brasileiro: "1.234.567,89" (ponto=milhar, vírgula=decimal)
        # Formato inglês: "1234567.89" (ponto=decimal)
        if 'mont_mi' in result.columns:
            if result['mont_mi'].dtype == 'object':
                # Converter linha por linha, detectando o formato
                def convert_currency(val):
                    if pd.isna(val):
                        return np.nan
                    
                    val_str = str(val).strip()
                    
                    # Detecção: tem vírgula? é brasileiro; não tem vírgula mas tem ponto? é inglês
                    if ',' in val_str:
                        # Formato brasileiro: "1.234.567,89"
                        # Remover ponto (milhar) e trocar vírgula (decimal) por ponto
                        cleaned = val_str.replace('.', '').replace(',', '.')
                        return float(cleaned)
                    else:
                        # Formato inglês ou sem formatação: "1234567.89" ou "1234567"
                        return float(val_str)
                
                result['mont_mi'] = result['mont_mi'].apply(convert_currency)
            else:
                # Se já é numérico (int/float), manter como está
                result['mont_mi'] = pd.to_numeric(result['mont_mi'], errors='coerce')
        
        result['data_lancto'] = pd.to_datetime(result['data_lancto'], dayfirst=True, errors='coerce')
        result['anomaly_score'] = pd.to_numeric(result['anomaly_score'], errors='coerce')
        result['anomaly_label'] = pd.to_numeric(result['anomaly_label'], errors='coerce').fillna(1).astype(int)
        
        # 5. Ordenar por score decrescente (mais anômalos primeiro)
        result = result.sort_values('anomaly_score', ascending=False)
        
        # 6. Resetar índice
        result = result.reset_index(drop=True)
        
        return result
    
    @staticmethod
    def export_standardized(
        df: pd.DataFrame,
        output_path: str,
        format: str = 'csv'  # 'csv', 'duckdb', 'both'
    ) -> None:
        """
        Exporta DataFrame padronizado em formato brasileiro
        
        Args:
            df: DataFrame padronizado
            output_path: Caminho base (aceita com ou sem extensão)
            format: Formato de export
        """
        export_df = df.copy()
        
        # IMPORTANTE: Converter mont_mi detectando FORMATO POR LINHA (não globalmente)
        # Formato brasileiro: "1.234.567,89" (ponto=milhar, vírgula=decimal)
        # Formato inglês: "1234567.89" (ponto=decimal)
        if 'mont_mi' in export_df.columns and export_df['mont_mi'].dtype == 'object':
            # Converter linha por linha
            def convert_currency(val):
                if pd.isna(val):
                    return np.nan
                
                val_str = str(val).strip()
                
                # Detecção: tem vírgula? é brasileiro; não tem vírgula mas tem ponto? é inglês
                if ',' in val_str:
                    # Formato brasileiro: "1.234.567,89"
                    # Remover ponto (milhar) e trocar vírgula (decimal) por ponto
                    cleaned = val_str.replace('.', '').replace(',', '.')
                    return float(cleaned)
                else:
                    # Formato inglês ou sem formatação: "1234567.89" ou "1234567"
                    return float(val_str)
            
            export_df['mont_mi'] = export_df['mont_mi'].apply(convert_currency)
        
        # Formatar floats numericamente (exceto mont_mi e cols de score)
        float_cols = export_df.select_dtypes(include=['float64', 'float32']).columns
        for col in float_cols:
            if col in ['mont_mi', 'log_mont_mi'] or 'shap_' in col or 'reconstruction_error' in col or 'anomaly_score' in col or 'ensemble_score' in col:
                # Manter como float numeric
                pass
            else:
                # Outros floats: formatar com 2 casas, vírgula como separator decimal
                export_df[col] = export_df[col].apply(
                    lambda x: f"{x:.2f}".replace('.', ',') if pd.notna(x) else ''
                )
        
        # Formatar datas (DD/MM/YYYY)
        date_cols = export_df.select_dtypes(include=['datetime64']).columns
        for col in date_cols:
            export_df[col] = export_df[col].dt.strftime('%d/%m/%Y')
        
        # Normalizar caminho base (evita .csv.csv ou .duckdb.duckdb)
        base_path = Path(output_path)
        if base_path.suffix.lower() in {'.csv', '.duckdb'}:
            base_path = base_path.with_suffix('')

        # Criar diretório se não existir
        output_dir = base_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Export CSV
        if format in ['csv', 'both']:
            csv_path = base_path.with_suffix('.csv')
            # Salvar com separador ponto-e-vírgula, números em float como estão
            export_df.to_csv(csv_path, index=False, sep=';')
            print(f"[OK] Exported to {csv_path}")
        
        # Export DuckDB
        if format in ['duckdb', 'both']:
            import duckdb
            db_path = base_path.with_suffix('.duckdb')
            if os.path.exists(db_path):
                os.remove(db_path)
            con = duckdb.connect(str(db_path))
            try:
                con.register('df', export_df)
                con.execute("CREATE TABLE anomalies AS SELECT * FROM df")
                logger.debug(f"Exportado para DuckDB: {db_path}")
                print(f"[OK] Exported to {db_path}")
            except Exception as e:
                logger.error(f"Erro ao exportar para DuckDB: {e}", exc_info=True)
                raise
            finally:
                con.close()

