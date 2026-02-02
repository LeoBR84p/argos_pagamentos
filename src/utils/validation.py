"""
Módulo de validação de dados usando Pydantic.
Fornece schemas para validação de entrada e saída.
"""

from typing import Optional, List, Any
from pathlib import Path
from pydantic import BaseModel, Field, validator, model_validator
from datetime import datetime
import pandas as pd


class DataInputSchema(BaseModel):
    """Schema para validação de dados de entrada."""
    
    file_path: Path = Field(..., description="Caminho do arquivo CSV de entrada")
    min_rows: int = Field(default=100, description="Número mínimo de linhas esperadas")
    max_size_mb: float = Field(default=500, description="Tamanho máximo do arquivo em MB")
    required_columns: Optional[List[str]] = Field(
        default=None,
        description="Colunas obrigatórias no CSV"
    )
    
    @validator('file_path', pre=True)
    def validate_file_exists(cls, v: Any) -> Path:
        """Validar que arquivo de entrada existe."""
        path = Path(v)
        if not path.exists():
            raise ValueError(f"Arquivo não encontrado: {path}")
        if not path.suffix.lower() == '.csv':
            raise ValueError(f"Arquivo deve ser CSV, recebido: {path.suffix}")
        return path
    
    @validator('file_path')
    def validate_file_size(cls, v: Path, values: dict) -> Path:
        """Validar tamanho do arquivo."""
        size_mb = v.stat().st_size / (1024 * 1024)
        max_size = values.get('max_size_mb', 500)
        
        if size_mb > max_size:
            raise ValueError(f"Arquivo muito grande: {size_mb:.2f}MB (máximo: {max_size}MB)")
        
        return v
    
    def validate_dataframe(self, df: pd.DataFrame) -> bool:
        """Validar estrutura do DataFrame."""
        
        # Validar número de linhas
        if len(df) < self.min_rows:
            raise ValueError(
                f"Número de linhas insuficiente: {len(df)} "
                f"(mínimo: {self.min_rows})"
            )
        
        # Validar colunas obrigatórias
        if self.required_columns:
            missing_cols = set(self.required_columns) - set(df.columns)
            if missing_cols:
                raise ValueError(
                    f"Colunas obrigatórias faltando: {missing_cols}"
                )
        
        return True


class AnomalyOutputSchema(BaseModel):
    """Schema para validação de saída de detecção de anomalias."""
    
    model_name: str = Field(..., description="Nome do modelo")
    timestamp: datetime = Field(default_factory=datetime.now)
    num_anomalies: int = Field(..., ge=0, description="Número de anomalias detectadas")
    anomaly_rate: float = Field(..., ge=0, le=1, description="Taxa de anomalias (0-1)")
    execution_time_seconds: float = Field(..., gt=0)
    output_file: Path = Field(...)
    
    @validator('model_name')
    def validate_model_name(cls, v: str) -> str:
        """Validar nome do modelo."""
        if not isinstance(v, str) or len(v.strip()) == 0:
            raise ValueError("Nome do modelo não pode estar vazio")
        return v.strip()
    
    @model_validator(mode='after')
    def validate_consistency(self) -> 'AnomalyOutputSchema':
        """Validar consistência entre anomalias e taxa."""
        # Se há anomalias, taxa deve ser > 0
        if self.num_anomalies > 0 and self.anomaly_rate == 0:
            raise ValueError(
                f"Inconsistência: {self.num_anomalies} anomalias mas taxa = 0"
            )
        
        # Se não há anomalias, taxa deve ser 0
        if self.num_anomalies == 0 and self.anomaly_rate > 0:
            raise ValueError(
                f"Inconsistência: 0 anomalias mas taxa = {self.anomaly_rate}"
            )
        
        return self


class ModelConfigSchema(BaseModel):
    """Schema para validação de configuração de modelos."""
    
    model_name: str = Field(..., description="Nome do modelo")
    enabled: bool = Field(default=True)
    batch_size: int = Field(default=32, gt=0)
    learning_rate: float = Field(default=0.001, gt=0)
    epochs: int = Field(default=100, gt=0)
    random_seed: int = Field(default=42, ge=0)
    validation_split: float = Field(default=0.1, ge=0, le=0.5)
    
    @validator('model_name')
    def validate_model_name(cls, v: str) -> str:
        """Validar nome do modelo."""
        valid_models = {
            'autoencoder', 'iso_forest', 'tcn', 
            'dist_quartil', 'ensemble'
        }
        if v.lower() not in valid_models:
            raise ValueError(
                f"Modelo não reconhecido: {v}. "
                f"Válidos: {valid_models}"
            )
        return v.lower()


def validate_input_data(file_path: str, required_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Validar arquivo de entrada com Pydantic.
    
    Args:
        file_path: Caminho do arquivo
        required_cols: Colunas obrigatórias
    
    Returns:
        DataFrame validado
    """
    schema = DataInputSchema(
        file_path=Path(file_path),
        required_columns=required_cols
    )
    
    df = pd.read_csv(schema.file_path)
    schema.validate_dataframe(df)
    
    return df


def validate_anomaly_output(
    model_name: str,
    num_anomalies: int,
    total_records: int,
    execution_time: float,
    output_file: str
) -> AnomalyOutputSchema:
    """Validar saída de anomalias."""
    
    anomaly_rate = num_anomalies / max(total_records, 1)
    
    return AnomalyOutputSchema(
        model_name=model_name,
        num_anomalies=num_anomalies,
        anomaly_rate=anomaly_rate,
        execution_time_seconds=execution_time,
        output_file=Path(output_file)
    )
