"""Schema canônico dos painéis de features.

Fonte de verdade para tipagem de colunas. Importado por features.py (para
gravar) e por todos os módulos consumidores (para carregar com dtypes
garantidos), eliminando coerções de dtype espalhadas pelo código.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Tipagem canônica por grupo de colunas
# ---------------------------------------------------------------------------
FLOAT32_COLS: frozenset[str] = frozenset(
    {"tipo_doc_hot", "sin_data", "cos_data", "dias_ultimo", "e_primeiro"}
)
FLOAT64_COLS: frozenset[str] = frozenset(
    {"mont_mi", "mont_mi_z", "mont_mi_w", "mont_mi_wz", "log1p_var_median_3m"}
)
CATEGORY_COLS: frozenset[str] = frozenset({"emp", "tipo_doc", "area_depto", "destino"})
STRING_COLS: frozenset[str] = frozenset({"id", "no_doc"})
DATETIME_COLS: frozenset[str] = frozenset({"data_lancto"})

# Ordem fixa das features escalares para matrizes numpy consumidas pelos modelos
SCALAR_FEATURES: list[str] = [
    "mont_mi_z",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "dias_ultimo",
    "e_primeiro",
    "log1p_var_median_3m",
]

# Valor sentinela para categorias sem mapeamento conhecido
AUTO_FILL = "AUTO"


# ---------------------------------------------------------------------------
# Helpers de normalização
# ---------------------------------------------------------------------------

def normalize_str_col(s: pd.Series, fill: str = AUTO_FILL) -> pd.Series:
    """Normaliza série categórica/string: strip, vazio/NA → fill. Idempotente."""
    return (
        s.astype(object)
         .where(s.notna(), fill)
         .astype(str)
         .str.strip()
         .replace("", fill)
    )


def to_float32_array(series: pd.Series, fill_value: float = 0.0) -> np.ndarray:
    """Converte série para array float32, substituindo NaN/inf por fill_value."""
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    arr = np.nan_to_num(arr, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return arr.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Aplicação do schema
# ---------------------------------------------------------------------------

def apply_panel_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica dtypes canônicos a um painel de features. Idempotente.

    Aplica apenas às colunas presentes; não exige que todas existam.
    """
    out = df.copy()

    for col in DATETIME_COLS & set(out.columns):
        out[col] = pd.to_datetime(out[col], errors="coerce").astype("datetime64[ms]")

    for col in STRING_COLS & set(out.columns):
        out[col] = out[col].astype("string")

    for col in CATEGORY_COLS & set(out.columns):
        out[col] = normalize_str_col(out[col]).astype("category")

    for col in FLOAT32_COLS & set(out.columns):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")

    for col in FLOAT64_COLS & set(out.columns):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out


def load_panel(path: Path) -> pd.DataFrame:
    """Carrega parquet de painel e aplica schema canônico.

    Substitui o par _load_panel + _prepare_reference_keys nos módulos
    consumidores para os casos em que o painel já foi gerado por features.py.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Painel não encontrado: {path}")
    return apply_panel_schema(pd.read_parquet(path))
