from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SRC_LOCAL = Path(__file__).resolve().parents[1]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from config import (
    DRIFT_KS_ALARME,
    DRIFT_KS_ATENCAO,
    DRIFT_KS_INVESTIGAR,
    DRIFT_MIN_CELULA,
    DRIFT_PSI_BINS,
    DRIFT_PSI_CELULA_ATENCAO,
    DRIFT_PSI_CELULA_INVESTIGAR,
    DRIFT_PSI_GLOBAL_ALARME,
    DRIFT_PSI_GLOBAL_ATENCAO,
    DRIFT_PSI_GLOBAL_INVESTIGAR,
    DRIFT_PSI_LAPLACE_EPS_FACTOR,
)
from helpers import get_drift_logger, log_execution_event
from paths import DRIFT_MONITOR_LOG_PATH, PANEL_SCORE_PATH, PANEL_TRAIN_PATH

# Mapeamento coluna_treino -> coluna_fit para features numéricas
NUMERIC_FEATURE_MAP: dict[str, str] = {
    "mont_mi_wz": "mont_mi_z",
    "log1p_var_median_3m": "log1p_var_median_3m",
    "tipo_doc_hot": "tipo_doc_hot",
    "sin_data": "sin_data",
    "cos_data": "cos_data",
    "dias_ultimo": "dias_ultimo",
    "e_primeiro": "e_primeiro",
}

CATEGORICAL_FEATURES: list[str] = ["tipo_doc", "area_depto", "destino"]


def main() -> bool:
    """Executa monitoramento de drift entre painel_train e painel_fit. Retorna True se has_drift."""
    logger = get_drift_logger()
    total_steps = 3

    # ETAPA 1/3 - carregar paineis
    step_start = datetime.now()
    df_train, df_fit = _load_panels()
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"1/{total_steps} - carregar paineis",
        start_time=step_start,
        end_time=step_end,
        result=f"train={len(df_train)}, fit={len(df_fit)}",
    )

    # ETAPA 2/3 - drift global por feature
    step_start = datetime.now()
    bins_global, global_results = _compute_global_drift(df_train, df_fit)
    has_drift, n_alarme, n_investigar, n_atencao = _evaluate_global_drift(global_results)
    step_end = datetime.now()

    alarme_desc = ", ".join(
        f"{r['feature']} PSI={r.get('psi', 0):.3f}"
        for r in global_results
        if r.get("classificacao") == "alarme"
    )
    result_global = (
        f"features_analisadas={len(global_results)}, "
        f"features_em_alarme={n_alarme}"
        + (f" ({alarme_desc})" if alarme_desc else "")
        + f", features_em_investigacao={n_investigar}"
        + f", features_em_atencao={n_atencao}"
    )
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"2/{total_steps} - drift global por feature",
        start_time=step_start,
        end_time=step_end,
        result=result_global,
    )
    _log_drift_detail(
        logger=logger,
        features=global_results,
        has_drift=has_drift,
        n_alarme=n_alarme,
        n_investigar=n_investigar,
        n_atencao=n_atencao,
        timestamp=step_end.isoformat(timespec="seconds"),
    )

    # ETAPA 3/3 - drift por celula area_depto x destino
    step_start = datetime.now()
    cell_results = _compute_cell_drift(df_train, df_fit, bins_global)
    n_celulas = len(cell_results["celulas_analisadas"])
    n_insuf = cell_results["celulas_insuficientes"]
    n_alarme_cel = sum(
        1 for c in cell_results["celulas_analisadas"] if c.get("classificacao") == "alarme"
    )
    step_end = datetime.now()
    result_cel = (
        f"celulas_analisadas={n_celulas}, "
        f"celulas_insuficientes={n_insuf}, "
        f"celulas_em_alarme={n_alarme_cel}"
    )
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"3/{total_steps} - drift por celula area_depto x destino",
        start_time=step_start,
        end_time=step_end,
        result=result_cel,
    )
    _log_cell_detail(
        logger=logger,
        cell_results=cell_results,
        timestamp=step_end.isoformat(timespec="seconds"),
    )

    print(f"has_drift={has_drift} | features_em_alarme={n_alarme} | celulas_em_alarme={n_alarme_cel}")
    return has_drift


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os paineis de treino e fit selecionando apenas as colunas necessárias."""
    if not PANEL_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Painel de treino nao encontrado: {PANEL_TRAIN_PATH}")
    if not PANEL_SCORE_PATH.exists():
        raise FileNotFoundError(f"Painel de fit nao encontrado: {PANEL_SCORE_PATH}")

    import pyarrow.parquet as pq  # noqa: PLC0415

    train_schema_names = set(pq.read_schema(PANEL_TRAIN_PATH).names)
    fit_schema_names = set(pq.read_schema(PANEL_SCORE_PATH).names)

    train_needed = list(
        dict.fromkeys(
            [c for c in NUMERIC_FEATURE_MAP if c in train_schema_names]
            + [c for c in CATEGORICAL_FEATURES if c in train_schema_names]
            + [c for c in ["area_depto", "destino"] if c in train_schema_names]
        )
    )
    fit_needed = list(
        dict.fromkeys(
            [c for c in NUMERIC_FEATURE_MAP.values() if c in fit_schema_names]
            + [c for c in CATEGORICAL_FEATURES if c in fit_schema_names]
            + [c for c in ["area_depto", "destino"] if c in fit_schema_names]
        )
    )

    df_train = pd.read_parquet(PANEL_TRAIN_PATH, columns=train_needed)
    df_fit = pd.read_parquet(PANEL_SCORE_PATH, columns=fit_needed)
    return df_train, df_fit


def _compute_global_drift(
    df_train: pd.DataFrame,
    df_fit: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Calcula PSI, KS e JSD para todas as features monitoradas. Retorna bins e resultados."""
    results: list[dict[str, Any]] = []
    bins_global: dict[str, np.ndarray] = {}

    # features numéricas
    for col_train, col_fit in NUMERIC_FEATURE_MAP.items():
        if col_train not in df_train.columns or col_fit not in df_fit.columns:
            continue
        train_vals = df_train[col_train].to_numpy(dtype=float)
        fit_vals = df_fit[col_fit].to_numpy(dtype=float)
        psi, edges = _compute_psi_numeric(train_vals, fit_vals, DRIFT_PSI_BINS, DRIFT_PSI_LAPLACE_EPS_FACTOR)
        bins_global[col_train] = edges
        ks_stat = _compute_ks_stat(train_vals, fit_vals)
        cls = _classify_numeric(psi, ks_stat)
        results.append(
            {
                "feature": col_fit,
                "col_train": col_train,
                "metrica": "PSI+KS",
                "psi": round(psi, 6),
                "ks": round(ks_stat, 6),
                "jsd": None,
                "classificacao": cls,
            }
        )

    # features categóricas
    for col in CATEGORICAL_FEATURES:
        if col not in df_train.columns or col not in df_fit.columns:
            continue
        train_vals = df_train[col].astype(str).to_numpy()
        fit_vals = df_fit[col].astype(str).to_numpy()
        psi_cat, oov_cats = _compute_psi_categorical(train_vals, fit_vals, DRIFT_PSI_LAPLACE_EPS_FACTOR)
        jsd = _compute_jsd_categorical(train_vals, fit_vals)
        cls = _classify_categorical(psi_cat)
        if oov_cats:
            # Categorias OOV (presentes no fit, ausentes no treino) sao um sinal
            # adicional de drift estrutural; registra no logger de drift para
            # auditoria mesmo quando o PSI fica abaixo do threshold.
            get_drift_logger().warning(
                "drift_monitor: feature %s tem %d categoria(s) OOV no fit (amostra=%s)",
                col,
                len(oov_cats),
                oov_cats[:10],
            )
        results.append(
            {
                "feature": col,
                "col_train": col,
                "metrica": "PSI+JSD",
                "psi": round(psi_cat, 6),
                "ks": None,
                "jsd": round(jsd, 6),
                "classificacao": cls,
                "categorias_oov": oov_cats,
            }
        )

    return bins_global, results


def _compute_cell_drift(
    df_train: pd.DataFrame,
    df_fit: pd.DataFrame,
    bins_global: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Calcula drift por célula area_depto x destino reutilizando bins do treino global."""
    if "area_depto" not in df_train.columns or "destino" not in df_train.columns:
        return {"celulas_analisadas": [], "celulas_insuficientes": 0}
    if "area_depto" not in df_fit.columns or "destino" not in df_fit.columns:
        return {"celulas_analisadas": [], "celulas_insuficientes": 0}

    celulas_analisadas: list[dict[str, Any]] = []
    n_insuf = 0

    train_groups = df_train.groupby(["area_depto", "destino"], sort=False)
    fit_key_map: dict[tuple[str, str], pd.DataFrame] = {
        (str(k[0]), str(k[1])): g
        for k, g in df_fit.groupby(["area_depto", "destino"], sort=False)
    }

    for (area, dest), g_train in train_groups:
        key = (str(area), str(dest))
        g_fit = fit_key_map.get(key)

        if len(g_train) < DRIFT_MIN_CELULA or g_fit is None or len(g_fit) < DRIFT_MIN_CELULA:
            n_insuf += 1
            continue

        # PSI por feature numérica com bins globais
        psi_vals: list[float] = []
        for col_train, col_fit in NUMERIC_FEATURE_MAP.items():
            if col_train not in g_train.columns or col_fit not in g_fit.columns:
                continue
            edges = bins_global.get(col_train)
            if edges is None or len(edges) < 2:
                continue
            tv = g_train[col_train].to_numpy(dtype=float)
            fv = g_fit[col_fit].to_numpy(dtype=float)
            psi = _compute_psi_with_edges(tv, fv, edges, DRIFT_PSI_LAPLACE_EPS_FACTOR)
            psi_vals.append(psi)

        psi_medio = float(np.mean(psi_vals)) if psi_vals else 0.0
        cls = _classify_cell(psi_medio)
        celulas_analisadas.append(
            {
                "area_depto": str(area),
                "destino": str(dest),
                "n_train": int(len(g_train)),
                "n_fit": int(len(g_fit)),
                "psi_medio": round(psi_medio, 6),
                "classificacao": cls,
            }
        )

    return {"celulas_analisadas": celulas_analisadas, "celulas_insuficientes": n_insuf}


def _compute_psi_numeric(
    train_vals: np.ndarray,
    fit_vals: np.ndarray,
    n_bins: int,
    eps_factor: float,
) -> tuple[float, np.ndarray]:
    """Calcula PSI para feature numérica usando decis do treino como bordas de bins."""
    train_clean = train_vals[np.isfinite(train_vals)]
    fit_clean = fit_vals[np.isfinite(fit_vals)]

    if len(train_clean) == 0 or len(fit_clean) == 0:
        return 0.0, np.array([])

    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.nanpercentile(train_clean, quantiles))

    if len(edges) < 2:
        return 0.0, edges

    edges[0] = -np.inf
    edges[-1] = np.inf

    psi = _compute_psi_with_edges(train_clean, fit_clean, edges, eps_factor)
    return psi, edges


def _compute_psi_with_edges(
    train_vals: np.ndarray,
    fit_vals: np.ndarray,
    edges: np.ndarray,
    eps_factor: float,
) -> float:
    """Calcula PSI usando bordas de bins pré-computadas (reutilizável para células)."""
    train_clean = train_vals[np.isfinite(train_vals)]
    fit_clean = fit_vals[np.isfinite(fit_vals)]

    if len(train_clean) == 0 or len(fit_clean) == 0 or len(edges) < 2:
        return 0.0

    n_train = len(train_clean)
    n_fit = len(fit_clean)
    n_bins = len(edges) - 1

    p_counts, _ = np.histogram(train_clean, bins=edges)
    q_counts, _ = np.histogram(fit_clean, bins=edges)

    eps_p = eps_factor / (2.0 * n_train)
    eps_q = eps_factor / (2.0 * n_fit)

    p_i = (p_counts + eps_p) / (n_train + eps_p * n_bins)
    q_i = (q_counts + eps_q) / (n_fit + eps_q * n_bins)

    return float(np.sum((q_i - p_i) * np.log(q_i / p_i)))


def _compute_psi_categorical(
    train_vals: np.ndarray,
    fit_vals: np.ndarray,
    eps_factor: float,
) -> tuple[float, list[str]]:
    """Calcula PSI para feature categórica. Retorna PSI e lista de categorias OOV no fit."""
    train_cats, train_counts = np.unique(train_vals, return_counts=True)
    train_freq = dict(zip(train_cats.tolist(), train_counts.tolist()))

    fit_cats, fit_counts = np.unique(fit_vals, return_counts=True)
    fit_freq = dict(zip(fit_cats.tolist(), fit_counts.tolist()))

    oov_cats = [c for c in fit_freq if c not in train_freq]
    all_cats = list(train_freq.keys()) + oov_cats

    n_train = len(train_vals)
    n_fit = len(fit_vals)
    n_bins = len(all_cats)

    if n_train == 0 or n_fit == 0 or n_bins == 0:
        return 0.0, oov_cats

    eps_p = eps_factor / (2.0 * n_train)
    eps_q = eps_factor / (2.0 * n_fit)

    p_i = np.array([(train_freq.get(c, 0) + eps_p) for c in all_cats], dtype=float)
    p_i /= p_i.sum()

    q_i = np.array([(fit_freq.get(c, 0) + eps_q) for c in all_cats], dtype=float)
    q_i /= q_i.sum()

    psi = float(np.sum((q_i - p_i) * np.log(q_i / p_i)))
    return psi, oov_cats


def _compute_jsd_categorical(
    train_vals: np.ndarray,
    fit_vals: np.ndarray,
) -> float:
    """Calcula Jensen-Shannon Divergence para feature categórica."""
    train_cats, train_counts = np.unique(train_vals, return_counts=True)
    fit_cats, fit_counts = np.unique(fit_vals, return_counts=True)

    all_cats = list(set(train_cats.tolist()) | set(fit_cats.tolist()))
    if not all_cats:
        return 0.0

    train_freq = dict(zip(train_cats.tolist(), train_counts.tolist()))
    fit_freq = dict(zip(fit_cats.tolist(), fit_counts.tolist()))

    p = np.array([train_freq.get(c, 0) for c in all_cats], dtype=float)
    q = np.array([fit_freq.get(c, 0) for c in all_cats], dtype=float)

    n_p = p.sum()
    n_q = q.sum()
    if n_p == 0 or n_q == 0:
        return 0.0

    p = p / n_p
    q = q / n_q
    m = (p + q) / 2.0

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return (_kl(p, m) + _kl(q, m)) / 2.0


def _compute_ks_stat(train_vals: np.ndarray, fit_vals: np.ndarray) -> float:
    """Calcula estatística KS (D) entre treino e fit para feature numérica."""
    train_clean = train_vals[np.isfinite(train_vals)]
    fit_clean = fit_vals[np.isfinite(fit_vals)]
    if len(train_clean) == 0 or len(fit_clean) == 0:
        return 0.0
    result = ks_2samp(train_clean, fit_clean)
    return float(result.statistic)


def _classify_numeric(psi: float, ks: float) -> str:
    """Classifica feature numérica com base em PSI global e estatística KS."""
    if psi >= DRIFT_PSI_GLOBAL_ALARME or ks >= DRIFT_KS_ALARME:
        return "alarme"
    if psi >= DRIFT_PSI_GLOBAL_INVESTIGAR or ks >= DRIFT_KS_INVESTIGAR:
        return "investigar"
    if psi >= DRIFT_PSI_GLOBAL_ATENCAO or ks >= DRIFT_KS_ATENCAO:
        return "atencao"
    return "ok"


def _classify_categorical(psi: float) -> str:
    """Classifica feature categórica com base em PSI global."""
    if psi >= DRIFT_PSI_GLOBAL_ALARME:
        return "alarme"
    if psi >= DRIFT_PSI_GLOBAL_INVESTIGAR:
        return "investigar"
    if psi >= DRIFT_PSI_GLOBAL_ATENCAO:
        return "atencao"
    return "ok"


def _classify_cell(psi_medio: float) -> str:
    """Classifica célula area_depto x destino com base no PSI médio por feature."""
    if psi_medio >= DRIFT_PSI_CELULA_INVESTIGAR:
        return "alarme"
    if psi_medio >= DRIFT_PSI_CELULA_ATENCAO:
        return "atencao"
    return "ok"


def _evaluate_global_drift(
    results: list[dict[str, Any]],
) -> tuple[bool, int, int, int]:
    """Avalia se há drift global e retorna (has_drift, n_alarme, n_investigar, n_atencao)."""
    n_alarme = sum(1 for r in results if r.get("classificacao") == "alarme")
    n_investigar = sum(1 for r in results if r.get("classificacao") == "investigar")
    n_atencao = sum(1 for r in results if r.get("classificacao") == "atencao")
    has_drift = n_alarme > 0
    return has_drift, n_alarme, n_investigar, n_atencao


def _log_drift_detail(
    logger: Any,
    features: list[dict[str, Any]],
    has_drift: bool,
    n_alarme: int,
    n_investigar: int,
    n_atencao: int,
    timestamp: str,
) -> None:
    """Registra registro de detalhe global no drift_monitor.jsonl para leitura pelo dashboard."""
    record = {
        "tipo": "detalhe_global",
        "timestamp": timestamp,
        "has_drift": has_drift,
        "n_alarme": n_alarme,
        "n_investigar": n_investigar,
        "n_atencao": n_atencao,
        "features": [
            {k: v for k, v in f.items() if k != "categorias_oov"}
            for f in features
        ],
    }
    logger.info(json.dumps(record, ensure_ascii=True))


def _log_cell_detail(
    logger: Any,
    cell_results: dict[str, Any],
    timestamp: str,
) -> None:
    """Registra registro de detalhe por célula no drift_monitor.jsonl para leitura pelo dashboard."""
    record = {
        "tipo": "detalhe_celulas",
        "timestamp": timestamp,
        "celulas_insuficientes": cell_results.get("celulas_insuficientes", 0),
        "celulas": cell_results.get("celulas_analisadas", []),
    }
    logger.info(json.dumps(record, ensure_ascii=True))


if __name__ == "__main__":
    main()
