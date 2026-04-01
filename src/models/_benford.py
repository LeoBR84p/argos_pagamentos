import json
import getpass
import os
import socket
from datetime import datetime
from pathlib import Path
from typing import Any
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import chi2
from tqdm import tqdm

from config import BENFORD_CRITERIA, BENFORD_MIN, END_SCORE, START_TRAIN
from helpers import get_general_logger, log_execution_event, _format_brl_series
from paths import (
    BENFORD_META_PATH,
    BENFORD_OUTPUT_CSV_PATH,
    BENFORD_OUTPUT_PARQUET_PATH,
    BENFORD_RESULT_JSON_PATH,
    PANEL_SCORE_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
)

OOV_LABEL = "OOV"
GERAL_LABEL = "GERAL"
__version__ = "1.0.0"


def main() -> None:
    """Executa o fluxo principal deste modulo."""
    logger = get_general_logger(__file__)
    total_steps = 6
    panel_paths = [PANEL_TRAIN_PATH, PANEL_TEST_PATH, PANEL_SCORE_PATH]
    missing_paths = [str(path) for path in panel_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Arquivos de painel não encontrados para Benford: " + ", ".join(missing_paths)
        )

    with tqdm(total=total_steps, desc="Pipeline Benford", unit="etapa") as pbar:
        step_start = datetime.now()
        train_df = _load_and_filter_period(panel_paths)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar e filtrar base",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_periodo={len(train_df)}",
        )
        pbar.update(1)

        print(f"Período: {START_TRAIN} a {END_SCORE}")
        print(f"Registros no período: {len(train_df):,}")

        step_start = datetime.now()
        benford_df = _prepare_benford_base(train_df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - preparar base benford e extrair digitos",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_validos={len(benford_df)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        print("Calculando frequências por objeto_type e tipo_teste...")
        result_rows, benford_results = _compute_all_benford_outputs(benford_df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - calcular frequencias por grupo",
            start_time=step_start,
            end_time=step_end,
            result=f"linhas_resultado={len(result_rows)}; grupos_json={len(benford_results)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        result_df = _build_output_dataframe(result_rows)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - consolidar dataframe final",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_output={len(result_df)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        _save_tabular_outputs(result_df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - gravar csv e parquet",
            start_time=step_start,
            end_time=step_end,
            result=f"csv={BENFORD_OUTPUT_CSV_PATH.name}; parquet={BENFORD_OUTPUT_PARQUET_PATH.name}",
        )
        pbar.update(1)

        step_start = datetime.now()
        _save_json_results(benford_results)
        benford_meta = _build_geral_chi2_meta(benford_results, panel_paths)
        _save_meta_result(benford_meta)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"6/{total_steps} - gravar resultado json",
            start_time=step_start,
            end_time=step_end,
            result=(
                f"json={BENFORD_RESULT_JSON_PATH.name}; meta={BENFORD_META_PATH.name}; "
                f"grupos={len(benford_results)}"
            ),
        )
        pbar.update(1)

    print(f"Conclusão: {len(result_df):,} linhas de frequências Benford geradas")


def _load_and_filter_period(panel_paths: list[Path]) -> pd.DataFrame:
    """Executa a rotina load and filter period da etapa."""
    frames = [pd.read_parquet(path) for path in panel_paths]
    df = pd.concat(frames, axis=0, ignore_index=True)
    needed_cols = {"emp", "area_depto", "destino", "data_lancto", "mont_mi"}
    missing_cols = [col for col in needed_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes no parquet: {missing_cols}")

    df = df.loc[:, ["emp", "area_depto", "destino", "data_lancto", "mont_mi"]].copy()
    df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce")

    start_dt = pd.to_datetime(START_TRAIN)
    end_dt = pd.to_datetime(END_SCORE)
    mask = (df["data_lancto"] >= start_dt) & (df["data_lancto"] <= end_dt)
    return df.loc[mask].copy()


def _prepare_benford_base(df: pd.DataFrame) -> pd.DataFrame:
    """Executa a rotina prepare benford base da etapa."""
    out = df.copy()
    out["emp"] = out["emp"].astype("string").fillna(OOV_LABEL)
    out["area_depto"] = out["area_depto"].astype("string").fillna(OOV_LABEL)
    out["destino"] = out["destino"].astype("string").fillna(OOV_LABEL)

    out["mont_mi"] = pd.to_numeric(out["mont_mi"], errors="coerce")
    out = out.dropna(subset=["mont_mi"])
    out = out.loc[out["mont_mi"] != 0].copy()

    out["first_digit"] = out["mont_mi"].apply(_get_first_digit)
    out["second_digit"] = out["mont_mi"].apply(_get_second_digit)
    out["first_two_digits"] = out["mont_mi"].apply(_get_first_two_digits)
    out = out.dropna(subset=["first_digit", "second_digit", "first_two_digits"]).copy()
    return out


def _compute_all_benford_outputs(df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Executa a rotina compute all benford outputs da etapa."""
    tests = {
        "1": (list(range(1, 10)), _benford_first_digit_expected(), "first_digit"),
        "2": (list(range(0, 10)), _benford_second_digit_expected(), "second_digit"),
        "12": (list(range(10, 100)), _benford_first_second_digits_expected(), "first_two_digits"),
    }

    output_rows: list[dict[str, Any]] = []
    json_results: dict[str, Any] = {}

    # geral
    geral = pd.DataFrame({
        "emp": df["emp"],
        "objeto": GERAL_LABEL,
    })
    rows_geral, json_geral = _compute_for_object_type(df, geral, "geral", tests)
    output_rows.extend(rows_geral)
    json_results.update(json_geral)

    # area_depto com OOV para grupos raros (frequência global no conjunto unido)
    area_bucket = _bucket_low_frequency_global(df, "area_depto", BENFORD_MIN, OOV_LABEL)
    areas = pd.DataFrame({
        "emp": df["emp"],
        "objeto": area_bucket,
    })
    rows_area, json_area = _compute_for_object_type(df, areas, "area_depto", tests)
    output_rows.extend(rows_area)
    json_results.update(json_area)

    # destino com OOV para grupos raros (frequência global no conjunto unido)
    destino_bucket = _bucket_low_frequency_global(df, "destino", BENFORD_MIN, OOV_LABEL)
    destinos = pd.DataFrame({
        "emp": df["emp"],
        "objeto": destino_bucket,
    })
    rows_dest, json_dest = _compute_for_object_type(df, destinos, "destino", tests)
    output_rows.extend(rows_dest)
    json_results.update(json_dest)

    return output_rows, json_results


def _bucket_low_frequency_global(
    df: pd.DataFrame,
    column: str,
    min_occurrences: int,
    oov_label: str,
) -> pd.Series:
    """Agrupa em OOV valores com menos de `min_occurrences` no conjunto global."""
    base = df[[column]].copy()
    counts = (
        base.groupby([column], dropna=False, observed=False)
        .size()
        .rename("n")
        .reset_index()
    )

    keep = counts.loc[counts["n"] >= int(min_occurrences), [column]].copy()
    keep["_keep"] = True

    merged = base.merge(keep, on=[column], how="left")
    values = base[column].astype("string").fillna(oov_label)
    mask = merged["_keep"].fillna(False).astype(bool)
    # Evita comportamento inconsistente de where() com StringDtype em algumas versões do pandas.
    resolved = np.where(mask.to_numpy(), values.astype(str).to_numpy(), oov_label)
    return pd.Series(resolved, index=values.index, dtype="string")


def _compute_for_object_type(
    base_df: pd.DataFrame,
    object_df: pd.DataFrame,
    object_type: str,
    tests: dict[str, tuple[list[int], dict[int, float], str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Executa a rotina compute for object type da etapa."""
    work = pd.DataFrame(
        {
            "emp": object_df["emp"].astype("string").fillna(OOV_LABEL),
            "objeto": object_df["objeto"].astype("string").fillna(OOV_LABEL),
            "first_digit": base_df["first_digit"],
            "second_digit": base_df["second_digit"],
            "first_two_digits": base_df["first_two_digits"],
        }
    )

    rows: list[dict[str, Any]] = []
    json_results: dict[str, Any] = {}

    for (emp, objeto), grp in work.groupby(["emp", "objeto"], dropna=False, observed=False):
        n_grp = len(grp)
        if n_grp == 0:
            continue

        group_key = f"{emp}|{object_type}|{objeto}"
        json_results[group_key] = {
            "emp": str(emp),
            "objeto_type": str(object_type),
            "objeto": str(objeto),
            "n_lancamentos": int(n_grp),
            "tests": {},
        }

        for tipo_teste, (digits, expected_map, source_col) in tests.items():
            counts = grp[source_col].value_counts(dropna=True)

            freq_real = np.array([float(counts.get(dig, 0)) / float(n_grp) for dig in digits], dtype=np.float64)
            freq_esp = np.array([float(expected_map[dig]) for dig in digits], dtype=np.float64)

            for dig, fr, fe in zip(digits, freq_real, freq_esp):
                rows.append(
                    {
                        "emp": str(emp),
                        "objeto_type": str(object_type),
                        "objeto": str(objeto),
                        "tipo_teste": str(tipo_teste),
                        "digito": str(dig),
                        "freq_real": float(fr),
                        "freq_esperada": float(fe),
                    }
                )

            chi2_calc = float(np.sum(((freq_real - freq_esp) ** 2) / freq_esp) * n_grp)
            df_deg = int(len(digits) - 1)
            mad = float(np.mean(np.abs(freq_real - freq_esp)))

            json_results[group_key]["tests"][str(tipo_teste)] = {
                "tipo_teste": int(tipo_teste),
                "df": df_deg,
                "calc_x2": chi2_calc,
                "x2_0.01": float(chi2.ppf(0.99, df_deg)),
                "x2_0.05": float(chi2.ppf(0.95, df_deg)),
                "mad": mad,
                "mad_result": _evaluate_mad(mad, int(tipo_teste)),
            }

    return rows, json_results


def _build_output_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Constrói DataFrame final no schema operacional do Benford."""
    columns = [
        "emp",
        "objeto_type",
        "objeto",
        "tipo_teste",
        "digito",
        "freq_real",
        "freq_esperada",
    ]
    out = pd.DataFrame(rows, columns=columns)

    for cat_col in ["emp", "objeto_type", "objeto", "tipo_teste", "digito"]:
        out[cat_col] = out[cat_col].astype("category")
    out["freq_real"] = out["freq_real"].astype("float64")
    out["freq_esperada"] = out["freq_esperada"].astype("float64")
    return out


def _save_tabular_outputs(result_df: pd.DataFrame) -> None:
    """Executa a rotina save tabular outputs da etapa."""
    BENFORD_OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    csv_df = result_df.copy()
    fixed_format_columns = {"freq_real", "freq_esperada"}
    shap_columns = [col for col in csv_df.columns if col.lower().startswith("shap")]
    columns_to_format = [
        col for col in csv_df.columns if col in fixed_format_columns or col in shap_columns
    ]
    for col in columns_to_format:
        csv_df[col] = _format_brl_series(csv_df[col])

    csv_df.to_csv(
        BENFORD_OUTPUT_CSV_PATH,
        sep=";",
        encoding="utf-8",
        index=False,
    )

    table = pa.Table.from_pandas(result_df, preserve_index=False)
    pq.write_table(table, BENFORD_OUTPUT_PARQUET_PATH, compression="snappy")


def _save_json_results(benford_results: dict[str, Any]) -> None:
    """Executa a rotina save json results da etapa."""
    BENFORD_RESULT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENFORD_RESULT_JSON_PATH, "w", encoding="utf-8") as fp:
        json.dump(benford_results, fp, indent=2, ensure_ascii=False)


def _build_geral_chi2_meta(benford_results: dict[str, Any], panel_paths: list[Path]) -> dict[str, Any]:
    """Monta meta Benford com resultados de qui-quadrado do objeto_type geral."""
    geral_by_emp: dict[str, dict[str, Any]] = {}

    for group_key, payload in benford_results.items():
        if not isinstance(payload, dict):
            continue
        if payload.get("objeto_type") != "geral":
            continue
        if payload.get("objeto") != GERAL_LABEL:
            continue

        emp = str(payload.get("emp", ""))
        tests = payload.get("tests", {})
        if not isinstance(tests, dict):
            tests = {}

        chi2_tests: dict[str, Any] = {}
        for test_id in ("1", "2", "12"):
            test_payload = tests.get(test_id, {})
            if not isinstance(test_payload, dict):
                test_payload = {}

            chi2_tests[test_id] = {
                "tipo_teste": int(test_payload.get("tipo_teste", int(test_id))),
                "df": int(test_payload.get("df", 0)),
                "calc_x2": float(test_payload.get("calc_x2", 0.0)),
                "x2_0.01": float(test_payload.get("x2_0.01", 0.0)),
                "x2_0.05": float(test_payload.get("x2_0.05", 0.0)),
            }

        geral_by_emp[emp] = {
            "group_key": str(group_key),
            "n_lancamentos": int(payload.get("n_lancamentos", 0)),
            "chi2_tests": chi2_tests,
        }

    return {
        "model_type": "BENFORD",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_files": {
            "train": str(panel_paths[0]),
            "test": str(panel_paths[1]),
            "score": str(panel_paths[2]),
        },
        "output_files": {
            "csv": str(BENFORD_OUTPUT_CSV_PATH),
            "parquet": str(BENFORD_OUTPUT_PARQUET_PATH),
            "json": str(BENFORD_RESULT_JSON_PATH),
            "meta": str(BENFORD_META_PATH),
        },
        "parameters": {
            "start_train": str(START_TRAIN),
            "end_score": str(END_SCORE),
            "benford_min": int(BENFORD_MIN),
            "criteria": BENFORD_CRITERIA,
        },
        "geral_chi2": {
            "emp_count": int(len(geral_by_emp)),
            "by_emp": geral_by_emp,
        },
        "geral_by_emp": geral_by_emp,
    }


def _save_meta_result(meta_payload: dict[str, Any]) -> None:
    """Salva metadados consolidados do processamento Benford."""
    BENFORD_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENFORD_META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta_payload, fp, ensure_ascii=False, indent=2)


def _get_first_digit(value: Any) -> int | None:
    """Extrai o primeiro digito significativo positivo de um valor monetario."""
    try:
        num = abs(float(value))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num) or num <= 0.0:
        return None
    text = f"{num:.15g}"
    digits = [ch for ch in text if ch.isdigit()]
    for ch in digits:
        if ch != "0":
            return int(ch)
    return None


def _get_second_digit(value: Any) -> int | None:
    """Extrai o segundo digito significativo de um valor monetario."""
    try:
        num = abs(float(value))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num) or num <= 0.0:
        return None
    text = f"{num:.15g}"
    digits = [ch for ch in text if ch.isdigit()]
    significant: list[str] = []
    for ch in digits:
        if ch != "0" or significant:
            significant.append(ch)
        if len(significant) >= 2:
            return int(significant[1])
    return None


def _get_first_two_digits(value: Any) -> int | None:
    """Extrai os dois primeiros digitos significativos de um valor monetario."""
    try:
        num = abs(float(value))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(num) or num <= 0.0:
        return None
    text = f"{num:.15g}"
    digits = [ch for ch in text if ch.isdigit()]
    significant: list[str] = []
    for ch in digits:
        if ch != "0" or significant:
            significant.append(ch)
        if len(significant) >= 2:
            return int(significant[0] + significant[1])
    return None


def _benford_first_digit_expected() -> dict[int, float]:
    """Retorna frequencias esperadas de Benford para o primeiro digito."""
    return {d: float(np.log10(1.0 + 1.0 / d)) for d in range(1, 10)}


def _benford_second_digit_expected() -> dict[int, float]:
    """Retorna frequencias esperadas de Benford para o segundo digito."""
    probs: dict[int, float] = {}
    for d2 in range(0, 10):
        p = 0.0
        for d1 in range(1, 10):
            p += float(np.log10(1.0 + 1.0 / (10 * d1 + d2)))
        probs[d2] = p
    return probs


def _benford_first_second_digits_expected() -> dict[int, float]:
    """Retorna frequencias esperadas de Benford para os dois primeiros digitos."""
    return {n: float(np.log10(1.0 + 1.0 / n)) for n in range(10, 100)}


def _evaluate_mad(mad: float, tipo_teste: int) -> str:
    """Classifica o MAD segundo os criterios configurados para o tipo de teste."""
    criteria_key = f"tipo_teste_{int(tipo_teste)}"
    ranges = BENFORD_CRITERIA.get(criteria_key, [])
    if not isinstance(ranges, list):
        return "Sem criterio"

    mad_value = float(mad)
    for item in ranges:
        if not isinstance(item, dict):
            continue
        min_v = float(item.get("min", float("-inf")))
        max_v = float(item.get("max", float("inf")))
        if mad_value > min_v and mad_value <= max_v:
            return str(item.get("resultado", "Sem criterio"))
    return "Atípico"


if __name__ == "__main__":
    main()


