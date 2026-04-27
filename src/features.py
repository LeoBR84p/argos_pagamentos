import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from config import (
    DOC_AUTO,
    END_FIT,
    END_TRAIN,
    IQR_MULTIPLIER_LOWER_BOUND,
    IQR_MULTIPLIER_UPPER_BOUND,
    RANDOM_SEED,
    START_FIT,
    START_TRAIN,
    VAL_TO_TRAIN_RATIO,
    WINSOR_CLIP,
)
from helpers import get_general_logger, log_execution_event
from paths import BASE_USERS, DICT_IQR_PATH, INPUT_DIR, PANEL_SCORE_PATH, PANEL_TEST_PATH, PANEL_TRAIN_PATH, PROCESSED_DIR, RULER_PATH

TRAIN_COLS = [
    "id", "emp", "destino", "data_lancto", "no_doc", "mont_mi_w", "mont_mi_wz",
    "tipo_doc", "tipo_doc_hot", "area_depto", "sin_data", "cos_data",
    "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

FIT_COLS = [
    "id", "emp", "destino", "data_lancto", "no_doc", "mont_mi", "mont_mi_z",
    "tipo_doc", "tipo_doc_hot", "area_depto", "sin_data", "cos_data",
    "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

LOGGER = get_general_logger(__file__)

FLOAT32_COLS = {"tipo_doc_hot", "sin_data", "cos_data", "dias_ultimo", "e_primeiro"}
FLOAT64_COLS = {"mont_mi", "mont_mi_z", "mont_mi_w", "mont_mi_wz", "log1p_var_median_3m"}
CATEGORY_COLS = {"emp", "tipo_doc", "area_depto", "destino"}
STRING_COLS = {"id", "no_doc"}


def _resolve_source_path() -> Path:
    """Retorna o parquet principal no padrão sap_fbl1n_{START_TRAIN}_{END_FIT}.parquet."""
    preferred = INPUT_DIR / f"sap_fbl1n_{START_TRAIN}_{END_FIT}.parquet"
    if preferred.exists():
        return preferred
    raise FileNotFoundError(
        f"Arquivo de entrada não encontrado: {preferred}. "
        "Gere o parquet no padrão sap_fbl1n_{START_TRAIN}_{END_FIT}.parquet antes de rodar features.py"
    )

def main() -> None:
    """Executa o fluxo principal deste modulo."""
    logger = get_general_logger(__file__)
    total_steps = 5
    source_path = _resolve_source_path()
    logger.info("Lendo base de entrada: %s", source_path)
    with tqdm(total=total_steps, desc="Pipeline features", unit="etapa") as pbar:
        step_start = datetime.now()
        df = load_data(source_path)
        users_df = _load_base_users(BASE_USERS)
        df = _attach_area_depto_from_users(df, users_df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar base",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lidos={len(df)}",
        )
        pbar.set_postfix_str(f"base={len(df):,} linhas")
        pbar.update(1)

        step_start = datetime.now()
        dias_lookup = _build_days_since_last_lookup(df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - construir lookup dias_ultimo",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lookup={len(dias_lookup)}",
        )
        pbar.set_postfix_str("lookup dias_ultimo")
        pbar.update(1)

        step_start = datetime.now()
        var_3m_lookup = _build_log1p_var_median_3m_lookup(df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - construir lookup log1p_var_median_3m",
            start_time=step_start,
            end_time=step_end,
            result=f"registros_lookup={len(var_3m_lookup)}",
        )
        pbar.set_postfix_str("lookup log1p_var_median_3m")
        pbar.update(1)

        step_start = datetime.now()
        train_path = build_train(df, dias_lookup, var_3m_lookup)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - gerar train e test",
            start_time=step_start,
            end_time=step_end,
            result=f"train_parquet={PANEL_TRAIN_PATH.exists()}; test_parquet={PANEL_TEST_PATH.exists()}",
        )
        pbar.update(1)

        step_start = datetime.now()
        score_path = build_score(df, dias_lookup, var_3m_lookup)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - gerar score",
            start_time=step_start,
            end_time=step_end,
            result=f"score_parquet={PANEL_SCORE_PATH.exists()}",
        )
        pbar.update(1)

    print("Pipeline de features concluído.")
    print(f"Train/Test gerado a partir de: {train_path}")
    print(f"Score gerado em: {score_path}")

# ler os dados de input em parquet
def load_data(path: Path) -> pd.DataFrame:
    """Executa a rotina load data da etapa."""
    source_path = Path(path)
    table = pq.read_table(source_path)
    return table.to_pandas()


def _load_base_users(path: Path) -> pd.DataFrame:
    """Carrega a base de usuarios para mapear area_depto por vigencia temporal."""
    required = ["userid", "area_depto", "valid_until"]
    table = pq.read_table(Path(path), columns=required)
    users_df = table.to_pandas()
    missing = [c for c in required if c not in users_df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes em base_users: {missing}")
    users_df = users_df[required].copy()
    users_df["userid"] = users_df["userid"].astype("string")
    users_df["area_depto"] = users_df["area_depto"].astype("string")
    users_df["valid_until"] = pd.to_datetime(users_df["valid_until"], errors="coerce")
    users_df = users_df.dropna(subset=["userid", "valid_until"]).sort_values(["userid", "valid_until"])
    return users_df.reset_index(drop=True)


def _resolve_area_depto_for_user_dates(base: pd.DataFrame, users_df: pd.DataFrame) -> pd.Series:
    """Mapeia area_depto por user2 e data_lancto escolhendo o valid_until mais recente entre anterior/posterior."""
    source = base[["user2", "data_lancto"]].copy()
    source["_row_id"] = np.arange(len(source))
    source["user2"] = source["user2"].astype("string")
    source["data_lancto"] = pd.to_datetime(source["data_lancto"], errors="coerce")
    source = source.dropna(subset=["user2", "data_lancto"]).sort_values(["data_lancto", "user2", "_row_id"])
    source["user2"] = source["user2"].astype(str)
    if source.empty:
        return pd.Series(pd.NA, index=base.index, dtype="string")

    users = users_df.rename(columns={"userid": "user2"}).sort_values(["valid_until", "user2"])
    users = users.dropna(subset=["user2", "valid_until"])
    users["user2"] = users["user2"].astype(str)

    merged_forward = pd.merge_asof(
        source,
        users,
        left_on="data_lancto",
        right_on="valid_until",
        by="user2",
        direction="forward",
        allow_exact_matches=True,
    )
    merged_backward = pd.merge_asof(
        source,
        users,
        left_on="data_lancto",
        right_on="valid_until",
        by="user2",
        direction="backward",
        allow_exact_matches=True,
    )

    selected = merged_forward["area_depto"].astype("string")
    fill_mask = selected.isna()
    if fill_mask.any():
        selected.loc[fill_mask] = merged_backward.loc[fill_mask, "area_depto"].astype("string")

    area = pd.Series(pd.NA, index=base.index, dtype="string")
    area.iloc[source["_row_id"].to_numpy()] = selected.to_numpy()
    return area


def _attach_area_depto_from_users(df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
    """Cria/normaliza area_depto usando user2 e base_users, com fallback AUTO."""
    out = df.copy()
    if "user2" not in out.columns:
        out["area_depto"] = "AUTO"
        return out

    user_col = out["user2"].astype("string").str.strip()
    user_col = user_col.mask(user_col == "", pd.NA)
    out["user2"] = user_col

    used_users = set(user_col.dropna().unique().tolist())
    if used_users:
        users_df = users_df[users_df["userid"].isin(used_users)].copy()

    resolved = _resolve_area_depto_for_user_dates(out, users_df)
    out["area_depto"] = resolved
    out = _fill_area_depto(out)
    return out


def _save_standardization_ruler(path: Path, ruler: dict[str, dict[str, float]]) -> None:
    """Salva a regua de padronizacao (media e desvio) das features numericas."""
    payload = {
        feature: {
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
        }
        for feature, stats in ruler.items()
    }
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _load_standardization_ruler(path: Path) -> dict[str, dict[str, float]]:
    """Carrega a regua de padronizacao utilizada na etapa de score."""
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    return {
        feature: {
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
        }
        for feature, stats in payload.items()
    }


def _save_iqr_dictionary(
    path: Path,
    df: pd.DataFrame,
    multiplier_upper_bound: float,
    multiplier_lower_bound: float,
) -> None:
    """Salva o dicionario IQR por combinacao de destino e area_depto."""
    required = ["area_depto", "destino", "mont_mi_w"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes para dict_iqr: {missing}")

    ref = df[["area_depto", "destino", "mont_mi_w"]].copy()
    ref["area_depto"] = ref["area_depto"].astype(str)
    ref["destino"] = ref["destino"].astype(str)
    ref["mont_mi_w"] = pd.to_numeric(ref["mont_mi_w"], errors="coerce")
    ref = ref.dropna(subset=["mont_mi_w"])

    grouped = ref.groupby(["area_depto", "destino"], dropna=False, observed=False)["mont_mi_w"]
    stats_df = grouped.agg(
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
        avg="mean",
        median="median",
        n_obs="count",
        n_unique_mont_mi="nunique",
    ).reset_index()
    stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
    stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier_lower_bound) * stats_df["iqr"])
    stats_df["lower_bound"] = stats_df["lower_bound"].clip(lower=0.0)
    stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier_upper_bound) * stats_df["iqr"])

    stats_df["n_obs"] = pd.to_numeric(stats_df["n_obs"], errors="coerce").fillna(0).astype("int64")
    stats_df["n_unique_mont_mi"] = (
        pd.to_numeric(stats_df["n_unique_mont_mi"], errors="coerce").fillna(0).astype("int64")
    )

    # Auditoria estatistica: grupos com IQR=0 ou amostragem pequena (n<10) tem
    # estimativas de quartis instaveis. Registra em log para visibilidade — o
    # consumidor (_iqr.py) ja exclui IQR<=0 do criterio de atipico.
    n_iqr_zero = int((stats_df["iqr"] == 0).sum())
    n_low_volume = int(((stats_df["n_obs"] < 10) & (stats_df["iqr"] > 0)).sum())
    if n_iqr_zero > 0 or n_low_volume > 0:
        LOGGER.warning(
            "dict_iqr: %d grupos com IQR=0 (atipicos suprimidos) e %d grupos com n<10 (IQR potencialmente instavel)",
            n_iqr_zero,
            n_low_volume,
        )

    rows = stats_df[
        [
            "area_depto",
            "destino",
            "iqr",
            "lower_bound",
            "upper_bound",
            "avg",
            "median",
            "n_obs",
            "n_unique_mont_mi",
        ]
    ].to_dict(orient="records")

    payload = {
        "feature": "mont_mi_w",
        "period": {
            "start_train": START_TRAIN,
            "end_train": END_TRAIN,
        },
        "iqr_multiplier_upper_bound": float(multiplier_upper_bound),
        "iqr_multiplier_lower_bound": float(multiplier_lower_bound),
        "rows": rows,
    }
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _build_days_since_last_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Constroi o lookup de dias desde o ultimo lancamento por grupo."""
    ref = df[["id", "area_depto", "destino", "data_lancto", "no_doc"]].copy()
    ref = _fill_area_depto(ref)
    ref["destino"] = ref["destino"].astype("string").fillna("AUTO")
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])
    ref = ref.sort_values(["area_depto", "destino", "data_lancto", "no_doc"]).copy()

    prev_date = ref.groupby(["area_depto", "destino"], dropna=False, observed=False)["data_lancto"].shift(1)
    ref["dias_ultimo"] = (ref["data_lancto"] - prev_date).dt.days.astype("float32")
    ref["e_primeiro"] = prev_date.isna().astype("float32")

    return ref[["id", "dias_ultimo", "e_primeiro"]]


def _build_log1p_var_median_3m_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Constroi o lookup de variacao log1p em relacao a mediana movel de 3 meses."""
    ref = df[["id", "area_depto", "destino", "data_lancto", "no_doc", "mont_mi"]].copy()
    ref = _fill_area_depto(ref)
    ref["destino"] = ref["destino"].astype("string").fillna("AUTO")
    ref["data_lancto"] = pd.to_datetime(ref["data_lancto"])

    # Janela temporal de ~3 meses (92 dias) por (area_depto, destino).
    def _calc_group_variation(grp: pd.DataFrame) -> pd.DataFrame:
        """Calcula a variacao log1p de montante em relacao a mediana historica do grupo."""
        g = grp.sort_values(["data_lancto", "no_doc"]).copy()
        g["mont_mi"] = pd.to_numeric(g["mont_mi"], errors="coerce")
        rolling_median = (
            g.set_index("data_lancto")["mont_mi"]
            .rolling(window="92D", min_periods=1)
            .median()
        )
        # Alinha por posicao para evitar mismatch de indice entre g e rolling_median.
        rolling_values = rolling_median.to_numpy(dtype=np.float64, copy=False)
        mont_values = g["mont_mi"].to_numpy(dtype=np.float64, copy=False)
        denom = np.where(rolling_values == 0.0, np.nan, rolling_values)
        ratio = mont_values / denom
        g["log1p_var_median_3m"] = np.sign(ratio) * np.log1p(np.abs(ratio))
        return g[["id", "log1p_var_median_3m"]]

    grouped = ref.groupby(["area_depto", "destino"], dropna=False, sort=False, observed=False)[
        ["id", "data_lancto", "no_doc", "mont_mi"]
    ]
    var_lookup = grouped.apply(_calc_group_variation)
    if isinstance(var_lookup, pd.DataFrame):
        var_lookup = var_lookup.reset_index(drop=True)
    else:
        var_lookup = pd.DataFrame(columns=["id", "log1p_var_median_3m"])

    return var_lookup


def _filter_and_save(
    df: pd.DataFrame,
    date_from: str,
    date_to: str,
    cols: list[str],
    out_name: str,
) -> Path:
    """Filtra por período, seleciona colunas e grava parquet com snappy."""
    mask = (df["data_lancto"] >= pd.Timestamp(date_from)) & (df["data_lancto"] <= pd.Timestamp(date_to))
    subset = df.loc[mask, [c for c in cols if c in df.columns]].reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / out_name

    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("%s: %s registros -> %s", out_name, f"{len(subset):,}", out_path)
    return out_path


def _add_cyclical_date(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona sin_data e cos_data — codificação cíclica do dia do ano.

    Transforma data_lancto em duas features contínuas que preservam a
    ciclicidade anual: valores de 1 jan e 31 dez ficam próximos no espaço.

    sin_data = sin(2π * day_of_year / 365)
    cos_data = cos(2π * day_of_year / 365)
    """
    day_of_year = pd.to_datetime(df["data_lancto"]).dt.day_of_year.astype("float64")
    angle = 2 * np.pi * day_of_year / 365.0
    df["sin_data"] = np.sin(angle)
    df["cos_data"] = np.cos(angle)
    return df


def _fill_area_depto(df: pd.DataFrame) -> pd.DataFrame:
    """Substitui area_depto vazio ou string vazia por 'AUTO', tratando como categoria legítima."""
    col = df["area_depto"].astype(object)  # garante tipo object para comparação
    df["area_depto"] = col.where(
        col.notna() & (col.str.strip() != ""),
        other="AUTO",
    )
    return df


def _add_tipo_doc_hot(df: pd.DataFrame) -> pd.DataFrame:
    """Cria coluna hot-encoded tipo_doc_hot: 1 se tipo_doc está em DOC_AUTO, 0 caso contrário."""
    df["tipo_doc"] = df["tipo_doc"].astype(str).str.strip().str.upper()
    df["tipo_doc_hot"] = df["tipo_doc"].isin(DOC_AUTO).astype("float32")
    return df


def _windsorize_series(s: pd.Series, lower_quantile: float = WINSOR_CLIP, upper_quantile: float = (1 - WINSOR_CLIP)) -> pd.Series:
    """Aplica winsorização a uma série, limitando pelos quantis informados."""
    lower = s.quantile(lower_quantile)
    upper = s.quantile(upper_quantile)
    return s.clip(lower=lower, upper=upper)


def _add_winsorized_column(
    df: pd.DataFrame,
    column: str = "mont_mi",
    lower_quantile: float = WINSOR_CLIP,
    upper_quantile: float = 1 - WINSOR_CLIP,
) -> pd.DataFrame:
    """Adiciona coluna winsorizada ({column}_w) calculada exclusivamente sobre df.

    A winsorização é aplicada independentemente por (area_depto, destino),
    de modo que os quantis de corte são calculados e aplicados por grupo.
    Os limites são derivados apenas dos dados presentes em df (período de treino).
    """
    df = df.copy()
    df = _fill_area_depto(df)
    df["destino"] = df["destino"].astype("string").fillna("AUTO")
    winsorized = pd.Series(index=df.index, dtype="float64")

    grouped = df.groupby(["area_depto", "destino"], dropna=False, observed=False)
    for (area_depto, destino), subset_df in grouped:
        mask = subset_df.index
        grupo: pd.Series = subset_df[column].dropna()
        if grupo.empty:
            continue
        lower_val = float(grupo.quantile(lower_quantile))
        upper_val = float(grupo.quantile(upper_quantile))
        winsorized.loc[mask] = (
            subset_df[column].clip(lower=lower_val, upper=upper_val).astype("float64")
        )
        LOGGER.info(
            "winsor area_depto=%s destino=%s: n=%s | corte [%.2f, %.2f]",
            area_depto,
            destino,
            f"{len(subset_df):,}",
            lower_val,
            upper_val,
        )

    df[f"{column}_w"] = winsorized
    return df


def _apply_output_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Força tipagem final dos painéis antes da serialização parquet."""
    out = df.copy()
    if "data_lancto" in out.columns:
        out["data_lancto"] = pd.to_datetime(out["data_lancto"], errors="coerce").astype("datetime64[ms]")

    for col in STRING_COLS.intersection(out.columns):
        out[col] = out[col].astype("string")

    for col in CATEGORY_COLS.intersection(out.columns):
        out[col] = out[col].astype("string")
        out[col] = out[col].fillna("AUTO").astype("category")

    for col in FLOAT32_COLS.intersection(out.columns):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")

    for col in FLOAT64_COLS.intersection(out.columns):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out


def build_train(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_TRAIN..END_TRAIN, winsorizacao e salva painel_train.parquet.

    Os limites de winsorização são calculados exclusivamente sobre os dados do
    período de treino (START_TRAIN..END_TRAIN), sem considerar registros do
    período de score.
    """
    date_values = pd.to_datetime(df["data_lancto"], errors="coerce")
    mask = (
        (date_values >= pd.Timestamp(START_TRAIN))
        & (date_values <= pd.Timestamp(END_TRAIN))
    )
    train_df = df.loc[mask].copy().reset_index(drop=True)
    train_df["data_lancto"] = pd.to_datetime(train_df["data_lancto"], errors="coerce")
    train_df = train_df.merge(dias_lookup, on="id", how="left")
    train_df = train_df.merge(var_3m_lookup, on="id", how="left")

    LOGGER.info("Winsorizacao restrita ao periodo de treino (%s -> %s)", START_TRAIN, END_TRAIN)
    train_df = _add_winsorized_column(train_df, column="mont_mi")

    before_dropna = len(train_df)
    train_df = train_df.dropna(subset=["mont_mi_w"]).reset_index(drop=True)
    LOGGER.info("Dropna em mont_mi_w: %s linhas removidas", f"{before_dropna - len(train_df):,}")

    iqr_ref_df = _fill_area_depto(train_df)
    _save_iqr_dictionary(
        DICT_IQR_PATH,
        iqr_ref_df,
        multiplier_upper_bound=float(IQR_MULTIPLIER_UPPER_BOUND),
        multiplier_lower_bound=float(IQR_MULTIPLIER_LOWER_BOUND),
    )
    LOGGER.info("Dicionario IQR salvo em %s", DICT_IQR_PATH)

    # Split estratificado por (area_depto, destino).
    ratio = float(VAL_TO_TRAIN_RATIO)
    train_df["destino"] = train_df["destino"].astype("string").fillna("AUTO")
    train_df["split_key"] = train_df["area_depto"].astype("string").str.cat(train_df["destino"], sep="||")
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    grouped = train_df.groupby("split_key", sort=True)
    for split_key, grp in grouped:
        grp = grp.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        grp_n = len(grp)
        grp_test_size = int(grp_n * ratio)
        if grp_test_size <= 0 and grp_n > 1:
            grp_test_size = 1
        if grp_test_size >= grp_n and grp_n > 1:
            grp_test_size = grp_n - 1

        if grp_test_size > 0:
            grp_train = grp.iloc[:-grp_test_size].copy()
            grp_test = grp.iloc[-grp_test_size:].copy()
        else:
            grp_train = grp.copy()
            grp_test = grp.iloc[0:0].copy()

        train_parts.append(grp_train)
        test_parts.append(grp_test)
        LOGGER.info(
            "Split area_depto||destino=%s: total=%s treino=%s teste=%s",
            split_key,
            f"{grp_n:,}",
            f"{len(grp_train):,}",
            f"{len(grp_test):,}",
        )

    train_split_df = pd.concat(train_parts, axis=0, ignore_index=True)
    test_split_df = pd.concat(test_parts, axis=0, ignore_index=True)
    train_split_df = train_split_df.drop(columns=["split_key"], errors="ignore")
    test_split_df = test_split_df.drop(columns=["split_key"], errors="ignore")

    mean_train = float(train_split_df["mont_mi_w"].mean())
    std_train = float(train_split_df["mont_mi_w"].std(ddof=0))
    if not np.isfinite(std_train) or std_train == 0.0:
        std_train = 1.0

    mean_dias_ultimo = float(pd.to_numeric(train_split_df["dias_ultimo"], errors="coerce").mean())
    std_dias_ultimo = float(pd.to_numeric(train_split_df["dias_ultimo"], errors="coerce").std(ddof=0))
    if not np.isfinite(std_dias_ultimo) or std_dias_ultimo == 0.0:
        std_dias_ultimo = 1.0

    mean_log1p_var_median_3m = float(pd.to_numeric(train_split_df["log1p_var_median_3m"], errors="coerce").mean())
    std_log1p_var_median_3m = float(pd.to_numeric(train_split_df["log1p_var_median_3m"], errors="coerce").std(ddof=0))
    if not np.isfinite(std_log1p_var_median_3m) or std_log1p_var_median_3m == 0.0:
        std_log1p_var_median_3m = 1.0

    ruler = {
        "mont_mi_w": {"mean": mean_train, "std": std_train},
        "dias_ultimo": {"mean": mean_dias_ultimo, "std": std_dias_ultimo},
        "log1p_var_median_3m": {
            "mean": mean_log1p_var_median_3m,
            "std": std_log1p_var_median_3m,
        },
    }

    _save_standardization_ruler(RULER_PATH, ruler)
    LOGGER.info(
        "Regua salva em %s: mont_mi_w(mean=%.6f,std=%.6f); dias_ultimo(mean=%.6f,std=%.6f); log1p_var_median_3m(mean=%.6f,std=%.6f)",
        RULER_PATH,
        mean_train,
        std_train,
        mean_dias_ultimo,
        std_dias_ultimo,
        mean_log1p_var_median_3m,
        std_log1p_var_median_3m,
    )

    train_split_df["mont_mi_wz"] = (train_split_df["mont_mi_w"] - mean_train) / std_train
    test_split_df["mont_mi_wz"] = (test_split_df["mont_mi_w"] - mean_train) / std_train

    train_split_df = _add_cyclical_date(train_split_df)
    train_split_df = _fill_area_depto(train_split_df)
    train_split_df = _add_tipo_doc_hot(train_split_df)

    test_split_df = _add_cyclical_date(test_split_df)
    test_split_df = _fill_area_depto(test_split_df)
    test_split_df = _add_tipo_doc_hot(test_split_df)

    cols = [c for c in TRAIN_COLS if c in train_split_df.columns]
    subset = _apply_output_dtypes(train_split_df[cols])
    test_subset = _apply_output_dtypes(test_split_df[cols])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_TRAIN_PATH
    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("painel_train.parquet: %s registros -> %s", f"{len(subset):,}", out_path)

    test_out_path = PANEL_TEST_PATH
    test_table = pa.Table.from_pandas(test_subset, preserve_index=False)
    pq.write_table(test_table, test_out_path, compression="snappy")
    LOGGER.info("painel_test.parquet: %s registros -> %s", f"{len(test_subset):,}", test_out_path)

    return out_path


def build_score(df: pd.DataFrame, dias_lookup: pd.DataFrame, var_3m_lookup: pd.DataFrame) -> Path:
    """Filtra START_FIT..END_FIT, adiciona features cíclicas e salva painel_fit.parquet."""
    date_values = pd.to_datetime(df["data_lancto"], errors="coerce")
    mask = (
        (date_values >= pd.Timestamp(START_FIT))
        & (date_values <= pd.Timestamp(END_FIT))
    )
    score_df = df.loc[mask].copy().reset_index(drop=True)
    score_df["data_lancto"] = pd.to_datetime(score_df["data_lancto"], errors="coerce")
    score_df = score_df.merge(dias_lookup, on="id", how="left")
    score_df = score_df.merge(var_3m_lookup, on="id", how="left")

    ruler = _load_standardization_ruler(RULER_PATH)
    mean_train = float(ruler["mont_mi_w"]["mean"])
    std_train = float(ruler["mont_mi_w"]["std"])
    if not np.isfinite(std_train) or std_train == 0.0:
        raise ValueError(f"Desvio padrão inválido na régua: {std_train}")

    # Score usa mont_mi bruto (sem winsorização), padronizando com a régua do treino.
    score_df["mont_mi_z"] = (score_df["mont_mi"] - mean_train) / std_train

    score_df = _add_cyclical_date(score_df)
    score_df = _fill_area_depto(score_df)
    score_df = _add_tipo_doc_hot(score_df)

    cols = [c for c in FIT_COLS if c in score_df.columns]
    subset = _apply_output_dtypes(score_df[cols])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_SCORE_PATH
    table = pa.Table.from_pandas(subset, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")
    LOGGER.info("painel_fit.parquet: %s registros -> %s", f"{len(subset):,}", out_path)

    return out_path


if __name__ == "__main__":
    main()
