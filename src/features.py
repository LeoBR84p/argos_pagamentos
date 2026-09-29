import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.indexers import BaseIndexer
from tqdm import tqdm

from config import (
    DOC_AUTO,
    END_SCORE,
    END_TRAIN,
    FEATURE_HISTORY_LOOKBACK_DAYS,
    IQR_MULTIPLIER,
    START_SCORE,
    START_TRAIN,
    TCN_AUTOENCODER_CONFIG,
    TEST_HOLDOUT_MONTHS,
)
from helpers import get_general_logger, log_execution_event
from paths import (
    BASE_USERS,
    DICT_IQR_PATH,
    PANEL_SCORE_CONTEXT_PATH,
    PANEL_SCORE_PATH,
    PANEL_TEST_PATH,
    PANEL_TRAIN_PATH,
    PROCESSED_DIR,
    RAW_PAYMENTS_PATH,
    RULER_PATH,
)

# Contrato de montante: mont_mi (bruto) e mont_mi_z = (mont_mi - mean_w) / std_w existem nos tres paineis,
# com a mesma regua (media/desvio de mont_mi_w no painel_train). mont_mi_w/mont_mi_wz ficam apenas no
# painel de treino/teste como referencia; os modelos usam mont_mi_z no treino e no score.
TRAIN_COLS = [
    "id", "emp", "data_lancto", "no_doc", "destino",
    "mont_mi", "mont_mi_z", "mont_mi_w", "mont_mi_wz", "tipo_doc", "tipo_doc_hot", "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

SCORE_COLS = [
    "id", "emp", "data_lancto", "no_doc", "destino",
    "mont_mi", "mont_mi_z", "tipo_doc", "tipo_doc_hot",
    "area_depto",
    "sin_data", "cos_data", "dias_ultimo", "e_primeiro", "log1p_var_median_3m",
]

# Colunas realmente usadas pelo pipeline (as demais do parquet bruto nao sao lidas).
# natureza (1 = montante negativo no SAP) da o sinal de mont_mi, gravado em valor absoluto pela ingestao;
# user2 + base_users derivam area_depto (a base de pagamentos nao traz a lotacao).
LOAD_COLUMNS = [
    "id", "emp", "data_lancto", "no_doc", "destino",
    "mont_mi", "natureza", "tipo_doc", "user2",
]

# Agrupamento e ordem dos lookups historicos. O desempate final por id torna o resultado independente
# da ordem de leitura do parquet (a ingestao nao usa ORDER BY).
LOOKUP_KEYS = ["area_depto", "destino"]
LOOKUP_SORT = LOOKUP_KEYS + ["data_lancto", "no_doc", "id"]

# Janela (dias) da mediana historica de log1p_var_median_3m.
VAR_MEDIAN_WINDOW_DAYS = 92

# Contexto do TCN no score (contrato C2): ultimas TCN_CONTEXT_ROWS linhas anteriores a START_SCORE de cada
# grupo (emp, destino, area_depto) -> painel_score_context.parquet. Vale sequence_length - 1 do TCN
# (TcnAutoencoderConfig.sequence_length = 24): o bastante para a primeira janela do score terminar na
# primeira linha do score. Derivado da config do TCN para as duas pontas nao divergirem.
TCN_CONTEXT_ROWS = int(TCN_AUTOENCODER_CONFIG.sequence_length) - 1
# Grupo e ordem do TCN (_tcnautoencoder._build_sliding_windows): chaves como str, data_lancto, id como str.
TCN_GROUP_KEYS = ["emp", "destino", "area_depto"]

# Quantis da winsorizacao por tipo_doc (cortes ajustados so no painel_train).
WINSOR_LOWER_QUANTILE = 0.01
WINSOR_UPPER_QUANTILE = 0.99

# Numero maximo de exemplos citados nas mensagens de validacao.
MAX_ERROR_EXAMPLES = 5

# Bloco de leitura (bytes) do sha256 da base_users gravado no ruler.json (deteccao de drift treino x score).
HASH_CHUNK_BYTES = 1 << 20

# data_lancto em texto: "YYYY-MM-DD" ou "YYYY-MM-DD HH:MM[:SS[.fff]]" (grupo 1 = data).
DATE_TEXT_PATTERN = r"^(\d{4}-\d{2}-\d{2})(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$"


def _log_event(process_step: str, result: object, start_time: datetime | None = None, end_time: datetime | None = None) -> None:
    """Registra um evento JSON no pipeline_log.jsonl (nunca texto puro)."""
    now = datetime.now()
    log_execution_event(
        get_general_logger(__file__),
        executed_file=__file__,
        process_step=process_step,
        start_time=start_time or now,
        end_time=end_time or now,
        result=result,
    )


def _warn(process_step: str, message: str) -> None:
    """Aviso: print no stdout e evento JSON no log."""
    print(f"AVISO: {message}")
    _log_event(process_step, {"aviso": message})


def _fail(process_step: str, message: str, exc_type: type[Exception] = ValueError) -> None:
    """Erro de validacao: print no stderr, evento JSON no log e excecao."""
    print(f"ERRO: {message}", file=sys.stderr)
    _log_event(process_step, {"erro": message})
    raise exc_type(message)


def main(score_only: bool = False) -> None:
    """Executa pipeline de features.

    score_only=False: pipeline completo (train/test + score), recalculando ruler.json
    e dict_iqr.json.
    score_only=True: executa somente build_score com o ruler.json existente
    (nao recalcula ruler.json nem dict_iqr.json). Os lookups de dias_ultimo e
    log1p_var_median_3m continuam calculados na base completa, pois dependem do
    historico anterior ao periodo de score.
    Nos dois modos build_score grava tambem painel_score_context.parquet (contexto do TCN, contrato C2).

    A base de entrada deve incluir FEATURE_HISTORY_LOOKBACK_DAYS dias antes de START_TRAIN
    (consolidados pela ingestao) apenas para os lookups; essas linhas nao entram em nenhum painel.
    """
    logger = get_general_logger(__file__)
    total_steps = 4 if score_only else 5
    source_path = RAW_PAYMENTS_PATH
    if score_only and not RULER_PATH.exists():
        _fail(
            "validacao - ruler.json",
            f"Modo score-only exige ruler.json existente: {RULER_PATH}. "
            "Execute o pipeline completo (python src/features.py) para gera-lo.",
            FileNotFoundError,
        )
    with tqdm(total=total_steps, desc="Pipeline features", unit="etapa") as pbar:
        step_start = datetime.now()
        df = load_data(source_path)
        _validate_load_columns(df)
        # data_lancto validada antes dos lookups: NaT gera erro claro (etapas 2 e 3 exigem datas validas).
        df = _validate_dates(df)
        df = _apply_natureza_sign(df)
        # area_depto derivado de user2 na vigencia da base_users e normalizado (AUTO para nulo/vazio, strip).
        df = _attach_area_depto_from_users(df, _load_base_users(BASE_USERS))
        # Hash gravado no ruler.json (treino) e comparado no score: a base_users muda mensalmente.
        base_users_sha256 = _file_sha256(BASE_USERS)
        # tipo_doc normalizado uma unica vez (chave de fallback do dict_iqr, winsorizacao e estratificacao).
        df["tipo_doc"] = _tipo_doc_key(df["tipo_doc"])
        history_rows = _check_history_coverage(df)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar base",
            start_time=step_start,
            end_time=step_end,
            result={"fonte": str(source_path), "registros_lidos": len(df), "registros_historico": history_rows},
        )
        pbar.set_postfix_str(f"base={len(df):,} linhas")
        pbar.update(1)

        step_start = datetime.now()
        # Uma unica ordenacao (area_depto, destino, data_lancto, no_doc, id) serve aos dois lookups.
        lookup_ref = _sorted_lookup_frame(df)
        dias_lookup = _build_days_since_last_lookup(df, ref=lookup_ref)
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
        var_3m_lookup = _build_log1p_var_median_3m_lookup(df, ref=lookup_ref)
        del lookup_ref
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

        train_path = None
        if not score_only:
            step_start = datetime.now()
            train_path = build_train(df, dias_lookup, var_3m_lookup, base_users_sha256=base_users_sha256)
            step_end = datetime.now()
            train_count = _count_parquet_rows(PANEL_TRAIN_PATH)
            test_count = _count_parquet_rows(PANEL_TEST_PATH)
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"4/{total_steps} - gerar train e test",
                start_time=step_start,
                end_time=step_end,
                result=f"train_parquet={train_count}; test_parquet={test_count}",
            )
            pbar.update(1)

        step_start = datetime.now()
        score_path = build_score(df, dias_lookup, var_3m_lookup, base_users_sha256=base_users_sha256)
        step_end = datetime.now()
        score_count = _count_parquet_rows(PANEL_SCORE_PATH)
        context_count = _count_parquet_rows(PANEL_SCORE_CONTEXT_PATH)
        score_step = "4/4 - gerar score (score-only)" if score_only else f"5/{total_steps} - gerar score"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=score_step,
            start_time=step_start,
            end_time=step_end,
            result=f"score_parquet={score_count}; score_context_parquet={context_count}",
        )
        pbar.update(1)

    print("Pipeline de features concluído.")
    if score_only:
        print(f"Modo: score-only (ruler: {RULER_PATH}; ruler.json e dict_iqr.json nao foram recalculados)")
    else:
        print(f"Train/Test gerado a partir de: {train_path}")
    print(f"Score gerado em: {score_path}")


def load_data(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Le o parquet de entrada carregando somente as colunas usadas pelo pipeline.

    columns=None usa LOAD_COLUMNS; colunas ausentes no arquivo sao ignoradas.
    """
    source_path = Path(path)
    wanted = LOAD_COLUMNS if columns is None else list(columns)
    available = set(pq.read_schema(source_path).names)
    selected = [c for c in wanted if c in available]
    table = pq.read_table(source_path, columns=selected)
    return table.to_pandas()


def _validate_load_columns(df: pd.DataFrame) -> None:
    """Falha se alguma coluna de LOAD_COLUMNS nao veio da base de entrada (RAW_PAYMENTS_PATH).

    load_data ignora colunas ausentes no arquivo; aqui a ausencia vira erro explicito antes de qualquer
    etapa, em vez de um KeyError tardio (natureza, user2, tipo_doc...) no meio do pipeline.

    Args:
        df: DataFrame retornado por load_data com columns=None.

    Raises:
        KeyError: Se qualquer coluna de LOAD_COLUMNS estiver ausente em `df`; a mensagem lista as ausentes.
    """
    missing = [c for c in LOAD_COLUMNS if c not in df.columns]
    if missing:
        _fail(
            "validacao - colunas",
            f"Colunas obrigatorias ausentes em {RAW_PAYMENTS_PATH}: {missing}. "
            "Rode a ingestao (src/ingestion.py) novamente.",
            KeyError,
        )


def _file_sha256(path: Path) -> str:
    """Calcula o sha256 (hex) dos bytes de um arquivo, lido em blocos de HASH_CHUNK_BYTES.

    Args:
        path: Arquivo a ser lido (usado para BASE_USERS).

    Returns:
        Digest sha256 em hexadecimal minusculo.

    Raises:
        FileNotFoundError: Se `path` nao existir.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_dates(values: pd.Series) -> pd.Series:
    """Converte data_lancto para datetime64 normalizado (so a data).

    Aceita "YYYY-MM-DD" e "YYYY-MM-DD HH:MM:SS" (separador espaco ou T, segundos e fracao opcionais),
    misturados; o horario e descartado, como no filtro date(...) do SQL da ingestao. Qualquer outro
    formato (dd/mm/aaaa, fuso horario, dia juliano) vira NaT.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.normalize()
    date_part = values.astype("string").str.strip().str.extract(DATE_TEXT_PATTERN, expand=False)
    return pd.to_datetime(date_part, format="%Y-%m-%d", errors="coerce")


def _validate_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza data_lancto e falha com exemplos (id e valor original) se restar NaT."""
    raw = df["data_lancto"]
    parsed = _parse_dates(raw)
    invalid = parsed.isna().to_numpy()
    if invalid.any():
        idx = np.flatnonzero(invalid)[:MAX_ERROR_EXAMPLES]
        ids = df["id"].iloc[idx].tolist() if "id" in df.columns else [None] * len(idx)
        examples = [f"id={i}: {v!r}" for i, v in zip(ids, raw.iloc[idx].tolist())]
        _fail(
            "validacao - data_lancto",
            f"data_lancto invalida (NaT) em {int(invalid.sum())} linha(s) da base de entrada; "
            f"exemplos: {'; '.join(examples)}. Formatos aceitos: YYYY-MM-DD e YYYY-MM-DD HH:MM:SS. "
            "Corrija a fonte e rode a ingestao novamente.",
        )
    df["data_lancto"] = parsed
    return df


def _apply_natureza_sign(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica o sinal SAP ao montante: mont_mi = -|mont_mi| quando natureza = 1, senao |mont_mi|.

    A ingestao grava mont_mi em valor absoluto e o sinal em natureza (1 = negativo). Os lookups, o
    dict_iqr e a winsorizacao separam debito/credito pelo sinal de mont_mi (mesmo contrato do argos_account).
    natureza e removida apos o uso.

    Raises:
        ValueError: Se natureza tiver valor nulo ou fora de {0, 1}.
    """
    natureza = pd.to_numeric(df["natureza"].astype("object"), errors="coerce")
    invalid = ~natureza.isin([0, 1]).to_numpy(dtype=bool)
    if invalid.any():
        idx = np.flatnonzero(invalid)[:MAX_ERROR_EXAMPLES]
        examples = [f"id={i}: {v!r}" for i, v in zip(df["id"].iloc[idx].tolist(), df["natureza"].iloc[idx].tolist())]
        _fail(
            "validacao - natureza",
            f"natureza invalida (esperado 0 ou 1) em {int(invalid.sum())} linha(s); exemplos: {'; '.join(examples)}. "
            "Corrija a fonte e rode a ingestao novamente.",
        )
    mont = pd.to_numeric(df["mont_mi"], errors="coerce").astype("float64").abs()
    df["mont_mi"] = np.where(natureza.to_numpy() == 1, -mont.to_numpy(), mont.to_numpy())
    return df.drop(columns=["natureza"])


def _user_key(values: pd.Series) -> pd.Series:
    """Normaliza a chave de usuario (strip + upper); vazio vira NA.

    Aplicada a user2 (painel) e a userid (base_users) para o merge por vigencia nao depender de caixa
    nem de espacos.
    """
    key = values.astype("string").str.strip().str.upper()
    return key.mask(key == "", pd.NA)


def _load_base_users(path: Path) -> pd.DataFrame:
    """Carrega a base de usuarios (userid, area_depto, valid_until) para mapear area_depto por vigencia.

    userid e normalizado por _user_key (strip + upper). Linhas sem userid ou sem valid_until valido sao
    descartadas. Para cada (userid, valid_until) repetido fica so a ULTIMA linha na ordem do arquivo (a
    gravada mais recentemente), o que torna o merge_asof deterministico; a quantidade de linhas descartadas
    e de pares com area_depto divergente e registrada (_warn se houver descarte). O resultado fica ordenado
    por (userid, valid_until).

    Args:
        path: Parquet da base_users (BASE_USERS).

    Returns:
        DataFrame com userid (string), area_depto (string) e valid_until (datetime), sem duplicatas de
        (userid, valid_until) e com indice 0..n-1.

    Raises:
        KeyError: Se alguma coluna obrigatoria estiver ausente no parquet.
    """
    required = ["userid", "area_depto", "valid_until"]
    available = set(pq.read_schema(Path(path)).names)
    missing = [c for c in required if c not in available]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes em base_users: {missing}")
    users_df = pq.read_table(Path(path), columns=required).to_pandas()
    users_df["userid"] = _user_key(users_df["userid"])
    users_df["area_depto"] = users_df["area_depto"].astype("string")
    users_df["valid_until"] = pd.to_datetime(users_df["valid_until"], errors="coerce")
    users_df = users_df.dropna(subset=["userid", "valid_until"])
    users_df = _dedup_base_users(users_df)
    users_df = users_df.sort_values(["userid", "valid_until"], kind="mergesort")
    return users_df.reset_index(drop=True)


def _dedup_base_users(users_df: pd.DataFrame) -> pd.DataFrame:
    """Mantem a ultima linha (ordem do arquivo) de cada (userid, valid_until) e registra o descarte.

    Sem o dedup, merge_asof forward pega a primeira duplicata e backward a ultima (resultado dependente
    da direcao). Decisao do usuario: vale a mais recente gravada, isto e, keep="last" na ordem do arquivo.

    Args:
        users_df: base_users ja normalizada, na ordem original do parquet.

    Returns:
        users_df sem duplicatas de (userid, valid_until), preservando a ordem relativa das linhas mantidas.
    """
    keys = ["userid", "valid_until"]
    duplicated = users_df.duplicated(subset=keys, keep="last")
    n_dropped = int(duplicated.sum())
    if n_dropped == 0:
        _log_event("base_users - dedup (userid, valid_until)", {"linhas_descartadas": 0, "pares_ambiguos": 0})
        return users_df
    dup_rows = users_df[users_df.duplicated(subset=keys, keep=False)]
    n_pairs = int(len(dup_rows.drop_duplicates(subset=keys)))
    n_ambiguous = int((dup_rows.groupby(keys, sort=False)["area_depto"].nunique(dropna=False) > 1).sum())
    _warn(
        "aviso - base_users duplicada",
        f"base_users: {n_dropped:,} linha(s) duplicada(s) de (userid, valid_until) descartada(s) em {n_pairs:,} par(es) "
        f"({n_ambiguous:,} com area_depto divergente); mantida a ultima linha do arquivo.",
    )
    return users_df.loc[~duplicated.to_numpy()]


def _resolve_area_depto_for_user_dates(base: pd.DataFrame, users_df: pd.DataFrame) -> pd.Series:
    """Mapeia area_depto por (user2, data_lancto) na vigencia da base_users.

    Usa a primeira vigencia com valid_until >= data_lancto (merge_asof forward); sem vigencia posterior,
    usa a ultima anterior (backward). user2/data_lancto nulos ficam NA. O resultado preserva o indice de base.
    """
    source = base[["user2", "data_lancto"]].copy()
    source["_row_id"] = np.arange(len(source))
    source["user2"] = source["user2"].astype("string")
    source["data_lancto"] = pd.to_datetime(source["data_lancto"], errors="coerce")
    source = source.dropna(subset=["user2", "data_lancto"]).sort_values(["data_lancto", "user2", "_row_id"])
    source["user2"] = source["user2"].astype(str)
    if source.empty:
        return pd.Series(pd.NA, index=base.index, dtype="string")

    users = users_df.rename(columns={"userid": "user2"}).sort_values(["valid_until", "user2"])
    users["user2"] = users["user2"].astype(str)

    merged_forward = pd.merge_asof(
        source, users, left_on="data_lancto", right_on="valid_until", by="user2",
        direction="forward", allow_exact_matches=True,
    )
    merged_backward = pd.merge_asof(
        source, users, left_on="data_lancto", right_on="valid_until", by="user2",
        direction="backward", allow_exact_matches=True,
    )

    selected = merged_forward["area_depto"].astype("string")
    fill_mask = selected.isna()
    if fill_mask.any():
        selected.loc[fill_mask] = merged_backward.loc[fill_mask, "area_depto"].astype("string")

    area = pd.Series(pd.NA, index=base.index, dtype="string")
    area.iloc[source["_row_id"].to_numpy()] = selected.to_numpy()
    return area


def _attach_area_depto_from_users(df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
    """Cria area_depto a partir de user2 e da base_users e normaliza com _fill_area_depto.

    user2 e normalizado por _user_key (strip + upper, vazio vira NA), a mesma chave de userid em
    _load_base_users. Usuario sem vigencia na base_users fica sem area e recebe AUTO (categoria legitima,
    mesma regra de area nula do argos_account); a taxa de linhas com user2 preenchido nessa situacao e
    registrada no log. user2 e removida apos o uso.
    """
    df["user2"] = _user_key(df["user2"])
    users_df = users_df[users_df["userid"].isin(set(df["user2"].dropna().unique().tolist()))]
    df["area_depto"] = _resolve_area_depto_for_user_dates(df, users_df)
    with_user = df["user2"].notna().to_numpy(dtype=bool)
    n_with_user = int(with_user.sum())
    n_unmatched = int((with_user & df["area_depto"].isna().to_numpy(dtype=bool)).sum())
    _log_event(
        "area_depto - user2 sem vigencia na base_users",
        {
            "linhas_user2_preenchido": n_with_user,
            "linhas_sem_vigencia_auto": n_unmatched,
            "taxa_sem_vigencia": (n_unmatched / n_with_user) if n_with_user else 0.0,
        },
    )
    df = df.drop(columns=["user2"])
    return _fill_area_depto(df)


def _check_history_coverage(df: pd.DataFrame) -> int:
    """Conta as linhas anteriores a START_TRAIN (historico dos lookups) e avisa se nao houver nenhuma.

    Sem historico, os lookups de jan/START_TRAIN ficam censurados a esquerda (e_primeiro=1 e
    log1p_var_median_3m NaN no primeiro lancamento de cada par (area_depto, destino)).
    """
    n_history = int((df["data_lancto"] < pd.Timestamp(START_TRAIN)).sum())
    if n_history == 0 and len(df) > 0:
        expected = (pd.Timestamp(START_TRAIN) - pd.Timedelta(days=int(FEATURE_HISTORY_LOOKBACK_DAYS))).date()
        _warn(
            "aviso - historico dos lookups",
            f"base sem linhas anteriores a START_TRAIN={START_TRAIN}; a base consolidada deveria conter desde {expected} "
            f"(FEATURE_HISTORY_LOOKBACK_DAYS={FEATURE_HISTORY_LOOKBACK_DAYS}). dias_ultimo, e_primeiro e "
            "log1p_var_median_3m ficam censurados no inicio do treino; rode a ingestao novamente.",
        )
    return n_history


def _count_parquet_rows(path: Path) -> int:
    """Conta linhas de um parquet pelo metadata (sem ler os dados)."""
    if not path.exists():
        return 0
    return int(pq.read_metadata(path).num_rows)


def _save_standardization_ruler(
    path: Path,
    mean: float,
    std: float,
    winsor_cuts: dict | None = None,
    base_users_sha256: str | None = None,
) -> None:
    """Salva a regua (media e desvio de mont_mi_w no painel_train) e os cortes de winsorizacao em JSON.

    A mesma regua padroniza mont_mi bruto em mont_mi_z nos tres paineis (e mont_mi_w em mont_mi_wz,
    so como referencia). Os cortes sao informativos (o score nao winsoriza). base_users_sha256, quando
    informado, e gravado na chave "base_users_sha256" para build_score detectar drift da base_users.
    """
    payload = {
        "feature": "mont_mi_w",
        "mean": float(mean),
        "std": float(std),
        "applied_to": {"mont_mi_z": "mont_mi", "mont_mi_wz": "mont_mi_w"},
        "fit_panel": "painel_train",
    }
    if winsor_cuts is not None:
        payload["winsorization"] = _winsor_cuts_to_json(winsor_cuts)
    if base_users_sha256 is not None:
        payload["base_users_sha256"] = base_users_sha256
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _load_standardization_ruler(path: Path) -> tuple[float, float]:
    """Carrega média e desvio padrão do JSON da régua."""
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    return float(payload["mean"]), float(payload["std"])


def _load_ruler_base_users_sha256(path: Path) -> str | None:
    """Le o sha256 da base_users gravado no ruler.json pelo treino.

    Returns:
        O hash, ou None quando o ruler.json foi gerado antes da chave "base_users_sha256" existir
        (ou por build_train sem hash); nesse caso nao ha com o que comparar.
    """
    with open(path, "r", encoding="utf-8-sig") as fp:
        payload = json.load(fp)
    stored = payload.get("base_users_sha256")
    return None if stored is None else str(stored)


def _group_quantile_exact(values: np.ndarray, codes: np.ndarray, n_groups: int, q: float) -> np.ndarray:
    """Quantil linear por grupo, vetorizado, bit a bit igual a Series.quantile (np.percentile).

    groupby.quantile do pandas interpola como a + (b - a) * t; o numpy usa
    b - (b - a) * (1 - t) quando t >= 0.5, o que difere em 1 ulp. Aqui replica-se
    o numpy (`_lerp`) sobre os valores ordenados dentro de cada grupo.
    values nao pode conter NaN; codes em [0, n_groups).
    """
    order = np.lexsort((values, codes))
    v = values[order]
    c = codes[order]
    counts = np.bincount(c, minlength=n_groups)
    starts = np.cumsum(counts) - counts
    virtual = (counts - 1) * float(q)
    prev = np.floor(virtual)
    gamma = virtual - prev
    prev_i = prev.astype(np.intp)
    next_i = np.minimum(prev_i + 1, np.maximum(counts - 1, 0))
    a = v[starts + prev_i]
    b = v[starts + next_i]
    diff = b - a
    result = a + diff * gamma
    alt = b - diff * (1.0 - gamma)
    return np.where(gamma >= 0.5, alt, result)


def _iqr_group_stats(ref: pd.DataFrame, keys: list[str], multiplier: float) -> pd.DataFrame:
    """Estatisticas IQR de mont_mi por chave (n, q1, q3, avg, median, iqr, bounds).

    Quantis vetorizados por grupo com a interpolacao exata de Series.quantile.
    """
    grouped = ref.groupby(keys, dropna=False, observed=True, sort=True)["mont_mi"]
    stats_df = grouped.agg(n="size", avg="mean", median="median")
    codes = grouped.ngroup().to_numpy(dtype=np.intp)
    values = ref["mont_mi"].to_numpy(dtype=np.float64)
    n_groups = len(stats_df)
    # Mesmo grouper (mesma ordem de grupos): atribuicao posicional.
    stats_df["q1"] = _group_quantile_exact(values, codes, n_groups, 0.25)
    stats_df["q3"] = _group_quantile_exact(values, codes, n_groups, 0.75)
    stats_df = stats_df.reset_index()
    stats_df["n"] = stats_df["n"].astype("int64")
    stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
    stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier) * stats_df["iqr"])
    stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier) * stats_df["iqr"])
    for key in keys:
        # NA explicito (None no JSON), nunca "nan"/"<NA>".
        stats_df[key] = stats_df[key].astype(object).where(stats_df[key].notna(), None)
    return stats_df


def _save_iqr_dictionary(path: Path, df: pd.DataFrame, multiplier: float) -> None:
    """Salva o dicionario IQR de mont_mi BRUTO por (destino, area_depto, sign) e fallback por (tipo_doc, sign).

    O sinal e os quartis sao do valor real do lancamento (sem winsorizacao), a mesma escala que o
    _iqr.py compara no score. tipo_doc ja vem normalizado por _tipo_doc_key (mesma chave dos paineis).
    Cada linha persiste n, q1, q3, iqr, lower_bound, upper_bound, avg e median.
    """
    required = ["destino", "area_depto", "tipo_doc", "mont_mi"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas obrigatórias ausentes para dict_iqr: {missing}")

    mont = pd.to_numeric(df["mont_mi"], errors="coerce").astype("float64")
    ref = pd.DataFrame(
        {
            "destino": df["destino"].astype("string"),
            "tipo_doc": df["tipo_doc"].astype(str),
            "area_depto": df["area_depto"].astype("string"),
            "mont_mi": mont,
        }
    )
    ref = ref[mont.notna().to_numpy()]
    ref["sign"] = np.where(ref["mont_mi"].to_numpy() >= 0.0, "positive", "negative")

    row_cols = ["sign", "n", "q1", "q3", "iqr", "lower_bound", "upper_bound", "avg", "median"]
    stats_df = _iqr_group_stats(ref, ["destino", "area_depto", "sign"], multiplier)
    rows = stats_df[["destino", "area_depto"] + row_cols].to_dict("records")
    stats_tipo_doc_df = _iqr_group_stats(ref, ["tipo_doc", "sign"], multiplier)
    rows_tipo_doc = stats_tipo_doc_df[["tipo_doc"] + row_cols].to_dict("records")

    payload = {
        "feature": "mont_mi",
        "period": {
            "start_train": START_TRAIN,
            "end_train": END_TRAIN,
        },
        "iqr_multiplier": float(multiplier),
        "rows": rows,
        "rows_tipo_doc": rows_tipo_doc,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2, allow_nan=False)


LOOKUP_FRAME_COLS = ["id", "area_depto", "destino", "data_lancto", "no_doc", "mont_mi"]


def _sorted_lookup_frame(df: pd.DataFrame, extra_cols: list[str] | None = None) -> pd.DataFrame:
    """Copia as colunas dos lookups ordenadas por (area_depto, destino, data_lancto, no_doc, id).

    Uma unica ordenacao serve aos dois lookups (main() a calcula uma vez e a repassa via `ref=`).
    O desempate final por id torna dias_ultimo/e_primeiro independentes da ordem de leitura.
    O indice de df e preservado (alinhamento por indice em build_train/build_score).
    extra_cols=None inclui mont_mi quando presente (o lookup de dias nao precisa dele).
    """
    base = ["id", "area_depto", "destino", "data_lancto", "no_doc"]
    if extra_cols is None:
        extra_cols = [c for c in LOOKUP_FRAME_COLS if c not in base and c in df.columns]
    ref = df[base + list(extra_cols)].copy()
    ref["data_lancto"] = _parse_dates(ref["data_lancto"])
    return ref.sort_values(LOOKUP_SORT, kind="mergesort")


def _build_days_since_last_lookup(df: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Calcula dias desde o último registro por (area_depto, destino) no dataset completo.

    Linhas da mesma data seguem a ordem (no_doc, id): a primeira recebe o intervalo ate a data
    anterior e as seguintes dias_ultimo = 0. O resultado preserva o indice de df.
    ref: frame ja ordenado por _sorted_lookup_frame(df) (compartilhado com o outro lookup).
    """
    if ref is None:
        ref = _sorted_lookup_frame(df, [])
    prev_date = ref.groupby(LOOKUP_KEYS, dropna=False, observed=True, sort=False)["data_lancto"].shift(1)
    return pd.DataFrame(
        {
            "id": ref["id"],
            "dias_ultimo": (ref["data_lancto"] - prev_date).dt.days.astype("Int64"),
            "e_primeiro": prev_date.isna().astype("Int64"),
        },
        index=ref.index,
    )


class _PrecomputedWindowIndexer(BaseIndexer):
    """Janelas [start, end) ja calculadas (vetorizadas) para Series.rolling; mesmo kernel de rolling.median."""

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        return self.start, self.end


def _build_log1p_var_median_3m_lookup(df: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Variacao relativa de |mont_mi| a mediana historica de 92 dias do (area_depto, destino), por sinal.

    M = mediana de |mont_mi| das linhas do MESMO grupo e do MESMO SINAL da linha (debito >= 0 /
    credito < 0, a regra do dict_iqr) com data em (data_lancto - 92 dias, data_lancto), isto e, so o
    passado: a propria linha e as demais da mesma data ficam fora (independe da ordem de leitura).
    Separar os sinais evita misturar debito e credito numa mediana com sinal, que perto de zero explodia
    (e em M = 0 virava NaN) em pares com lancamentos dos dois lados.

        r = (|mont_mi| - M) / M
        log1p_var_median_3m = sign(r) * log1p(|r|)

    Valor igual a mediana -> 0; o dobro -> log1p(1); zero -> -log1p(1). Sem historico do mesmo sinal na
    janela ou M = 0 -> NaN (os modelos preenchem NaN com 0.0 = "sem variacao"). mont_mi NaN nao entra na
    mediana e fica NaN. O resultado preserva o indice de df.

    Implementacao: uma ordenacao (ref, compartilhada com dias_ultimo) + ordem estavel por (grupo, sinal);
    a janela de cada linha e [start, end) com start = searchsorted(chave, chave - 91) e
    end = searchsorted(chave, chave, "left"), chave = subgrupo * 2^32 + dia (datas inteiras: data > t - 92
    <=> data >= t - 91), e a mediana usa o mesmo kernel de rolling.median (bit a bit igual ao
    groupby(...).rolling("92D", closed="neither").median() por subgrupo).
    """
    if ref is None:
        ref = _sorted_lookup_frame(df, ["mont_mi"])
    n = len(ref)
    if n == 0:
        return pd.DataFrame({"id": ref["id"], "log1p_var_median_3m": np.empty(0, dtype=np.float64)}, index=ref.index)

    dates = ref["data_lancto"]
    if dates.isna().any():
        raise ValueError("data_lancto nula nos lookups; valide as datas (_validate_dates) antes.")
    mont = pd.to_numeric(ref["mont_mi"], errors="coerce").to_numpy(dtype=np.float64)
    group_id = ref.groupby(LOOKUP_KEYS, dropna=False, observed=True, sort=False).ngroup().to_numpy(dtype=np.int64)
    negative = (mont < 0.0).astype(np.int64)  # NaN -> 0 (nao entra na mediana: rolling ignora NaN)
    subgroup = group_id * 2 + negative
    day = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
    day = day - day.min()
    # Ordem estavel por subgrupo: dentro dele permanece a ordem (data_lancto, no_doc, id) de ref.
    order = np.argsort(subgroup, kind="stable")
    key = subgroup[order] * np.int64(1 << 32) + day[order]
    indexer = _PrecomputedWindowIndexer(
        start=np.searchsorted(key, key - (VAR_MEDIAN_WINDOW_DAYS - 1), side="left").astype(np.int64),
        end=np.searchsorted(key, key, side="left").astype(np.int64),
    )
    abs_mont = np.abs(mont)
    median_sorted = pd.Series(abs_mont[order]).rolling(indexer, min_periods=1).median().to_numpy(dtype=np.float64)
    median_values = np.empty(n, dtype=np.float64)
    median_values[order] = median_sorted

    denom = np.where(median_values == 0.0, np.nan, median_values)
    variation = (abs_mont - median_values) / denom
    return pd.DataFrame(
        {"id": ref["id"], "log1p_var_median_3m": np.sign(variation) * np.log1p(np.abs(variation))},
        index=ref.index,
    )


def _attach_lookup(df: pd.DataFrame, lookup: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Anexa colunas de um lookup por alinhamento de indice (equivale ao merge left por id
    quando o lookup foi construido a partir do mesmo df e id e unico)."""
    aligned = lookup[cols].reindex(df.index)
    df = df.copy(deep=False)  # novo objeto (sem SettingWithCopy), sem copiar os dados
    for col in cols:
        df[col] = aligned[col].to_numpy()
    return df


def _add_cyclical_date(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona sin_data e cos_data — codificação cíclica do dia do ano.

    angle = 2*pi*(dia_do_ano - 1) / dias_no_ano   (dias_no_ano = 366 em ano bissexto)
    sin_data = sin(angle); cos_data = cos(angle)

    01/jan tem angulo 0 e 31/dez fica a um passo diario de 01/jan (proximos, mas distintos).
    """
    dates = pd.to_datetime(df["data_lancto"])
    day_of_year = dates.dt.day_of_year.astype("float64")
    days_in_year = np.where(dates.dt.is_leap_year, 366.0, 365.0)
    angle = 2 * np.pi * (day_of_year - 1.0) / days_in_year
    df["sin_data"] = np.sin(angle)
    df["cos_data"] = np.cos(angle)
    return df


def _fill_area_depto(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza area_depto: strip nos valores e 'AUTO' para nulo/vazio (categoria legitima).

    Colunas category continuam category (categorias que colapsam apos o strip sao unificadas).
    """
    col = df["area_depto"]
    if isinstance(col.dtype, pd.CategoricalDtype):
        cats = pd.Index(col.cat.categories).astype("string").str.strip()
        cats = cats.where(cats.notna() & (cats != ""), "AUTO")
        new_cats = pd.Index(pd.unique(cats.to_numpy(dtype=object)))
        old_to_new = new_cats.get_indexer(cats.to_numpy(dtype=object))
        codes = col.cat.codes.to_numpy()
        auto_code = new_cats.get_loc("AUTO") if "AUTO" in new_cats else len(new_cats)
        if "AUTO" not in new_cats:
            new_cats = new_cats.append(pd.Index(["AUTO"]))
        new_codes = np.full(codes.shape, auto_code, dtype=np.int64)
        valid = codes >= 0
        new_codes[valid] = old_to_new[codes[valid]]
        df["area_depto"] = pd.Categorical.from_codes(new_codes, categories=new_cats.astype(object))
        return df
    text = col.astype("string").str.strip()
    df["area_depto"] = text.where(text.notna() & (text != ""), "AUTO").astype(object)
    return df


def _add_tipo_doc_hot(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza tipo_doc (strip/upper, nulo continua nulo) e cria tipo_doc_hot = 1 se em DOC_AUTO."""
    df["tipo_doc"] = df["tipo_doc"].astype("string").str.strip().str.upper()
    df["tipo_doc_hot"] = df["tipo_doc"].isin(DOC_AUTO).fillna(False).astype("int8")
    return df


def _drop_missing_amount(df: pd.DataFrame, panel: str) -> pd.DataFrame:
    """Politica unica para mont_mi NaN (treino e score): a linha e descartada e a contagem logada.

    Sem montante nao ha mont_mi_z nem sinal para os modelos; a mesma regra nos dois lados evita
    que o score contenha linhas que o treino nunca viu.
    """
    mont = pd.to_numeric(df["mont_mi"], errors="coerce").astype("float64")
    missing = mont.isna().to_numpy()
    n_missing = int(missing.sum())
    df = df.copy(deep=False)
    df["mont_mi"] = mont.to_numpy()
    if n_missing:
        _warn(
            f"aviso - mont_mi nulo ({panel})",
            f"{panel}: {n_missing:,} linha(s) com mont_mi nulo descartada(s) de {len(df):,}.",
        )
    else:
        _log_event(f"mont_mi nulo ({panel})", {"painel": panel, "linhas_descartadas": 0, "linhas": len(df)})
    return df.loc[~missing].reset_index(drop=True)


def _tipo_doc_key(tipo_doc: pd.Series) -> pd.Series:
    """Normaliza tipo_doc (strip/upper); nulo/vazio vira 'AUTO' (categoria legitima, como area_depto).

    tipo_doc substitui no_conta_1d do argos_account como nivel grosso de agrupamento; sem nulos a chave
    e identica no dict_iqr, no ruler.json e nos paineis lidos pelos modelos.
    """
    key = tipo_doc.astype("string").str.strip().str.upper()
    return key.where(key.notna() & (key != ""), "AUTO").astype(object)


def _winsor_cuts_by_tipo_doc(
    df: pd.DataFrame,
    column: str = "mont_mi",
    lower_quantile: float = WINSOR_LOWER_QUANTILE,
    upper_quantile: float = WINSOR_UPPER_QUANTILE,
) -> dict:
    """Cortes de winsorizacao (quantis) de `column` por tipo_doc, calculados so em df.

    Deve receber apenas o painel_train (tipo_doc ja normalizado por _tipo_doc_key). Retorna
    {"by_tipo_doc": {tipo_doc: (lower, upper, n)},
    "global": (lower, upper, n), "lower_quantile": q, "upper_quantile": q}; o corte global (todo o df)
    e o fallback para tipo_doc ausentes de df.
    """
    values = pd.to_numeric(df[column], errors="coerce").astype("float64")
    by_tipo_doc: dict = {}
    for tipo_doc, grp in values.groupby(df["tipo_doc"].astype(str), sort=True):
        grp = grp.dropna()
        if grp.empty:
            continue
        by_tipo_doc[str(tipo_doc)] = (float(grp.quantile(lower_quantile)), float(grp.quantile(upper_quantile)), int(grp.size))
    valid = values.dropna()
    global_cut = (
        (float(valid.quantile(lower_quantile)), float(valid.quantile(upper_quantile)), int(valid.size))
        if not valid.empty
        else (float("nan"), float("nan"), 0)
    )
    return {
        "by_tipo_doc": by_tipo_doc,
        "global": global_cut,
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
    }


def _apply_winsor_cuts(df: pd.DataFrame, cuts: dict, column: str = "mont_mi") -> tuple[pd.Series, int]:
    """Aplica os cortes do painel_train a df (treino ou teste). Retorna (serie winsorizada, linhas no fallback global)."""
    values = pd.to_numeric(df[column], errors="coerce").astype("float64")
    key = df["tipo_doc"].astype(str)
    by_tipo_doc = cuts["by_tipo_doc"]
    lower = key.map({k: v[0] for k, v in by_tipo_doc.items()}).to_numpy(dtype=np.float64)
    upper = key.map({k: v[1] for k, v in by_tipo_doc.items()}).to_numpy(dtype=np.float64)
    known = key.isin(list(by_tipo_doc)).to_numpy(dtype=bool)
    g_lo, g_hi, _ = cuts["global"]
    lower = np.where(known, lower, g_lo)
    upper = np.where(known, upper, g_hi)
    clipped = values.clip(lower=pd.Series(lower, index=values.index), upper=pd.Series(upper, index=values.index))
    return clipped.astype("float64"), int((~known).sum())


def _winsor_cuts_to_json(cuts: dict) -> dict:
    """Serializa os cortes de winsorizacao por tipo_doc (ordem alfabetica) e o corte global."""
    return {
        "lower_quantile": cuts["lower_quantile"],
        "upper_quantile": cuts["upper_quantile"],
        "tipo_doc": [
            {"tipo_doc": k, "lower": lo, "upper": hi, "n": n}
            for k, (lo, hi, n) in sorted(cuts["by_tipo_doc"].items())
        ],
        "global": {"lower": cuts["global"][0], "upper": cuts["global"][1], "n": cuts["global"][2]},
    }


def _temporal_holdout_cutoff(end_train: str | pd.Timestamp, holdout_months: int) -> pd.Timestamp:
    """Data de corte do split temporal: END_TRAIN - holdout_months meses.

    Quando END_TRAIN e fim de mes, o cutoff tambem e fim de mes (2025-06-30 - 1 mes = 2025-05-31,
    e nao 2025-05-30), para o painel_test conter meses inteiros.
    painel_train = data_lancto <= cutoff; painel_test = data_lancto > cutoff (ate END_TRAIN).
    """
    months = int(holdout_months)
    if months < 1:
        raise ValueError(f"TEST_HOLDOUT_MONTHS deve ser >= 1 (recebido: {holdout_months}).")
    end = pd.Timestamp(end_train)
    cutoff = end - pd.DateOffset(months=months)
    if end.is_month_end:
        cutoff = cutoff + pd.offsets.MonthEnd(0)
    return cutoff


def _temporal_split_mask(data_lancto: pd.Series, cutoff: pd.Timestamp) -> np.ndarray:
    """Mascara booleana do painel_test (data_lancto > cutoff); o complemento e o painel_train.

    Levanta ValueError se painel_train ou painel_test ficar vazio.
    """
    dates = pd.to_datetime(data_lancto)
    if dates.isna().any():
        raise ValueError("data_lancto contem valores nulos; o split temporal exige datas validas.")
    test_mask = (dates > cutoff).to_numpy(dtype=bool)
    n_test = int(test_mask.sum())
    n_train = int(test_mask.size - n_test)
    if n_train == 0 or n_test == 0:
        raise ValueError(
            "Split temporal gerou painel vazio: "
            f"painel_train={n_train} linhas (data_lancto <= {cutoff.date()}), "
            f"painel_test={n_test} linhas (data_lancto > {cutoff.date()}). "
            "Revise START_TRAIN/END_TRAIN e TEST_HOLDOUT_MONTHS."
        )
    return test_mask


def _write_panel(subset: pd.DataFrame, out_path: Path, label: str) -> None:
    """Grava painel parquet (snappy); area_depto gravado como string (schema inalterado)."""
    table = pa.Table.from_pandas(subset, preserve_index=False)
    if "area_depto" in table.column_names:
        idx = table.schema.get_field_index("area_depto")
        if pa.types.is_dictionary(table.schema.field(idx).type):
            table = table.set_column(idx, "area_depto", table.column(idx).cast(pa.string()))
    pq.write_table(table, out_path, compression="snappy")
    _log_event(f"gravar {label}", {"registros": len(subset), "arquivo": str(out_path)})


def build_train(
    df: pd.DataFrame,
    dias_lookup: pd.DataFrame,
    var_3m_lookup: pd.DataFrame,
    base_users_sha256: str | None = None,
) -> Path:
    """Filtra START_TRAIN..END_TRAIN, faz o split temporal, winsoriza e salva painel_train/painel_test.

    Ordem (sem vazamento do painel_test para o painel_train):
    1. filtra START_TRAIN..END_TRAIN (o historico anterior a START_TRAIN so alimenta os lookups) e
       anexa os lookups por alinhamento de indice (construidos a partir do mesmo df);
    2. descarta mont_mi nulo (mesma politica do score) e salva dict_iqr.json sobre mont_mi BRUTO do
       periodo de treino inteiro (painel_train + painel_test, coerente com o ajuste final dos modelos);
    3. split temporal: painel_test = data_lancto > END_TRAIN - TEST_HOLDOUT_MONTHS meses;
    4. cortes de winsorizacao (p1/p99 por tipo_doc) calculados SO no
       painel_train e aplicados ao painel_train e ao painel_test (mont_mi_w);
    5. regua (media/desvio de mont_mi_w) SO no painel_train -> ruler.json;
       mont_mi_z = (mont_mi - mean)/std (bruto, a coluna usada pelos modelos) e
       mont_mi_wz = (mont_mi_w - mean)/std (referencia) nos dois paineis. base_users_sha256 (calculado
       em main) e gravado no ruler.json; None nao grava a chave (chamadas diretas sem base_users).
    area_depto ja deve estar normalizado (_fill_area_depto em main).
    """
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_TRAIN))
        & (df["data_lancto"] <= pd.Timestamp(END_TRAIN))
    )
    train_df = df.loc[mask]
    train_df = _attach_lookup(train_df, dias_lookup, ["dias_ultimo", "e_primeiro"])
    train_df = _attach_lookup(train_df, var_3m_lookup, ["log1p_var_median_3m"])
    train_df = train_df.reset_index(drop=True)
    train_df = _drop_missing_amount(train_df, "treino")

    _save_iqr_dictionary(DICT_IQR_PATH, train_df, multiplier=float(IQR_MULTIPLIER))
    _log_event("salvar dict_iqr.json", {"arquivo": str(DICT_IQR_PATH), "feature": "mont_mi", "linhas": len(train_df)})

    # Split temporal: painel_test = ultimos TEST_HOLDOUT_MONTHS meses (cutoff, END_TRAIN];
    # painel_train = meses anteriores. Mede deriva temporal e preserva a continuidade das series.
    cutoff = _temporal_holdout_cutoff(END_TRAIN, TEST_HOLDOUT_MONTHS)
    test_mask = _temporal_split_mask(train_df["data_lancto"], cutoff)
    tipo_doc = train_df["tipo_doc"].astype(str).to_numpy(dtype=object)
    counts_by_tipo_doc = {}
    for key in sorted(pd.unique(tipo_doc)):
        in_group = tipo_doc == key
        n_test_grp = int((in_group & test_mask).sum())
        n_grp = int(in_group.sum())
        counts_by_tipo_doc[str(key)] = {"total": n_grp, "treino": n_grp - n_test_grp, "teste": n_test_grp}
    _log_event(
        "split temporal train/test",
        {
            "cutoff": str(cutoff.date()),
            "end_train": END_TRAIN,
            "holdout_meses": int(TEST_HOLDOUT_MONTHS),
            "por_tipo_doc": counts_by_tipo_doc,
        },
    )

    train_split_df = train_df.loc[~test_mask].reset_index(drop=True)
    test_split_df = train_df.loc[test_mask].reset_index(drop=True)
    del train_df

    cuts = _winsor_cuts_by_tipo_doc(train_split_df, column="mont_mi")
    train_split_df["mont_mi_w"], _ = _apply_winsor_cuts(train_split_df, cuts, column="mont_mi")
    test_split_df["mont_mi_w"], n_fallback = _apply_winsor_cuts(test_split_df, cuts, column="mont_mi")
    _log_event(
        "winsorizacao (cortes do painel_train)",
        {
            **_winsor_cuts_to_json(cuts),
            "painel_test_linhas_corte_global": n_fallback,
        },
    )

    mean_train = float(train_split_df["mont_mi_w"].mean())
    std_train = float(train_split_df["mont_mi_w"].std(ddof=0))
    if not np.isfinite(std_train) or std_train == 0.0:
        std_train = 1.0

    _save_standardization_ruler(RULER_PATH, mean_train, std_train, cuts, base_users_sha256=base_users_sha256)
    _log_event(
        "salvar ruler.json",
        {"arquivo": str(RULER_PATH), "mean": mean_train, "std": std_train, "base_users_sha256": base_users_sha256},
    )

    for panel in (train_split_df, test_split_df):
        panel["mont_mi_z"] = (panel["mont_mi"] - mean_train) / std_train
        panel["mont_mi_wz"] = (panel["mont_mi_w"] - mean_train) / std_train

    train_split_df = _add_cyclical_date(train_split_df)
    train_split_df = _add_tipo_doc_hot(train_split_df)

    test_split_df = _add_cyclical_date(test_split_df)
    test_split_df = _add_tipo_doc_hot(test_split_df)

    cols = [c for c in TRAIN_COLS if c in train_split_df.columns]
    subset = train_split_df[cols]
    test_subset = test_split_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_TRAIN_PATH
    _write_panel(subset, out_path, "painel_train.parquet")

    test_out_path = PANEL_TEST_PATH
    _write_panel(test_subset, test_out_path, "painel_test.parquet")

    return out_path


def _add_score_features(frame: pd.DataFrame, mean_train: float, std_train: float) -> pd.DataFrame:
    """Features do painel_score sobre linhas com lookups anexados e mont_mi nao nulo (score e contexto)."""
    frame["mont_mi_z"] = (frame["mont_mi"] - mean_train) / std_train
    frame = _add_cyclical_date(frame)
    frame = _add_tipo_doc_hot(frame)
    return frame[[c for c in SCORE_COLS if c in frame.columns]]


def _tcn_key_codes(values: pd.Series) -> np.ndarray:
    """Codigos inteiros com a mesma igualdade de values.astype(str) (chave de grupo do TCN; NaN -> "nan"),
    sem materializar uma string por linha quando a coluna e category."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        cat_str = [str(c) for c in values.cat.categories] + ["nan"]  # codigo -1 (NaN) -> ultimo = "nan"
        return pd.factorize(pd.Index(cat_str, dtype=object))[0].astype(np.int64)[values.cat.codes.to_numpy()]
    return pd.factorize(values.astype(str))[0].astype(np.int64)


def _select_score_context(df: pd.DataFrame, n_rows: int = TCN_CONTEXT_ROWS) -> pd.DataFrame:
    """Linhas de df (indice preservado) que formam o contexto do TCN, na ordem do TCN.

    Para cada grupo (emp, destino, area_depto) presente no painel_score (START_SCORE..END_SCORE, mont_mi
    nao nulo): as ultimas n_rows linhas com data_lancto < START_SCORE e mont_mi nao nulo (as linhas que um
    painel teria), pela ordem do TCN: chaves como str, data_lancto, id como str. Preselecao exata por
    codigos inteiros: so entram linhas com menos de n_rows linhas estritamente posteriores no grupo; as
    strings (e o desempate por id) so sao montadas nesse subconjunto.
    """
    if n_rows <= 0 or len(df) == 0:
        return df.iloc[0:0]
    dates = df["data_lancto"]
    valid = pd.to_numeric(df["mont_mi"], errors="coerce").notna().to_numpy(dtype=bool)
    pre = valid & (dates < pd.Timestamp(START_SCORE)).to_numpy(dtype=bool)
    in_score = valid & ((dates >= pd.Timestamp(START_SCORE)) & (dates <= pd.Timestamp(END_SCORE))).to_numpy(dtype=bool)
    if not pre.any() or not in_score.any():
        return df.iloc[0:0]
    codes = pd.DataFrame({k: _tcn_key_codes(df[k]) for k in TCN_GROUP_KEYS})
    gid = codes.groupby(TCN_GROUP_KEYS, sort=False).ngroup().to_numpy(dtype=np.int64)
    cand = pre & np.isin(gid, np.unique(gid[in_score]))
    if not cand.any():
        return df.iloc[0:0]
    pos = np.flatnonzero(cand)
    later = pd.Series(dates.to_numpy()[pos]).groupby(gid[pos], sort=False).rank(method="min", ascending=False)
    pos = pos[(later <= n_rows).to_numpy()]
    sub = df.iloc[pos]
    keys = pd.DataFrame({k: sub[k].astype(str).to_numpy() for k in TCN_GROUP_KEYS}, index=sub.index)
    keys["data_lancto"] = pd.to_datetime(sub["data_lancto"]).to_numpy()
    keys["id"] = sub["id"].astype(str).to_numpy()
    keys = keys.sort_values(TCN_GROUP_KEYS + ["data_lancto", "id"], kind="mergesort")
    keys = keys.groupby(TCN_GROUP_KEYS, sort=False).tail(n_rows)
    return df.loc[keys.index]


def build_score_context(
    df: pd.DataFrame,
    dias_lookup: pd.DataFrame,
    var_3m_lookup: pd.DataFrame,
    mean_train: float,
    std_train: float,
) -> Path:
    """Grava painel_score_context.parquet (contrato C2): contexto do TCN anterior a START_SCORE.

    Mesmas colunas (SCORE_COLS) e calculos do painel_score (lookups da base completa, mont_mi_z na regua
    do ruler.json, datas ciclicas, tipo_doc_hot), ordenado como o TCN ordena. Essas linhas nunca sao
    pontuadas: servem so para completar as primeiras janelas de cada grupo no score.
    """
    ctx = _select_score_context(df)
    ctx = _attach_lookup(ctx, dias_lookup, ["dias_ultimo", "e_primeiro"])
    ctx = _attach_lookup(ctx, var_3m_lookup, ["log1p_var_median_3m"])
    ctx = ctx.reset_index(drop=True)
    ctx["mont_mi"] = pd.to_numeric(ctx["mont_mi"], errors="coerce").astype("float64").to_numpy()
    subset = _add_score_features(ctx, mean_train, std_train)
    out_path = PANEL_SCORE_CONTEXT_PATH
    _write_panel(subset, out_path, "painel_score_context.parquet")
    n_groups = int(len(subset[TCN_GROUP_KEYS].drop_duplicates())) if len(subset) else 0
    _log_event(
        "contexto do TCN no score",
        {"linhas": len(subset), "grupos": n_groups, "linhas_por_grupo_max": int(TCN_CONTEXT_ROWS), "arquivo": str(out_path)},
    )
    return out_path


def _warn_base_users_drift(base_users_sha256: str) -> None:
    """Avisa (sem falhar) quando a base_users do score difere da usada no treino do ruler.json.

    A base_users e atualizada mensalmente, entao a divergencia e esperada e so sinaliza que area_depto
    pode ter sido mapeada de forma diferente do treino. ruler.json sem a chave nao e comparado.
    """
    train_sha256 = _load_ruler_base_users_sha256(RULER_PATH)
    if train_sha256 is None or train_sha256 == base_users_sha256:
        _log_event(
            "base_users - drift treino x score",
            {"base_users_sha256_treino": train_sha256, "base_users_sha256_score": base_users_sha256, "divergente": False},
        )
        return
    _warn(
        "aviso - base_users diferente do treino",
        f"sha256 da base_users no score ({base_users_sha256}) difere do gravado no ruler.json ({train_sha256}); "
        "area_depto pode divergir do treino. Considere retreinar.",
    )


def _log_new_area_depto_rate(score_panel: pd.DataFrame) -> None:
    """Registra o % de linhas do painel_score cuja area_depto nao aparece no painel_train.

    Le so a coluna area_depto de PANEL_TRAIN_PATH; sem painel_train gravado o item nao e registrado.

    Args:
        score_panel: painel_score ja montado (coluna area_depto).
    """
    if not PANEL_TRAIN_PATH.exists():
        return
    train_areas = set(pq.read_table(PANEL_TRAIN_PATH, columns=["area_depto"]).column(0).to_pylist())
    n_rows = len(score_panel)
    n_new = int((~score_panel["area_depto"].astype(str).isin(train_areas)).sum())
    _log_event(
        "area_depto - score fora do painel_train",
        {"linhas_score": n_rows, "linhas_area_nova": n_new, "pct_area_nova": (100.0 * n_new / n_rows) if n_rows else 0.0},
    )


def build_score(
    df: pd.DataFrame,
    dias_lookup: pd.DataFrame,
    var_3m_lookup: pd.DataFrame,
    base_users_sha256: str | None = None,
) -> Path:
    """Filtra START_SCORE..END_SCORE, adiciona features e salva painel_score.parquet.

    Usa o ruler.json existente (nao recalcula): mont_mi_z = (mont_mi - mean)/std, a mesma coluna
    dos paineis de treino/teste. mont_mi nulo e descartado (mesma politica do treino).
    Lookups anexados por alinhamento de indice. Grava tambem painel_score_context.parquet
    (build_score_context), nos modos normal e --score-only.
    base_users_sha256 (calculado em main) e comparado ao do ruler.json (_warn_base_users_drift);
    None pula a comparacao. Registra tambem o % de area_depto do score ausente no painel_train.
    """
    mask = (
        (df["data_lancto"] >= pd.Timestamp(START_SCORE))
        & (df["data_lancto"] <= pd.Timestamp(END_SCORE))
    )
    score_df = df.loc[mask]
    score_df = _attach_lookup(score_df, dias_lookup, ["dias_ultimo", "e_primeiro"])
    score_df = _attach_lookup(score_df, var_3m_lookup, ["log1p_var_median_3m"])
    score_df = score_df.reset_index(drop=True)
    score_df = _drop_missing_amount(score_df, "score")

    mean_train, std_train = _load_standardization_ruler(RULER_PATH)
    if not np.isfinite(std_train) or std_train == 0.0:
        raise ValueError(f"Desvio padrão inválido na régua: {std_train}")
    if base_users_sha256 is not None:
        _warn_base_users_drift(base_users_sha256)

    subset = _add_score_features(score_df, mean_train, std_train)
    _log_new_area_depto_rate(subset)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PANEL_SCORE_PATH
    _write_panel(subset, out_path, "painel_score.parquet")
    build_score_context(df, dias_lookup, var_3m_lookup, mean_train, std_train)

    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de features (train/test e score).")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Gera apenas painel_score usando o ruler.json existente, sem recalcular ruler.json/dict_iqr.json.",
    )
    args = parser.parse_args()
    main(score_only=args.score_only)
