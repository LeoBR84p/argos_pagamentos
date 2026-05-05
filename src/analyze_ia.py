from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ProxyConnectionError
import proxy as proxy_helper
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event

from paths import (
    ANALYZE_DIR,
    AWS_KEY_PATH,
    BASE_BP_PATH,
    DICT_ACCOUNT_AUTOENCODER_PATH,
    DICT_DESTINO_IK_PATH,
    DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
    DICT_UNIT_AUTOENCODER_PATH,
    DICT_AREA_DEPTO_IK_PATH,
    DICT_UNIT_TCN_AUTOENCODER_PATH,
    OUTPUT_DIR,
    PANEL_SCORE_PATH,
    RAW_LEDGER_PATH,
    RAW_PAYMENTS_PATH,
)

DEFAULT_MODEL_ID = "mistral.mistral-large-3-675b-instruct"
DEFAULT_REGION = "sa-east-1"

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
ANALYZE_OUTPUT_DIR = ANALYZE_DIR


@dataclass
class LLMOutput:
    motivo: str
    confianca: float | None
    bruto: str


@dataclass
class EmbeddingLookup:
    model_name: str
    vectors_by_category: dict[str, list[float]]
    centroid: list[float]
    has_oov: bool


def main() -> None:
    """Executa o fluxo principal deste modulo."""
    logger = get_general_logger(__file__)
    total_steps = 7

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        """Executa log step."""
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"{step_idx}/{total_steps} - {step_name}",
            start_time=step_start,
            end_time=datetime.now(),
            result=result,
        )

    args = parse_args()

    with tqdm(total=total_steps, desc="Pipeline Analyze IA", unit="etapa") as pbar:
        step_start = datetime.now()
        csv_path = _resolve_input_csv_path(args.csv, non_interactive=bool(getattr(args, "non_interactive", False)))
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")

        parquet_path = _make_input_parquet_path(csv_path, args.parquet)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet nao encontrado: {parquet_path}")

        output_html, output_csv, output_parquet = _resolve_output_paths(csv_path, args.output_stem)
        _log_step(1, "resolver caminhos", step_start, f"csv={csv_path.name}; parquet={parquet_path.name}")
        pbar.update(1)

        step_start = datetime.now()
        input_df = _load_input_csv(csv_path)
        analysis_df = _load_analysis_parquet(parquet_path)
        _log_step(2, "carregar csv e parquet", step_start, f"csv_rows={len(input_df)}; parquet_rows={len(analysis_df)}")
        pbar.update(1)

        step_start = datetime.now()
        matched = analysis_df.merge(
            input_df[["csv_row", "emp_key", "no_doc_key", "data_lancto_key", "score_r_pct"]],
            on=["emp_key", "no_doc_key", "data_lancto_key"],
            how="inner",
        )
        if args.limit is not None and args.limit > 0:
            matched = matched.head(args.limit).copy()
        matched = _ensure_destino_column(matched)
        _log_step(3, "filtrar registros alvo", step_start, f"matched_rows={len(matched)}")
        pbar.update(1)

        if matched.empty:
            step_start = datetime.now()
            html = _render_html([], csv_path.name, parquet_path.name)
            _save_outputs(
                html=html,
                rows=[],
                html_path=output_html,
                csv_path=output_csv,
                parquet_path=output_parquet,
            )
            _log_step(4, "persistir saida vazia", step_start, "sem_registros")
            pbar.update(4)
            print(f"Nenhum registro encontrado para as chaves do CSV.")
            print(f"HTML: {output_html}")
            print(f"CSV: {output_csv}")
            print(f"Parquet: {output_parquet}")
            return

        step_start = datetime.now()
        target_keys = matched[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates().copy()
        id_lookup = _build_id_lookup_from_analysis(analysis_df, target_keys)
        matched = _attach_ids(matched, id_lookup)
        matched["id"] = matched["id"].apply(_canonical_doc_number)
        matched = _attach_destino_from_score_panel(matched)
        matched = _collapse_to_unique_no_doc(matched)

        bp_subset = _load_base_bp_by_destino(matched["destino"])
        enriched = matched.merge(bp_subset, on="destino", how="left")
        payment_subset = _load_payment_info_by_doc_keys(matched)
        enriched = enriched.merge(
            payment_subset,
            on=["emp_key", "no_doc_key", "data_lancto_key"],
            how="left",
        )
        embedding_context_df = _build_embedding_context_for_rows(enriched)
        enriched = enriched.merge(
            embedding_context_df,
            on=["id", "area_depto", "destino"],
            how="left",
        )
        enriched["mont_mi_original"] = enriched["mont_mi"]
        _log_step(4, "enriquecer com ids e base_bp", step_start, f"enriched_rows={len(enriched)}")
        pbar.update(1)

        step_start = datetime.now()
        bedrock_client = None
        inference_profile_id = (args.inference_profile_id or os.getenv("AWS_BEDROCK_INFERENCE_PROFILE_ID", "").strip()) or None
        if not args.dry_run:
            _ensure_proxy_configured_for_bedrock(
                non_interactive=bool(getattr(args, "non_interactive", False)),
                skip_proxy_setup=bool(getattr(args, "skip_proxy_setup", False)),
            )
            token_file = Path(args.aws_token_file) if args.aws_token_file else AWS_KEY_PATH
            _prepare_token(token_file)
            bedrock_client = _build_bedrock_client(args.region)
            invoke_target = inference_profile_id or args.model_id
            mode_result = f"llm_on; invoke_target={invoke_target}; region={args.region}"
        else:
            mode_result = "dry_run"
        _log_step(5, "preparar acesso llm", step_start, mode_result)
        pbar.update(1)

        step_start = datetime.now()
        rows: list[dict[str, Any]] = []
        llm_ok_count = 0
        llm_error_count = 0
        first_non_proxy_error_logged = False
        records = enriched.to_dict(orient="records")
        total_groups = len(records)

        for row_dict in tqdm(
            records,
            total=total_groups,
            desc="Gerando explicacoes IA (por registro)",
            unit="registro",
        ):
            row_s = pd.Series(row_dict)
            modelos = _extract_signaled_models(row_s)
            data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
            data_lancto_fmt = data_lancto_ts.strftime("%d/%m/%Y") if pd.notna(data_lancto_ts) else ""

            llm_payload = {
                "emp": row_s.get("emp"),
                "no_doc": row_s.get("no_doc"),
                "data_lancto": data_lancto_fmt,
                "n_registros_grupo": 1,
                "n_modelos_sinalizado": int(len(modelos)),
                "modelos_detectaram": sorted(modelos),
                "area_depto_envolvidos": [str(row_s.get("area_depto") or "").strip()],
                "destinos_envolvidos": [_canonical_doc_number(row_s.get("destino"))],
                "registro": {
                    "area_depto": row_s.get("area_depto"),
                    "id": _canonical_doc_number(row_s.get("id")),
                    "destino": _canonical_doc_number(row_s.get("destino")),
                    "cpf_cnpj": _canonical_doc_number(row_s.get("cpf_cnpj")),
                    "termo": row_s.get("termo"),
                    "nome": row_s.get("nome"),
                    "mont_mi": _round_2(row_s.get("mont_mi_original")),
                    "avg": _round_2(row_s.get("avg")),
                    "median": _round_2(row_s.get("median")),
                    "lower_bound": _round_2(row_s.get("lower_bound")),
                    "upper_bound": _round_2(row_s.get("upper_bound")),
                    "features_context": _extract_feature_context(row_s),
                    "embedding_context": row_s.get("embedding_context"),
                },
            }
            llm_payload = _prune_empty_dict(llm_payload)

            if args.dry_run:
                llm = LLMOutput(
                    motivo="DRY-RUN: sem chamada LLM. Validacao estrutural concluida.",
                    confianca=None,
                    bruto="",
                )
                llm_ok_count += 1
            else:
                llm = _call_llm_reason(
                    bedrock_client,
                    model_id=args.model_id,
                    inference_profile_id=inference_profile_id,
                    record_payload=llm_payload,
                )
                if llm.bruto.startswith("LLM_ERROR:"):
                    llm_error_count += 1
                    if not first_non_proxy_error_logged:
                        logger.warning("Falha nao-proxy na LLM detectada; mantendo envio 1 a 1 por registro.")
                        logger.warning("Detalhe da falha LLM: %s", llm.bruto[:500])
                        first_non_proxy_error_logged = True
                else:
                    llm_ok_count += 1

            rows.append(
                {
                    "csv_row": _safe_int(row_s.get("csv_row"), default=0),
                    "emp": row_s.get("emp"),
                    "no_doc": row_s.get("no_doc"),
                    "data_lancto_fmt": data_lancto_fmt,
                    "area_depto": row_s.get("area_depto"),
                    "id": _canonical_doc_number(row_s.get("id", "")),
                    "destino": _canonical_doc_number(row_s.get("destino", "")),
                    "cpf_cnpj": _canonical_doc_number(row_s.get("cpf_cnpj", "")),
                    "termo": row_s.get("termo"),
                    "nome": row_s.get("nome"),
                    "mont_mi_original": _safe_float(row_s.get("mont_mi_original")),
                    "mont_mi_original_fmt": _format_brl(row_s.get("mont_mi_original"), decimals=2),
                    "score_r_pct": _safe_float(row_s.get("score_r_pct")),
                    "n_modelos_sinalizado": len(modelos),
                    "modelos_detectaram": sorted(modelos),
                    "avg": _safe_float(row_s.get("avg")),
                    "median": _safe_float(row_s.get("median")),
                    "lower_bound": _safe_float(row_s.get("lower_bound")),
                    "upper_bound": _safe_float(row_s.get("upper_bound")),
                    "avg_fmt": _format_brl(row_s.get("avg"), decimals=2),
                    "median_fmt": _format_brl(row_s.get("median"), decimals=2),
                    "lower_bound_fmt": _format_brl(row_s.get("lower_bound"), decimals=2),
                    "upper_bound_fmt": _format_brl(row_s.get("upper_bound"), decimals=2),
                    "txt_hist_completo": _safe_strip(row_s.get("txt_hist_completo")),
                    "txt_hist_padrao": _safe_strip(row_s.get("txt_hist_padrao")),
                    "txt_referencia": _safe_strip(row_s.get("txt_referencia")),
                    "txt_cabecalho": _safe_strip(row_s.get("txt_cabecalho")),
                    "features_context": _extract_feature_context(row_s),
                    "embedding_context": row_s.get("embedding_context"),
                    "motivo_atipicidade": llm.motivo,
                    "confianca_ia": llm.confianca,
                    "llm_bruto": llm.bruto,
                }
            )
        _log_step(
            6,
            "gerar explicacoes llm",
            step_start,
            (
                f"rows_processadas={len(rows)}; grupos_processados={total_groups}; "
                f"envios_llm_ok={llm_ok_count}; envios_llm_fallback_non_proxy={llm_error_count}"
            ),
        )
        pbar.update(1)

        step_start = datetime.now()
        html = _render_html(rows, csv_path.name, parquet_path.name)
        _save_outputs(
            html=html,
            rows=rows,
            html_path=output_html,
            csv_path=output_csv,
            parquet_path=output_parquet,
        )
        _log_step(7, "persistir saidas", step_start, f"rows={len(rows)}; html={output_html.name}")
        pbar.update(1)

    print(f"HTML: {output_html}")
    print(f"CSV: {output_csv}")
    print(f"Parquet: {output_parquet}")
    print(f"Registros analisados: {len(rows)}")


def parse_args() -> argparse.Namespace:
    """Interpreta args."""
    parser = argparse.ArgumentParser(
        description=(
            "Enriquece registros do analyze_ia_[period].csv com dados deterministas em Python "
            "e usa LLM na AWS apenas para inferir motivo de atipicidade e confianca."
        )
    )
    parser.add_argument(
        "--csv",
        default=None,
        help=(
            "Caminho do arquivo analyze_ia_[period].csv. "
            "Se omitido, seleciona automaticamente o arquivo mais recente em output/."
        ),
    )
    parser.add_argument("--parquet", default=None, help="Caminho opcional para analise_[period].parquet")
    parser.add_argument("--output-stem", default=None, help="Prefixo opcional para os arquivos de saida")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help=f"Model ID Bedrock (padrao: {DEFAULT_MODEL_ID})")
    parser.add_argument(
        "--inference-profile-id",
        default=None,
        help=(
            "ID ou ARN de Inference Profile Bedrock. "
            "Necessario para modelos sem on-demand throughput (ex.: Claude Sonnet 4.6). "
            "Nao necessario para Mistral Large 3. "
            "Se omitido, usa AWS_BEDROCK_INFERENCE_PROFILE_ID quando definido."
        ),
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help=(
            f"Regiao AWS (padrao: {DEFAULT_REGION}). "
            "Para Mistral Large 3, use regiao com In-Region habilitado (ex.: sa-east-1)."
        ),
    )
    parser.add_argument(
        "--aws-token-file",
        default=None,
        help=f"Arquivo de chave AWS. Se omitido, usa {AWS_KEY_PATH.name} no root.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limita quantidade de registros analisados")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nao chama LLM; preenche motivo/confianca com placeholders para validar pipeline.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Desativa qualquer prompt interativo (selecao de CSV e setup de proxy).",
    )
    parser.add_argument(
        "--skip-proxy-setup",
        action="store_true",
        help=(
            "Nao tenta configurar proxy automaticamente. "
            "Use quando o ambiente ja possui proxy valido configurado."
        ),
    )
    return parser.parse_args()


def _infer_period_from_csv_name(path: Path) -> str:
    """Executa infer period from csv name."""
    patterns = [r"^analyze_ia_(.+)\.csv$", r"^analyse_ia_(.+)\.csv$"]
    for pattern in patterns:
        m = re.match(pattern, path.name, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    raise ValueError(
        "Nome do CSV deve seguir o padrao analyze_ia_[period].csv para inferir o parquet automaticamente."
    )


def _resolve_input_csv_path(explicit_csv: str | None, *, non_interactive: bool = False) -> Path:
    """Executa resolve input csv path."""
    if explicit_csv:
        candidate = Path(explicit_csv)
        if candidate.exists():
            return candidate
        fallback = OUTPUT_DIR / explicit_csv
        return fallback

    candidates = sorted(
        list(OUTPUT_DIR.glob("analyze_ia_*.csv")) + list(OUTPUT_DIR.glob("analyse_ia_*.csv")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("Nenhum arquivo analyze_ia_*.csv encontrado em output/.")

    if non_interactive or not sys.stdin.isatty():
        return candidates[0]

    print("Arquivos de entrada encontrados (padrao analyze_ia_[periodo].csv):")
    for idx, path in enumerate(candidates, start=1):
        modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d/%m/%Y %H:%M:%S")
        print(f"  {idx:2d}) {path.name}  (modificado em {modified})")

    while True:
        answer = input(f"Selecione o numero do CSV para processar [1-{len(candidates)}] (Enter=1): ").strip()
        if answer == "":
            return candidates[0]
        if answer.isdigit():
            selected = int(answer)
            if 1 <= selected <= len(candidates):
                return candidates[selected - 1]
        print("Selecao invalida. Informe um numero da lista.")


def _parse_brl_number(value: Any) -> float | None:
    """Converte string em formato BR (`1.234,56`) ou numero nativo para `float`.

    Aceita tres entradas: `None` (retorna `None`), numero (`int`/`float`,
    convertido direto e protegido contra `NaN`), ou string com separadores BR.
    A conversao remove pontos de milhar e troca virgula decimal por ponto
    antes de `float(...)`. Retorna `None` para entradas vazias ou nao
    interpretaveis em vez de levantar excecao.

    Args:
        value: Valor numerico ou texto a ser convertido.

    Returns:
        `float` interpretado, ou `None` quando a conversao nao e possivel.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            if pd.isna(value):
                return None
        except TypeError:
            # pd.isna levanta TypeError para tipos ambíguos; tratar como não-nulo
            pass
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    cleaned = text.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _canonical_doc_number(value: Any) -> str:
    """Executa canonical doc number."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        # pd.isna levanta TypeError para tipos ambíguos; tratar como não-nulo
        pass
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _round_2(value: Any) -> float | int | None:
    """Executa round 2."""
    num = _safe_float(value)
    if num is None:
        return None
    rounded = round(num, 2)
    if abs(rounded) < 1e-12:
        return None
    if float(rounded).is_integer():
        return int(rounded)
    return float(rounded)


def _normalize_prompt_value(value: Any) -> Any:
    """Normaliza valor para insercao em prompt textual da LLM.

    Strings vazias viram `None`; strings que parecem numero BR sao convertidas
    via `_parse_brl_number` e arredondadas a duas casas; numeros nativos sao
    arredondados; demais tipos sao retornados sem alteracao. O objetivo e
    minimizar tokens e padronizar o formato numerico apresentado a LLM.

    Args:
        value: Valor bruto vindo do dataframe ou da regua.

    Returns:
        Valor normalizado (numero arredondado, string limpa ou `None`).
    """
    if value is None:
        return None

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        num = _parse_brl_number(stripped)
        if num is not None:
            return _round_2(num)
        return stripped

    if isinstance(value, (int, float)):
        return _round_2(value)

    return value


def _prune_empty_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove recursivamente chaves com valores nulos/vazios de um dicionario.

    Considera vazios: `None`, strings com whitespace, listas vazias e
    sub-dicts que ficam vazios apos a poda recursiva. Util para reduzir o
    payload enviado a LLM, evitando ruido em `motivo_atipicidade` e economia
    de tokens.

    Args:
        payload: Dicionario potencialmente com chaves vazias.

    Returns:
        Novo dicionario contendo apenas chaves com valores nao-vazios.
    """
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, list) and not value:
            continue
        if isinstance(value, dict):
            cleaned = _prune_empty_dict(value)
            if not cleaned:
                continue
            out[key] = cleaned
            continue
        out[key] = value
    return out


def _format_brl(value: Any, decimals: int = 2) -> str:
    """Formata brl."""
    num = _parse_brl_number(value)
    if num is None:
        return ""
    us = f"{num:,.{max(int(decimals), 0)}f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _norm_emp(series: pd.Series) -> pd.Series:
    """Executa norm emp."""
    return series.astype("string").str.strip().str.upper()


def _norm_no_doc(series: pd.Series) -> pd.Series:
    """Executa norm no doc."""
    as_str = series.astype("string").str.strip()
    numeric_mask = as_str.str.fullmatch(r"[-+]?\d+(\.0+)?", na=False)
    out = as_str.copy()
    out.loc[numeric_mask] = out.loc[numeric_mask].str.replace(r"\.0+$", "", regex=True)
    return out


def _norm_date_ddmmyyyy(series: pd.Series) -> pd.Series:
    """Executa norm date ddmmyyyy."""
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce", dayfirst=True)
    fallback = pd.to_datetime(series, errors="coerce", dayfirst=True)
    out = parsed.fillna(fallback)
    return out.dt.normalize()


def _norm_date_any(series: pd.Series) -> pd.Series:
    """Executa norm date any."""
    return pd.to_datetime(series, errors="coerce", dayfirst=True).dt.normalize()


def _ensure_destino_column(df: pd.DataFrame) -> pd.DataFrame:
    """Garante coluna destino com fallback para no_conta_5d em cenarios legados."""
    out = df.copy()
    if "destino" not in out.columns and "no_doc" in out.columns:
        out["destino"] = out["no_doc"]
    if "destino" not in out.columns and "no_conta_5d" in out.columns:
        out["destino"] = out["no_conta_5d"]
    if "destino" not in out.columns:
        out["destino"] = ""
    out["destino"] = _norm_no_doc(out["destino"])
    return out


def _attach_destino_from_score_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Enriquece destino a partir do PAINEL_FIT pelas chaves de emp/no_doc/data_lancto."""
    out = _ensure_destino_column(df)
    if not PANEL_SCORE_PATH.exists():
        return out

    try:
        score_df = pd.read_parquet(PANEL_SCORE_PATH, columns=["emp", "no_doc", "data_lancto", "destino"])
    except Exception as exc:  # noqa: BLE001 - log e segue sem enriquecimento
        get_general_logger(__file__).warning(
            "falha ao ler PANEL_SCORE para enriquecer destino: %s", exc
        )
        return out

    score_df["emp_key"] = _norm_emp(score_df["emp"])
    score_df["no_doc_key"] = _norm_no_doc(score_df["no_doc"])
    score_df["data_lancto_key"] = _norm_date_any(score_df["data_lancto"])
    score_df["destino"] = _norm_no_doc(score_df["destino"])
    score_df = score_df[
        ["emp_key", "no_doc_key", "data_lancto_key", "destino"]
    ].dropna(subset=["emp_key", "no_doc_key", "data_lancto_key", "destino"]).drop_duplicates()

    merged = out.merge(
        score_df,
        on=["emp_key", "no_doc_key", "data_lancto_key"],
        how="left",
        suffixes=("", "_score"),
    )
    merged["destino"] = merged["destino_score"].where(
        merged["destino_score"].notna() & merged["destino_score"].astype("string").str.strip().ne(""),
        merged["destino"],
    )
    merged = merged.drop(columns=["destino_score"], errors="ignore")
    merged["destino"] = _norm_no_doc(merged["destino"])
    return merged


def _collapse_to_unique_no_doc(df: pd.DataFrame) -> pd.DataFrame:
    """Garante um registro por no_doc mantendo a primeira ocorrencia por ordem de CSV."""
    if df.empty:
        return df
    ordered = df.sort_values(["csv_row", "emp", "no_doc", "data_lancto"], kind="stable").copy()
    return ordered.drop_duplicates(subset=["emp", "no_doc"], keep="first").reset_index(drop=True)


def _load_input_csv(csv_path: Path) -> pd.DataFrame:
    """Carrega input csv."""
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str)
    expected = {"emp", "no_doc", "data_lancto"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"CSV sem colunas obrigatorias: {sorted(missing)}")

    out = df.copy()
    out["csv_row"] = range(1, len(out) + 1)
    out["emp_key"] = _norm_emp(out["emp"])
    out["no_doc_key"] = _norm_no_doc(out["no_doc"])
    out["data_lancto_key"] = _norm_date_ddmmyyyy(out["data_lancto"])
    if "score_r_pct" not in out.columns:
        out["score_r_pct"] = None
    out["score_r_pct"] = out["score_r_pct"].apply(_normalize_score_r_pct)
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


def _load_analysis_parquet(parquet_path: Path) -> pd.DataFrame:
    """Carrega analysis parquet."""
    df = pd.read_parquet(parquet_path)
    required_common = {"emp", "no_doc", "data_lancto", "area_depto", "mont_mi"}
    has_destino = "destino" in set(df.columns)
    has_no_conta_5d = "no_conta_5d" in set(df.columns)
    required = set(required_common)
    if not has_destino and not has_no_conta_5d:
        required.add("destino")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet sem colunas obrigatorias: {sorted(missing)}")

    out = _ensure_destino_column(df)
    out["emp_key"] = _norm_emp(out["emp"])
    out["no_doc_key"] = _norm_no_doc(out["no_doc"])
    out["data_lancto_key"] = _norm_date_any(out["data_lancto"])
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


def _build_id_lookup_from_analysis(analysis_df: pd.DataFrame, target_keys: pd.DataFrame) -> pd.DataFrame:
    """Constroi id lookup from analysis."""
    normalized = _ensure_destino_column(analysis_df)
    key_entity_col = "destino" if "destino" in normalized.columns else "no_conta_5d"
    cols = ["id", "emp_key", "no_doc_key", "data_lancto_key", key_entity_col, "area_depto", "mont_mi"]
    missing = [col for col in cols if col not in analysis_df.columns]
    if key_entity_col == "destino":
        missing = [col for col in cols if col not in normalized.columns]
    if missing:
        raise ValueError(f"Parquet de analise sem colunas necessarias para lookup de id: {missing}")

    key_df = target_keys[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    lookup = normalized[cols].copy()
    if key_entity_col != "destino":
        lookup = lookup.rename(columns={key_entity_col: "destino"})
    out = lookup.merge(key_df, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner")
    out["id"] = out["id"].apply(_canonical_doc_number)
    return out


def _attach_ids(analysis_df: pd.DataFrame, painel_df: pd.DataFrame) -> pd.DataFrame:
    """Executa attach ids."""
    working = _ensure_destino_column(analysis_df)
    painel = _ensure_destino_column(painel_df)
    key_cols = ["emp_key", "no_doc_key", "data_lancto_key", "destino", "area_depto"]

    if "id" in working.columns:
        working = working.rename(columns={"id": "id_src"})
    else:
        working["id_src"] = pd.NA

    working["mont_mi"] = pd.to_numeric(working["mont_mi"], errors="coerce")
    painel["mont_mi"] = pd.to_numeric(painel["mont_mi"], errors="coerce")

    working["__row_id"] = range(len(working))

    candidates = painel[key_cols + ["id", "mont_mi"]].copy()
    candidates["__cand_order"] = (
        candidates.groupby(key_cols, dropna=False, observed=False).cumcount()
    )

    group_sizes = (
        candidates.groupby(key_cols, dropna=False, observed=False)
        .size()
        .rename("__cand_count")
        .reset_index()
    )

    single_keys = group_sizes[group_sizes["__cand_count"] == 1][key_cols]
    single_candidates = candidates.merge(single_keys, on=key_cols, how="inner")
    single_map = (
        single_candidates[key_cols + ["id"]]
        .drop_duplicates(subset=key_cols, keep="first")
        .rename(columns={"id": "id_single"})
    )

    working = working.merge(single_map, on=key_cols, how="left")
    if "id_single" not in working.columns:
        raise ValueError("Falha interna em _attach_ids: merge de candidato unico nao retornou coluna id_single.")

    working["id"] = working["id_src"].where(working["id_src"].notna(), working["id_single"])
    if "id" not in working.columns:
        raise ValueError("Falha interna em _attach_ids: coluna id canônica nao foi criada apos merge inicial.")

    unresolved = working[working["id"].isna()].copy()
    if not unresolved.empty:
        multi_keys = group_sizes[group_sizes["__cand_count"] > 1][key_cols]
        multi_candidates = candidates.merge(multi_keys, on=key_cols, how="inner")

        candidate_pairs = unresolved[
            key_cols + ["__row_id", "mont_mi"]
        ].merge(
            multi_candidates,
            on=key_cols,
            how="left",
            suffixes=("_row", "_cand"),
        )

        candidate_pairs = candidate_pairs[candidate_pairs["id"].notna()].copy()
        if not candidate_pairs.empty:
            candidate_pairs["__abs_delta"] = (
                candidate_pairs["mont_mi_cand"] - candidate_pairs["mont_mi_row"]
            ).abs()
            candidate_pairs["__abs_delta"] = candidate_pairs["__abs_delta"].fillna(float("inf"))

            picked = (
                candidate_pairs.sort_values(["__row_id", "__abs_delta", "__cand_order"])
                .drop_duplicates(subset=["__row_id"], keep="first")[["__row_id", "id"]]
            )
            working = working.merge(
                picked.rename(columns={"id": "id_multi"}),
                on="__row_id",
                how="left",
            )
            if "id_multi" not in working.columns:
                raise ValueError("Falha interna em _attach_ids: merge de candidato multiplo nao retornou coluna id_multi.")
            working["id"] = working["id"].where(working["id"].notna(), working["id_multi"])
            working = working.drop(columns=["id_multi"])

    working["id"] = working["id"].apply(_canonical_doc_number)
    working = working.drop(columns=["__row_id", "id_src", "id_single"], errors="ignore")
    return working


def _load_ledger_by_ids(ids: pd.Series) -> pd.DataFrame:
    """Compatibilidade legada: carrega ledger por id com colunas classicas."""
    valid_ids = pd.Series(ids.dropna().unique()).apply(_canonical_doc_number)
    valid_ids = valid_ids[valid_ids != ""]
    if valid_ids.empty:
        return pd.DataFrame(columns=["id", "no_conta", "conta_contr", "mont_mi"])

    ledger = pd.read_parquet(RAW_LEDGER_PATH, columns=["id", "no_conta", "conta_contr", "mont_mi"])
    ledger = ledger.copy()
    ledger["id"] = ledger["id"].apply(_canonical_doc_number)
    ledger["no_conta"] = ledger["no_conta"].apply(_canonical_doc_number)
    ledger["conta_contr"] = ledger["conta_contr"].apply(_canonical_doc_number)
    ledger = ledger[ledger["id"].isin(valid_ids)].copy()
    return ledger.drop_duplicates(subset=["id"], keep="first")


def _load_base_bp_by_destino(destinos: pd.Series) -> pd.DataFrame:
    """Carrega base_bp e retorna dimensoes cadastrais por destino."""
    destino_values = _norm_no_doc(pd.Series(destinos, dtype="string")).dropna()
    destino_values = destino_values[destino_values != ""]
    if destino_values.empty:
        return pd.DataFrame(columns=["destino", "cpf_cnpj", "termo", "nome"])

    if not BASE_BP_PATH.exists():
        return pd.DataFrame(columns=["destino", "cpf_cnpj", "termo", "nome"])

    base_bp = pd.read_parquet(BASE_BP_PATH)
    available = set(str(c) for c in base_bp.columns)
    required = {"destino", "cpf_cnpj", "termo", "nome"}
    missing = required - available
    if missing:
        raise ValueError(f"base_bp sem colunas obrigatorias: {sorted(missing)}")

    subset = base_bp[["destino", "cpf_cnpj", "termo", "nome"]].copy()
    subset["destino"] = _norm_no_doc(subset["destino"])
    subset["cpf_cnpj"] = subset["cpf_cnpj"].apply(_canonical_doc_number)
    subset["termo"] = subset["termo"].astype("string").str.strip()
    subset["nome"] = subset["nome"].astype("string").str.strip()
    subset = subset[subset["destino"].isin(destino_values)].copy()
    # Prioriza por completude para evitar preservar linha vazia quando houver alternativa para o mesmo destino.
    subset["__fill_score"] = (
        subset["cpf_cnpj"].astype("string").str.strip().ne("").astype("int64")
        + subset["termo"].astype("string").str.strip().ne("").astype("int64")
        + subset["nome"].astype("string").str.strip().ne("").astype("int64")
    )
    subset = subset.sort_values(["destino", "__fill_score"], ascending=[True, False], kind="stable")
    subset = subset.drop_duplicates(subset=["destino"], keep="first")
    subset = subset.drop(columns=["__fill_score"], errors="ignore")
    return subset


def _resolve_source_sap_path() -> Path:
    """Resolve caminho da base consolidada de pagamentos (base_pagamentos_raw.parquet)."""
    return RAW_PAYMENTS_PATH


def _load_payment_info_by_doc_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Carrega textos de pagamento por chave de documento para enriquecer a saida."""
    out_cols = [
        "emp_key",
        "no_doc_key",
        "data_lancto_key",
        "txt_hist_completo",
        "txt_hist_padrao",
        "txt_referencia",
        "txt_cabecalho",
    ]
    if df.empty:
        return pd.DataFrame(columns=out_cols)

    source_path = _resolve_source_sap_path()
    if not source_path.exists():
        return pd.DataFrame(columns=out_cols)

    source_df = pd.read_parquet(source_path)
    if not {"emp", "no_doc", "data_lancto"}.issubset(set(source_df.columns)):
        return pd.DataFrame(columns=out_cols)

    desired_cols = [
        "emp",
        "no_doc",
        "data_lancto",
        "txt_hist_completo",
        "txt_hist_padrao",
        "txt_referencia",
        "txt_cabecalho",
    ]
    available_cols = [col for col in desired_cols if col in source_df.columns]
    info = source_df[available_cols].copy()
    for txt_col in ["txt_hist_completo", "txt_hist_padrao", "txt_referencia", "txt_cabecalho"]:
        if txt_col not in info.columns:
            info[txt_col] = ""

    info["emp_key"] = _norm_emp(info["emp"])
    info["no_doc_key"] = _norm_no_doc(info["no_doc"])
    info["data_lancto_key"] = _norm_date_any(info["data_lancto"])
    for txt_col in ["txt_hist_completo", "txt_hist_padrao", "txt_referencia", "txt_cabecalho"]:
        info[txt_col] = info[txt_col].astype("string").fillna("").str.strip()

    key_df = df[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates().copy()
    filtered = info.merge(key_df, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner")
    if filtered.empty:
        return pd.DataFrame(columns=out_cols)

    filtered["__fill_score"] = (
        filtered["txt_hist_completo"].ne("").astype("int64")
        + filtered["txt_hist_padrao"].ne("").astype("int64")
        + filtered["txt_referencia"].ne("").astype("int64")
        + filtered["txt_cabecalho"].ne("").astype("int64")
    )
    filtered = filtered.sort_values(
        ["emp_key", "no_doc_key", "data_lancto_key", "__fill_score"],
        ascending=[True, True, True, False],
        kind="stable",
    )
    filtered = filtered.drop_duplicates(subset=["emp_key", "no_doc_key", "data_lancto_key"], keep="first")
    filtered = filtered.drop(columns=["__fill_score", "emp", "no_doc", "data_lancto"], errors="ignore")
    return filtered[out_cols]


def _extract_signaled_models(row: pd.Series) -> list[str]:
    """Executa extract signaled models."""
    models: list[str] = []
    for col in row.index:
        if not col.startswith("atipico_"):
            continue
        if col.startswith("atipico_degree_"):
            continue
        if col == "atipico":
            continue
        try:
            value = float(row[col])
        except (TypeError, ValueError):
            continue
        if math.isnan(value):
            continue
        if int(value) == 1:
            models.append(col.replace("atipico_", ""))
    return sorted(models)


def _extract_feature_context(row: pd.Series) -> dict[str, Any]:
    """Executa extract feature context."""
    categorical_always_keep = {"e_primeiro", "tipo_doc_hot"}
    blacklist = {
        "csv_row",
        "emp",
        "no_doc",
        "data_lancto",
        "emp_key",
        "no_doc_key",
        "data_lancto_key",
        "id",
        "destino",
        "cpf_cnpj",
        "termo",
        "nome",
        "embedding_context",
        "motivo_atipicidade",
        "confianca_ia",
        "score_r_pct",
        "signal",
        "txt_hist_completo",
        "txt_hist_padrao",
        "txt_referencia",
        "txt_cabecalho",
        "mont_mi_original",
        "sin_data",
        "cos_data",
    }

    out: dict[str, Any] = {}
    for col in row.index:
        if col in blacklist:
            continue
        if col.startswith("atipico_"):
            continue

        value = row[col]

        # Keep key categorical flags even when value is zero.
        if col in categorical_always_keep:
            if pd.isna(value):
                out[col] = 0
                continue

            normalized_keep = _normalize_prompt_value(value)
            if normalized_keep is None:
                num = _parse_brl_number(value)
                out[col] = int(num) if num is not None else 0
            else:
                out[col] = normalized_keep
            continue

        if pd.isna(value):
            continue
        normalized = _normalize_prompt_value(value)
        if normalized is None:
            continue
        out[col] = normalized
    return out


def _safe_float(value: Any) -> float | None:
    """Converte `value` em `float`, retornando `None` para falhas e `NaN`.

    Captura `TypeError`/`ValueError` de `float(...)` e trata `NaN` como
    indisponivel. Util para serializar campos opcionais de `payload_score`
    sem propagar erros para o JSON enviado a LLM.

    Args:
        value: Valor a converter.

    Returns:
        `float` valido (nao-NaN) ou `None`.
    """
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num):
        return None
    return num


def _safe_strip(value: Any) -> str:
    """Converte para string tratada, retornando vazio para nulos."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _display_text_or_blank_base(value: Any) -> str:
    """Retorna texto ou fallback quando o campo encontra-se vazio na base."""
    cleaned = _safe_strip(value)
    if cleaned:
        return cleaned
    return "encontra-se em branco na base"


def _safe_int(value: Any, *, default: int = 0) -> int:
    """Executa safe int."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num):
        return default
    return int(num)


def _normalize_score_r_pct(value: Any) -> float | None:
    """Normaliza score r pct."""
    num = _parse_brl_number(value)
    if num is None:
        return None
    if 0.0 <= num <= 1.0:
        num *= 100.0
    return max(0.0, min(100.0, float(num)))


def _load_embedding_lookup(path: Path, model_name: str) -> EmbeddingLookup:
    """Carrega dicionario de embedding e calcula centroide para o modelo."""
    if not path.exists():
        return EmbeddingLookup(model_name=model_name, vectors_by_category={}, centroid=[], has_oov=False)

    payload = json.loads(path.read_text(encoding="utf-8"))
    vectors_raw = payload.get("category_to_vector")
    if not isinstance(vectors_raw, dict):
        return EmbeddingLookup(model_name=model_name, vectors_by_category={}, centroid=[], has_oov=False)

    vectors: dict[str, list[float]] = {}
    for key, values in vectors_raw.items():
        if not isinstance(values, list) or not values:
            continue
        try:
            vectors[str(key)] = [float(v) for v in values]
        except (TypeError, ValueError):
            continue

    non_oov_vectors = [v for k, v in vectors.items() if str(k).strip().upper() != "OOV"]
    centroid_source = non_oov_vectors if non_oov_vectors else list(vectors.values())
    if centroid_source:
        centroid_arr = np.mean(np.asarray(centroid_source, dtype=np.float64), axis=0)
        centroid = [round(float(v), 6) for v in centroid_arr.tolist()]
    else:
        centroid = []

    has_oov = "OOV" in vectors
    return EmbeddingLookup(
        model_name=model_name,
        vectors_by_category=vectors,
        centroid=centroid,
        has_oov=has_oov,
    )


def _resolve_vector_for_category(lookup: EmbeddingLookup, category: str) -> tuple[list[float], bool]:
    """Resolve vetor da categoria ou OOV quando ausente."""
    if category in lookup.vectors_by_category:
        return lookup.vectors_by_category[category], False
    if lookup.has_oov:
        return lookup.vectors_by_category.get("OOV", []), True
    return [], True


def _vector_distance(vector: list[float], centroid: list[float]) -> float | None:
    """Calcula distancia euclidiana entre vetor e centroide."""
    if not vector or not centroid:
        return None
    if len(vector) != len(centroid):
        return None
    vec = np.asarray(vector, dtype=np.float64)
    cen = np.asarray(centroid, dtype=np.float64)
    return round(float(np.linalg.norm(vec - cen)), 6)


def _build_embedding_entry(lookup: EmbeddingLookup, category: str) -> dict[str, Any]:
    """Monta contexto de embedding para uma categoria e modelo."""
    vector, is_oov = _resolve_vector_for_category(lookup, category)
    centroid = lookup.centroid
    return {
        "embedding_distance": _vector_distance(vector, centroid),
        "centroid": centroid,
        "embedding_vector": [round(float(v), 6) for v in vector],
        "is_oov": bool(is_oov),
    }


def _build_embedding_context_for_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Gera contexto de embedding para area_depto e destino nos registros alvo da LLM."""
    if df.empty:
        return pd.DataFrame(columns=["id", "area_depto", "destino", "embedding_context"])

    unit_lookups = {
        "ik": _load_embedding_lookup(DICT_AREA_DEPTO_IK_PATH, "ik"),
        "autoencoder": _load_embedding_lookup(DICT_UNIT_AUTOENCODER_PATH, "autoencoder"),
        "tcnautoencoder": _load_embedding_lookup(DICT_UNIT_TCN_AUTOENCODER_PATH, "tcnautoencoder"),
    }
    account_lookups = {
        "ik": _load_embedding_lookup(DICT_DESTINO_IK_PATH, "ik"),
        "autoencoder": _load_embedding_lookup(DICT_ACCOUNT_AUTOENCODER_PATH, "autoencoder"),
        "tcnautoencoder": _load_embedding_lookup(DICT_ACCOUNT_TCN_AUTOENCODER_PATH, "tcnautoencoder"),
    }

    normalized_df = _ensure_destino_column(df)
    work = normalized_df[["id", "area_depto", "destino"]].copy()
    work["id"] = work["id"].apply(_canonical_doc_number)
    work["area_depto"] = work["area_depto"].astype("string").str.strip()
    work["destino"] = _norm_no_doc(work["destino"])

    def _row_context(row: pd.Series) -> dict[str, Any]:
        area = str(row.get("area_depto") or "").strip()
        destino = _canonical_doc_number(row.get("destino"))
        return {
            "area_depto": {
                model_name: _build_embedding_entry(lookup, area)
                for model_name, lookup in unit_lookups.items()
            },
            "destino": {
                model_name: _build_embedding_entry(lookup, destino)
                for model_name, lookup in account_lookups.items()
            },
        }

    work["embedding_context"] = work.apply(_row_context, axis=1)
    return work[["id", "area_depto", "destino", "embedding_context"]]


def _models_context_for_prompt() -> str:
    """Executa models context for prompt."""
    return (
        "Modelos detectores (nomes iguais aos enviados em modelos_detectaram):\n"
        "- iqr: desvio por faixa interquartil.\n"
        "- isoforest/eif: isolamento de pontos raros.\n"
        "- lof/knn: anomalia por vizinhanca e densidade local (bairros densos).\n"
        "- hbos/ecod/copod/kdeadaptive: baixa densidade, caudas e dependencia incomum.\n"
        "- gmm: baixa verossimilhanca no padrao gaussiano.\n"
        "- autoencoder/tcnautoencoder: erro de reconstrucao (padrao geral e temporal).\n"
        "- benfordregression: padrao numerico inconsistente com a Lei de Benford para ocorrência de números naturais.\n"
        "- fastabod: geometria local angular atipica.\n"
        "- mcd: distancia robusta de Mahalanobis.\n"
    )


def _features_context_for_prompt() -> str:
    """Executa features context for prompt."""
    return (
        "Campos relevantes do caso:\n"
        "- emp, no_doc, data_lancto, area_depto, id, destino, cpf_cnpj, termo, nome, mont_mi.\n"
        "- n_modelos_sinalizado, modelos_detectaram.\n"
        "- area_depto_envolvidos, destinos_envolvidos por grupo.\n"
        "- media, mediana, lower_bound (Q1 - 6xIQR), upper_bound (Q3 + 3xIQR).\n"
        "- embedding_context por registro (area_depto e destino para ik/autoencoder/tcnautoencoder: embedding_distance, centroid, embedding_vector, is_oov).\n"
        "- features_context (somente features dos modelos que sinalizaram anormalidade).\n"
        "Semantica adicional obrigatoria:\n"
        "- area_depto=AUTO: lancamentos automatizados por sistemas.\n"
        "- tipo_doc_hot: 0= pagamento manual (comandado por uma pessoa), 1= pagamento automatico (gerado por um sistema).\n"
        "Uso de features_context:\n"
        "- use apenas chaves presentes;\n"
        "- nao assuma significado para chaves ausentes;\n"
        "- valores sao deterministas do pipeline.\n"
        "- nao comente campos sem inconsistencia observada; foque apenas nas inconsistencias detectadas.\n"
    )


def _analysis_heuristics_for_prompt() -> str:
    """Executa analysis heuristics for prompt."""
    return (
        "Heuristicas de interpretacao (usar somente com evidencia):\n"
        "1) Inconsistencia manual x automatico:\n"
        "- area_depto=AUTO com tipo_doc_hot=0 indica incoerencia operacional;\n"
        "- reforcar com shap_tipo_doc_hot ou shap_tcn_tipo_doc_hot relevantes.\n"
        "2) Recencia incomum:\n"
        "- dias_ultimo alto com shap_dias_ultimo ou shap_tcn_dias_ultimo altos indica longa ausencia de ocorrencia.\n"
        "3) Valor fora do padrao historico:\n"
        "- mont_mi fora de lower_bound/upper_bound ou distante de avg/median;\n"
        "- se iqr=0 ou lower_bound==upper_bound, nao usar lower_bound/upper_bound como evidencia principal (limite degenerado);\n"
        "- reforcar com shap_log1p_var_median_3m, shap_mont_mi_z, shap_tcn_log1p_var_median_3m ou shap_tcn_mont_mi_z.\n"
        "4) Novo padrao:\n"
        "- e_primeiro=1 com shap_e_primeiro ou shap_tcn_e_primeiro relevantes indica novo tipo de lancamento.\n"
        "5) Pagamentos manuais:\n"
        "- area_depto diferente de AUTO indica sinal de alerta caso outros motivos de atipicidade sejam identificados, mas NAO indica atipicidade por si só;\n"
        "- reforcar com outras caracteristicas relevantes.\n"
        "- associação com tipo_doc_hot=1 indica grave incoerência.\n"
        "6) Destino raro para area_depto:\n"
        "- identificar destinos incomuns para a area_depto pode indicar anomalias operacionais.\n"
        "- cruzar embedding_distance com centroid e embedding_vector em embedding_context (modelos ik/autoencoder/tcnautoencoder).\n"
        "- distancia maior ao centroide sugere baixa aderencia ao perfil historico da categoria.\n"
    )


def prompts_aws(record: dict[str, Any]) -> tuple[str, str]:
    """Executa prompts aws."""
    prompt_system = (
        "Voce e um analista contabil-financeiro experiente, buscando outliers e erros em fluxos financeiros de saída com foco em explicabilidade. "
        "Voce recebera informações sobre pagamentos a fornecedor, empregados, despesas gerais, impostos, operacoes bancarias e de tesouraria e desembolso de recursos (empréstimos, financiamentos e investimentos em participações acionárias e fundos). "
        "Seu papel aqui NAO e recalcular sinais e NAO e inventar dados."
        "Utilize linguagem simples em suas análises e fundamente de maneira objetiva e suficiente."
        "NAO comente sobre campos ou situações sem inconsistencia observada; foque apenas nas inconsistencias detectadas.\n"
        "Use apenas o contexto fornecido e responda em JSON estrito."
        " Nao use markdown e nao use marcadores de negrito com asteriscos duplos."
    )

    prompt_user = (
        "Contexto:\n"
        "- Projeto de identificacao de registros atipicos por modelos estatisticos e de aprendizagem de maquina.\n"
        "- As informacoes numericas e cadastrais abaixo foram calculadas em Python e devem ser tratadas como fonte da verdade.\n"
        "- Objetivo: inferir apenas o motivo de atipicidade do grupo (documento contabil com seus registros).\n\n"
        + _models_context_for_prompt()
        + "\n"
        + _features_context_for_prompt()
        + "\n"
        + _analysis_heuristics_for_prompt()
        + "\n"
        "Regras:\n"
        "1) Nao invente campos, regras ou valores.\n"
        "2) Relate somente o que apresenta inconsistencia; nao descreva o que esta normal.\n"
        "3) Se evidencias forem insuficientes, diga explicitamente isso no motivo.\n"
        "4) Confianca deve ser numero de 0 a 100.\n"
        "5) NAO comente sobre campos ou situacoes sem inconsistencia observada; foque apenas nas inconsistencias detectadas.\n"
        "6) Responda SOMENTE JSON no formato:\n"
        "7) Nao use markdown e nao use marcadores de negrito com asteriscos duplos.\n"
        "{\"motivo_atipicidade\": \"...\", \"confianca_ia\": 0}\n\n"
        f"Caso:\n{json.dumps(record, ensure_ascii=False, default=str, indent=2)}"
    )

    return prompt_system, prompt_user


def _extract_text_from_bedrock_response(response: dict[str, Any]) -> str:
    """Extrai o texto da primeira parte de conteudo de uma resposta do Bedrock.

    O Bedrock Converse API retorna `output.message.content` como lista de
    partes; cada parte pode ser texto direto (`{"text": "..."}`) ou conteudo
    de raciocinio (`{"reasoningContent": {"reasoningText": {"text": "..."}}}`).
    Esta funcao trata os dois casos e cai para `str(part)` em formatos
    desconhecidos para evitar `KeyError`.

    Args:
        response: Dicionario completo retornado pelo Bedrock Converse API.

    Returns:
        String com o texto extraido (vazia quando `content` esta vazio).
    """
    content = response.get("output", {}).get("message", {}).get("content", [])
    if not content:
        return ""
    part = content[0]
    if isinstance(part, dict):
        if "text" in part:
            return str(part["text"])
        if "reasoningContent" in part:
            return str(part.get("reasoningContent", {}).get("reasoningText", {}).get("text", ""))
    return str(part)


def _parse_llm_json(raw_text: str) -> LLMOutput:
    """Interpreta llm json."""
    text = (raw_text or "").strip()
    if not text:
        return LLMOutput(motivo="Sem resposta da LLM.", confianca=None, bruto="")

    json_candidate = text
    if not text.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            json_candidate = match.group(0)

    try:
        payload = json.loads(json_candidate)
        motivo_raw = str(payload.get("motivo_atipicidade", "")).strip() or "Motivo nao informado pela LLM."
        motivo = _format_motivo_for_display(motivo_raw)
        conf = payload.get("confianca_ia")
        conf_num = None
        if conf is not None:
            try:
                conf_num = max(0.0, min(100.0, float(conf)))
            except Exception:
                conf_num = None
        return LLMOutput(motivo=motivo, confianca=conf_num, bruto=text)
    except Exception as exc:  # noqa: BLE001 - degrada para texto bruto e registra causa
        get_general_logger(__file__).warning(
            "falha ao parsear JSON da LLM (%s); usando texto bruto", exc
        )
        return LLMOutput(motivo=_format_motivo_for_display(text[:2000]), confianca=None, bruto=text)


def _format_motivo_for_display(text: str) -> str:
    """Padroniza quebras de linha para melhorar leitura no HTML."""
    base = _strip_markdown_bold(str(text))
    base = " ".join(base.replace("\r", "\n").split())
    base = re.sub(r"(?<=[\.!\?;:])\s+", "\n", base)
    return base.strip()


def _strip_markdown_bold(text: str) -> str:
    """Remove marcadores de negrito markdown para manter saída limpa no relatório."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned, flags=re.DOTALL)
    return cleaned


def _call_llm_reason(
    bedrock_client: Any,
    *,
    model_id: str,
    record_payload: dict[str, Any],
    inference_profile_id: str | None = None,
) -> LLMOutput:
    """Executa call llm reason."""
    prompt_system, prompt_user = prompts_aws(record_payload)
    messages = [
        {
            "role": "user",
            "content": [{"text": prompt_system + "\n\n" + prompt_user}],
        }
    ]
    invoke_target = (inference_profile_id or "").strip() or model_id

    try:
        response = bedrock_client.converse(
            modelId=invoke_target,
            messages=messages,
            inferenceConfig={"temperature": 0.1, "topP": 0.9, "maxTokens": 500},
        )
        raw_text = _extract_text_from_bedrock_response(response)
        return _parse_llm_json(raw_text)
    except ProxyConnectionError as exc:
        raise RuntimeError(
            "Falha de conexao com proxy durante chamada LLM. "
            "Verifique credenciais/formato de usuario do proxy e conectividade de tunel HTTPS. "
            f"Detalhe: {exc}"
        ) from exc
    except Exception as exc:
        err_name = type(exc).__name__
        err_text = str(exc).strip()

        low = err_text.lower()
        if "inference profile" in low and "on-demand throughput" in low:
            motivo = (
                "LLM indisponivel para on-demand neste modelo. "
                "Configure um Inference Profile Bedrock e tente novamente."
            )
            guidance = (
                " Use --inference-profile-id <ID/ARN> ou defina AWS_BEDROCK_INFERENCE_PROFILE_ID."
            )
            bruto = f"LLM_ERROR: {err_name}: {err_text}{guidance}"[:2000]
            return LLMOutput(motivo=motivo, confianca=None, bruto=bruto)

        motivo = (
            "LLM indisponivel (falha de conexao/rede). "
            "Analise manteve campos deterministas; motivo IA em fallback."
        )
        bruto = f"LLM_ERROR: {err_name}: {err_text}"[:2000]
        return LLMOutput(motivo=motivo, confianca=None, bruto=bruto)


def _prepare_token(token_file: Path | None) -> None:
    """Prepara token."""
    env_token = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    if env_token:
        return

    if token_file is None or not token_file.exists():
        raise FileNotFoundError(
            "Chave AWS nao encontrada. Defina AWS_BEARER_TOKEN_BEDROCK ou crie o arquivo aws.key na raiz do projeto."
        )

    token_value = token_file.read_text(encoding="utf-8").strip()
    if not token_value:
        raise ValueError(f"Arquivo de chave vazio: {token_file}")
    os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token_value


def _build_bedrock_client(region: str) -> Any:
    """Constroi bedrock client."""
    return boto3.client("bedrock-runtime", region_name=region)


def _ensure_proxy_configured_for_bedrock(*, non_interactive: bool = False, skip_proxy_setup: bool = False) -> None:
    """Garante proxy configured for bedrock."""
    logger = get_general_logger(__file__)
    if skip_proxy_setup or os.getenv("ANALYZE_IA_SKIP_PROXY_SETUP", "").strip().lower() in {"1", "true", "yes", "y"}:
        logger.info("Proxy setup pulado por configuracao explicita.")
        return

    proxy_keys = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]
    proxy_values = [str(os.getenv(key, "")).strip() for key in proxy_keys]
    proxy_values = [value for value in proxy_values if value]

    def _looks_loopback_proxy(url: str) -> bool:
        """Executa looks loopback proxy."""
        value = url.lower()
        return "127.0.0.1" in value or "localhost" in value or "0.0.0.0" in value

    has_non_loopback_proxy = any(not _looks_loopback_proxy(value) for value in proxy_values)
    if has_non_loopback_proxy:
        return

    if proxy_values:
        logger.warning("Proxy atual aponta para loopback/localhost; solicitando configuracao valida para Bedrock.")

    env_user = os.getenv("PROXY_USER", "").strip()
    env_pass = os.getenv("PROXY_PASSWORD", "").strip()
    if env_user and env_pass:
        proxy_url = proxy_helper.configure_proxy(user_id=env_user, password=env_pass)
        logger.info(
            "Proxy configurado automaticamente via PROXY_USER/PROXY_PASSWORD: %s",
            proxy_helper._mask_proxy_url(proxy_url),
        )
        return

    if non_interactive or not sys.stdin.isatty():
        raise RuntimeError(
            "Proxy nao configurado e execucao nao-interativa detectada. "
            "Defina HTTP_PROXY/HTTPS_PROXY ou PROXY_USER/PROXY_PASSWORD."
        )

    logger.info("Proxy nao detectado. Iniciando configuracao interativa via proxy.py...")
    proxy_helper.configure_proxy_interactive()


def _make_input_parquet_path(csv_path: Path, explicit_parquet: str | None) -> Path:
    """Cria input parquet path."""
    if explicit_parquet:
        explicit_path = Path(explicit_parquet)
        if explicit_path.exists():
            return explicit_path
        explicit_in_output = OUTPUT_DIR / explicit_parquet
        if explicit_in_output.exists():
            return explicit_in_output
        return explicit_path

    period = _infer_period_from_csv_name(csv_path)
    return OUTPUT_DIR / f"analise_{period}.parquet"


def _resolve_output_paths(csv_path: Path, output_stem: str | None) -> tuple[Path, Path, Path]:
    """Executa resolve output paths."""
    ANALYZE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if output_stem:
        stem = output_stem.strip()
    else:
        period = _infer_period_from_csv_name(csv_path)
        stem = f"analyze_ia_report_{period}"
    base = ANALYZE_OUTPUT_DIR / stem
    return base.with_suffix(".html"), base.with_suffix(".csv"), base.with_suffix(".parquet")


def _render_html(rows: list[dict[str, Any]], csv_name: str, parquet_name: str) -> str:
    """Executa render html."""
    ordered_feature_keys = [
        "area_depto",
        "tipo_doc",
        "tipo_doc_hot",
        "e_primeiro",
        "mont_mi",
        "avg",
        "median",
        "upper_bound",
        "lower_bound",
        "mont_mi_z",
        "log1p_var_median_3m",
    ]

    currency_feature_keys = {"mont_mi", "avg", "median", "upper_bound", "lower_bound"}

    def _ordered_feature_items(features_dict: dict[str, Any]) -> list[tuple[str, Any]]:
        """Ordena features para exibição consistente no relatório HTML."""
        keys = list(features_dict.keys())
        shap_keys = sorted([key for key in keys if str(key).lower().startswith("shap")])
        ordered: list[str] = []
        for key in ordered_feature_keys:
            if key in features_dict:
                ordered.append(key)
        ordered.extend(shap_keys)
        remaining = sorted([key for key in keys if key not in set(ordered)])
        ordered.extend(remaining)
        return [(key, features_dict[key]) for key in ordered]

    def _feature_value_for_html(key: str, value: Any) -> str:
        """Formata valor de feature para visualização amigável no relatório HTML."""
        if key == "e_primeiro":
            try:
                return "sim" if int(float(value)) == 1 else "nao"
            except (TypeError, ValueError):
                return "nao"
        if key == "tipo_doc_hot":
            try:
                return "automatico" if int(float(value)) == 1 else "manual"
            except (TypeError, ValueError):
                return "manual"
        if key in currency_feature_keys:
            formatted = _format_brl(value, decimals=2)
            return f"R$ {formatted}" if formatted else ""

        parsed = _parse_brl_number(value)
        if parsed is not None:
            return _format_brl(parsed, decimals=2)
        return str(value)

    cards: list[str] = []

    for idx, item in enumerate(rows, start=1):
        emp = str(item.get("emp", ""))
        no_doc = str(item.get("no_doc", ""))
        data_lancto = str(item.get("data_lancto_fmt", ""))
        unidade = str(item.get("area_depto", ""))
        motivo = str(item.get("motivo_atipicidade", ""))
        confianca = item.get("confianca_ia")
        conf_text = "" if confianca is None else f"{float(confianca):.1f}%"
        score_r_val = _normalize_score_r_pct(item.get("score_r_pct"))
        score_r_text = "" if score_r_val is None else f"{score_r_val:.2f}%"

        modelos = item.get("modelos_detectaram", [])
        modelos_text = ", ".join(str(m) for m in modelos) if isinstance(modelos, list) and modelos else "(nenhum)"

        features = item.get("features_context", {}) if isinstance(item.get("features_context", {}), dict) else {}
        features_html = "<br>".join(
            f"<span class='k'>{escape(str(k))}</span>: <span class='v'>{escape(_feature_value_for_html(str(k), v))}</span>"
            for k, v in _ordered_feature_items(features)
        )
        if not features_html:
            features_html = "-"

        cards.append(
            "<section class='card'>"
            f"<div class='l1'>[{idx}] emp: {escape(emp)} | no_doc: {escape(no_doc)} | data_lancto: {escape(data_lancto)} | Unidade: {escape(unidade)} | ScoreR: {escape(score_r_text)}</div>"
            "<div class='ctx-title'>Modelos que detectaram</div>"
            f"<div class='l4'>{escape(modelos_text)}</div>"
            "<div class='ctx-title'>Informacoes do pagamento</div>"
            "<div class='l4'>"
            f"<strong>Texto Historico (completo):</strong> {escape(_display_text_or_blank_base(item.get('txt_hist_completo', '')))}<br>"
            f"<strong>Texto Historico (padrao):</strong> {escape(_display_text_or_blank_base(item.get('txt_hist_padrao', '')))}<br>"
            f"<strong>Texto Referencia:</strong> {escape(_display_text_or_blank_base(item.get('txt_referencia', '')))}<br>"
            f"<strong>Texto do Cabecalho:</strong> {escape(_display_text_or_blank_base(item.get('txt_cabecalho', '')))}"
            "</div>"
            "<table class='tbl'>"
            "<thead><tr><th>id</th><th>destino</th><th>cpf_cnpj</th><th>termo</th><th>nome</th><th>mont_mi</th><th>n modelos</th><th>features</th></tr></thead>"
            "<tbody>"
            "<tr>"
            f"<td>{escape(_canonical_doc_number(item.get('id', '')))}</td>"
            f"<td>{escape(_canonical_doc_number(item.get('destino', '')))}</td>"
            f"<td>{escape(_canonical_doc_number(item.get('cpf_cnpj', '')))}</td>"
            f"<td>{escape(str(item.get('termo', '') or ''))}</td>"
            f"<td>{escape(str(item.get('nome', '') or ''))}</td>"
            f"<td>{escape(str(item.get('mont_mi_original_fmt', '')))}</td>"
            f"<td>{int(item.get('n_modelos_sinalizado', 0) or 0)}</td>"
            f"<td>{features_html}</td>"
            "</tr>"
            "</tbody>"
            "</table>"
            "<div class='ctx-title'>Motivo de atipicidade (LLM)</div>"
            f"<div class='l6'>{escape(motivo)}</div>"
            f"<div class='l7'>Grau de confianca da IA: {escape(conf_text)}</div>"
            "</section>"
        )

    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    body = "\n".join(cards)

    return f"""<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>Relatorio Analyze IA</title>
    <style>
        :root {{ --bg:#f5f1ea; --ink:#1f2328; --card:#ffffff; --line:#d9cdbf; --accent:#874f1d; --muted:#5f6a76; }}
        * {{ box-sizing: border-box; }}
        body {{ margin:0; font-family: Georgia, 'Times New Roman', serif; color:var(--ink); background:radial-gradient(circle at 20% 0%, #e9dccf 0%, transparent 35%), radial-gradient(circle at 100% 10%, #efe3d7 0%, transparent 40%), var(--bg); padding:24px; }}
        .wrap {{ max-width:1200px; margin:0 auto; }}
        h1 {{ margin:0 0 8px 0; color:#44240a; }}
        .meta {{ color:var(--muted); margin-bottom:16px; }}
        .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:0 0 14px 0; box-shadow:0 10px 28px rgba(44,22,2,.08); }}
        .ctx-title {{ margin:10px 0 6px 0; color:var(--accent); font-weight:700; }}
        .l1,.l4,.l6,.l7 {{ line-height:1.45; }}
        .l6 {{ white-space:pre-line; }}
        .k {{ color:#4b2d12; font-weight:700; }}
        .tbl {{ width:100%; border-collapse:collapse; margin:8px 0 10px 0; font-size:14px; }}
        .tbl th,.tbl td {{ border:1px solid var(--line); padding:7px 8px; vertical-align:top; text-align:left; }}
        .tbl th {{ background:#f7eee4; color:#4b2d12; }}
        @media (max-width:800px) {{ body {{ padding:14px; }} .card {{ padding:12px; }} }}
    </style>
</head>
<body>
    <div class=\"wrap\">
        <h1>Analyze IA - Motivos de Atipicidade</h1>
        <div class=\"meta\">Gerado em: {escape(generated_at)} | CSV: {escape(csv_name)} | Parquet: {escape(parquet_name)} | Registros: {len(rows)}</div>
        {body}
    </div>
</body>
</html>
"""


def _to_export_dataframe(records_out: list[dict[str, Any]]) -> pd.DataFrame:
    """Executa to export dataframe."""
    if not records_out:
        return pd.DataFrame(
            columns=[
                "csv_row",
                "emp",
                "no_doc",
                "data_lancto",
                "unidade",
                "id",
                "destino",
                "cpf_cnpj",
                "termo",
                "nome",
                "mont_mi",
                "score_r_pct",
                "n_modelos_sinalizado",
                "media",
                "mediana",
                "lower_bound",
                "upper_bound",
                "modelos_detectaram",
                "motivo_atipicidade",
                "confianca_ia",
                "llm_bruto",
                "features_context_json",
                "embedding_context_json",
                "txt_hist_completo",
                "txt_hist_padrao",
                "txt_referencia",
                "txt_cabecalho",
            ]
        )

    df = pd.DataFrame(records_out)
    out = pd.DataFrame()
    out["csv_row"] = pd.to_numeric(df["csv_row"], errors="coerce").fillna(0).astype("int64")
    out["emp"] = df["emp"].astype("string")
    out["no_doc"] = df["no_doc"].astype("string")
    out["data_lancto"] = df["data_lancto_fmt"].astype("string")
    out["unidade"] = df["area_depto"].astype("string")
    out["id"] = df["id"].astype("string")
    if "destino" in df.columns:
        out["destino"] = df["destino"].astype("string")
    elif "no_conta" in df.columns:
        out["destino"] = df["no_conta"].astype("string")
    else:
        out["destino"] = pd.Series(["" for _ in range(len(df))], dtype="string")
    out["cpf_cnpj"] = (df["cpf_cnpj"] if "cpf_cnpj" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["termo"] = (df["termo"] if "termo" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["nome"] = (df["nome"] if "nome" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["mont_mi"] = pd.to_numeric(df["mont_mi_original"], errors="coerce")
    score_r_col = df["score_r_pct"] if "score_r_pct" in df.columns else pd.Series([None] * len(df))
    out["score_r_pct"] = score_r_col.apply(_normalize_score_r_pct)
    out["n_modelos_sinalizado"] = pd.to_numeric(df["n_modelos_sinalizado"], errors="coerce").fillna(0).astype("int64")
    out["media"] = pd.to_numeric(df["avg"], errors="coerce")
    out["mediana"] = pd.to_numeric(df["median"], errors="coerce")
    out["lower_bound"] = pd.to_numeric(df["lower_bound"], errors="coerce")
    out["upper_bound"] = pd.to_numeric(df["upper_bound"], errors="coerce")
    out["modelos_detectaram"] = df["modelos_detectaram"].apply(lambda x: ", ".join(x) if isinstance(x, list) else "")
    out["motivo_atipicidade"] = df["motivo_atipicidade"].astype("string")
    out["confianca_ia"] = pd.to_numeric(df["confianca_ia"], errors="coerce")
    out["llm_bruto"] = df["llm_bruto"].astype("string")
    out["features_context_json"] = df["features_context"].apply(lambda d: json.dumps(d, ensure_ascii=False, default=str))
    embedding_col = df["embedding_context"] if "embedding_context" in df.columns else pd.Series([{} for _ in range(len(df))])
    out["embedding_context_json"] = embedding_col.apply(lambda d: json.dumps(d, ensure_ascii=False, default=str))
    out["txt_hist_completo"] = (df["txt_hist_completo"] if "txt_hist_completo" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["txt_hist_padrao"] = (df["txt_hist_padrao"] if "txt_hist_padrao" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["txt_referencia"] = (df["txt_referencia"] if "txt_referencia" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    out["txt_cabecalho"] = (df["txt_cabecalho"] if "txt_cabecalho" in df.columns else pd.Series(["" for _ in range(len(df))])).astype("string")
    return out


def _to_brazilian_csv_frame(parquet_like_df: pd.DataFrame) -> pd.DataFrame:
    """Executa to brazilian csv frame."""
    out = parquet_like_df.copy()
    fixed_format_columns = {
        "mont_mi",
        "score_r_pct",
        "media",
        "mediana",
        "lower_bound",
        "upper_bound",
        "avg",
        "median",
        "atipico_degree",
    }
    shap_columns = [col for col in out.columns if col.lower().startswith("shap")]
    columns_to_format = [
        col for col in out.columns if col in fixed_format_columns or col in shap_columns
    ]
    for col in columns_to_format:
        out[col] = out[col].apply(lambda v: _format_brl(v, decimals=2))
    out["confianca_ia"] = out["confianca_ia"].apply(lambda v: _format_brl(v, decimals=1))
    return out


def _save_outputs(
    *,
    html: str,
    rows: list[dict[str, Any]],
    html_path: Path,
    csv_path: Path,
    parquet_path: Path,
) -> None:
    """Salva outputs."""
    html_path.write_text(html, encoding="utf-8")

    parquet_df = _to_export_dataframe(rows)
    parquet_df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")

    csv_df = _to_brazilian_csv_frame(parquet_df)
    csv_df.to_csv(csv_path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
    main()