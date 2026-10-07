"""Gera relatorio de motivos de atipicidade (LLM via AWS Bedrock) para os documentos do analyze_ia_<periodo>.csv.

Enriquece deterministicamente cada lancamento (sinais dos modelos, regua IQR, cadastro base_bp por destino e
textos do pagamento de base_pagamentos_raw) e usa a LLM apenas para inferir motivo e confianca por documento.
Nao recalcula scores nem sinais dos modelos (isso pertence a outcome_reader.py/probability.py).
"""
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
import pandas as pd
import pyarrow as pa
from botocore.exceptions import ProxyConnectionError
from tqdm import tqdm

import proxy as proxy_helper
from helpers import get_general_logger, log_execution_event
from paths import ANALYZE_DIR, BASE_BP_PATH, OUTPUT_DIR, PANEL_SCORE_PATH, PROJ_DIR, RAW_PAYMENTS_PATH

DEFAULT_MODEL_ID = "mistral.mistral-large-3-675b-instruct"
DEFAULT_REGION = "sa-east-1"

ANALYZE_OUTPUT_DIR = ANALYZE_DIR
ENV_LOCAL_PATH = PROJ_DIR / ".env.local"

# Textos livres do pagamento (base_pagamentos_raw) exibidos no relatorio; nao entram no prompt da LLM.
PAYMENT_TEXT_COLUMNS = ["txt_hist_completo", "txt_hist_padrao", "txt_referencia", "txt_cabecalho"]
PAYMENT_TEXT_LABELS = {
    "txt_hist_completo": "Texto Historico (completo)",
    "txt_hist_padrao": "Texto Historico (padrao)",
    "txt_referencia": "Texto Referencia",
    "txt_cabecalho": "Texto do Cabecalho",
}
BASE_BP_COLUMNS = ["destino", "cpf_cnpj", "termo", "nome"]


@dataclass
class LLMOutput:
    """Resposta interpretada da LLM para um documento.

    Attributes:
        motivo: Motivo de atipicidade em texto livre (ou mensagem de indisponibilidade da LLM).
        confianca: Confianca da LLM em [0, 100]; `None` quando ausente ou nao numerica.
        bruto: Texto bruto devolvido pela LLM; prefixo `LLM_ERROR:` indica falha na chamada.
    """

    motivo: str
    confianca: float | None
    bruto: str


def main() -> None:
    """Executa o pipeline analyze_ia em 7 etapas e grava HTML, CSV e parquet do relatorio.

    Etapas: resolver caminhos; carregar CSV do outcome_reader e dados de analise (parquet
    `analise_<periodo>.parquet` ou, na ausencia dele, painel_score + saidas dos modelos); casar
    registros alvo; enriquecer com ids, textos do pagamento (RAW_PAYMENTS_PATH, por id) e cadastro
    base_bp (por destino); preparar acesso a LLM; gerar uma explicacao por documento
    (emp, no_doc, data_lancto); persistir as saidas em `output/analyze/`.

    Raises:
        FileNotFoundError: Se o CSV de entrada nao existir, ou se nem o parquet de analise nem o
            painel_score existirem.
        RuntimeError: Se o proxy nao puder ser configurado ou houver falha de proxy na chamada LLM.
    """
    logger = get_general_logger(__file__)
    total_steps = 7

    def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
        """Registra a etapa `step_idx` no pipeline_log com inicio em `step_start` e fim agora."""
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
        csv_path = _resolve_input_csv_path(args.csv, non_interactive=bool(args.non_interactive))
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")

        parquet_path = _make_input_parquet_path(csv_path, args.parquet)
        use_score_fallback = not parquet_path.exists()

        output_html, output_csv, output_parquet = _resolve_output_paths(csv_path, args.output_stem)
        analysis_source_label = parquet_path.name if not use_score_fallback else f"{PANEL_SCORE_PATH.name} (fallback)"
        _log_step(1, "resolver caminhos", step_start, f"csv={csv_path.name}; parquet={analysis_source_label}")
        pbar.update(1)

        step_start = datetime.now()
        input_df = _load_input_csv(csv_path)
        if use_score_fallback:
            analysis_df = _load_analysis_from_score_panel(PANEL_SCORE_PATH, input_df)
        else:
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
        _log_step(3, "filtrar registros alvo", step_start, f"matched_rows={len(matched)}")
        pbar.update(1)

        if matched.empty:
            step_start = datetime.now()
            html = _render_html([], csv_path.name, analysis_source_label)
            _save_outputs(
                html=html,
                rows=[],
                html_path=output_html,
                csv_path=output_csv,
                parquet_path=output_parquet,
            )
            _log_step(4, "persistir saida vazia", step_start, "sem_registros")
            pbar.update(4)
            print("Nenhum registro encontrado para as chaves do CSV.")
            print(f"HTML: {output_html}")
            print(f"CSV: {output_csv}")
            print(f"Parquet: {output_parquet}")
            return

        step_start = datetime.now()
        target_keys = matched[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates().copy()
        id_lookup = _build_id_lookup_from_analysis(analysis_df, target_keys)
        matched = _attach_ids(matched, id_lookup)
        matched["id"] = matched["id"].apply(_canonical_doc_number)

        payments_subset = _load_payments_by_ids(matched["id"])
        enriched = matched.merge(payments_subset, on="id", how="left")
        enriched["destino"] = _norm_no_doc(enriched["destino"])
        bp_subset = _load_base_bp_by_destino(enriched["destino"])
        enriched = enriched.merge(bp_subset, on="destino", how="left")
        # mont_mi do painel ja e o valor real com sinal por natureza (features.py); a base bruta guarda |mont_mi|.
        enriched["mont_mi_original"] = enriched["mont_mi"]
        _log_step(
            4,
            "enriquecer com ids, pagamentos e base_bp",
            step_start,
            f"enriched_rows={len(enriched)}; ids_com_pagamento={len(payments_subset)}; destinos_base_bp={len(bp_subset)}",
        )
        pbar.update(1)

        step_start = datetime.now()
        bedrock_client = None
        inference_profile_id = (args.inference_profile_id or os.getenv("AWS_BEDROCK_INFERENCE_PROFILE_ID", "").strip()) or None
        if not args.dry_run:
            _ensure_proxy_configured_for_bedrock(
                non_interactive=bool(args.non_interactive),
                skip_proxy_setup=bool(args.skip_proxy_setup),
            )
            _prepare_token()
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
        group_cols = ["emp", "no_doc", "data_lancto"]
        grouped_records = list(enriched.groupby(group_cols, dropna=False, sort=False, observed=True))
        total_groups = len(grouped_records)

        for (emp_key, no_doc_key, _data_key), group_df in tqdm(
            grouped_records,
            total=total_groups,
            desc="Gerando explicacoes IA (por grupo)",
            unit="grupo",
        ):
            group_items: list[dict[str, Any]] = []
            models_union: set[str] = set()
            data_lancto_fmt = ""

            for row_dict in group_df.to_dict(orient="records"):
                row_s = pd.Series(row_dict)
                modelos = _extract_signaled_models(row_s)
                models_union.update(modelos)

                data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
                if not data_lancto_fmt and pd.notna(data_lancto_ts):
                    data_lancto_fmt = data_lancto_ts.strftime("%d/%m/%Y")

                item_payload = {
                    "area_depto": row_s.get("area_depto"),
                    "id": _canonical_doc_number(row_s.get("id")),
                    "destino": _canonical_doc_number(row_s.get("destino")),
                    "cpf_cnpj": _canonical_doc_number(row_s.get("cpf_cnpj")),
                    "termo": _safe_strip(row_s.get("termo")),
                    "nome": _safe_strip(row_s.get("nome")),
                    "mont_mi": _round_2(row_s.get("mont_mi_original")),
                    "n_modelos_sinalizado": len(modelos),
                    "features_context": _extract_feature_context(row_s),
                }
                group_items.append(_prune_empty_dict(item_payload))

            llm_payload = {
                "emp": emp_key,
                "no_doc": no_doc_key,
                "data_lancto": data_lancto_fmt,
                "n_registros_grupo": int(len(group_items)),
                "n_modelos_sinalizado": int(len(models_union)),
                "modelos_detectaram": sorted(models_union),
                "registros_grupo": group_items,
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
                        _log_note(
                            logger,
                            f"Falha nao-proxy na LLM detectada; mantendo envio 1 a 1 por grupo. Detalhe: {llm.bruto[:500]}",
                        )
                        first_non_proxy_error_logged = True
                else:
                    llm_ok_count += 1

            for row_dict in group_df.to_dict(orient="records"):
                rows.append(_build_output_row(pd.Series(row_dict), models_union, llm))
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
        html = _render_html(rows, csv_path.name, analysis_source_label)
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
    """Interpreta os argumentos de linha de comando do analyze_ia.

    Returns:
        Namespace com `csv`, `parquet`, `output_stem`, `model_id`, `inference_profile_id`, `region`,
        `limit`, `dry_run`, `non_interactive` e `skip_proxy_setup`.
    """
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
    """Extrai o periodo do nome `analyze_ia_<periodo>.csv` (aceita a grafia antiga `analyse_ia_`).

    Args:
        path: Caminho do CSV de entrada.

    Returns:
        Texto do periodo (ex.: `202510-202512`).

    Raises:
        ValueError: Se o nome nao seguir o padrao esperado.
    """
    patterns = [r"^analyze_ia_(.+)\.csv$", r"^analyse_ia_(.+)\.csv$"]
    for pattern in patterns:
        m = re.match(pattern, path.name, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    raise ValueError(
        "Nome do CSV deve seguir o padrao analyze_ia_[period].csv para inferir o parquet automaticamente."
    )


def _resolve_input_csv_path(explicit_csv: str | None, *, non_interactive: bool = False) -> Path:
    """Resolve o CSV de entrada: explicito, mais recente em output/ ou escolhido interativamente.

    Caminho explicito inexistente e reinterpretado como relativo a `OUTPUT_DIR` (a existencia
    e verificada em main). Sem CSV explicito, lista `analyze_ia_*.csv` por data de modificacao e
    usa o mais recente quando nao interativo; em terminal, pede o indice ao usuario.

    Args:
        explicit_csv: Caminho informado em `--csv`, ou `None`.
        non_interactive: Se True, nunca pergunta ao usuario.

    Returns:
        Caminho do CSV selecionado.

    Raises:
        FileNotFoundError: Se nenhum `analyze_ia_*.csv` existir em `OUTPUT_DIR`.
    """
    if explicit_csv:
        candidate = Path(explicit_csv)
        if candidate.exists():
            return candidate
        return OUTPUT_DIR / explicit_csv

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


def _is_missing_scalar(value: Any) -> bool:
    """Indica se `value` e um escalar nulo (None, NaN, NaT ou pd.NA); listas e dicts nunca sao nulos."""
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _parse_brl_number(value: Any) -> float | None:
    """Converte numero nativo ou texto no formato BR (`1.234,56`) para `float`.

    Args:
        value: Numero, texto BR ou nulo.

    Returns:
        Valor convertido, ou `None` para nulo, texto vazio ou nao numerico.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if _is_missing_scalar(value):
            return None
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
    """Normaliza codigos (id, destino, cpf_cnpj) para texto: `'123.0'` vira `'123'`, nulo vira `''`.

    Args:
        value: Codigo em qualquer tipo.

    Returns:
        Texto sem espacos e sem sufixo decimal `.0` em codigos numericos.
    """
    if value is None or _is_missing_scalar(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _round_2(value: Any) -> float | int | None:
    """Arredonda para 2 casas para o prompt; zero vira `None` e valores inteiros viram `int`.

    Args:
        value: Valor numerico ou conversivel por `float`.

    Returns:
        Numero arredondado, ou `None` para nulo, nao numerico ou |valor| < 1e-12 apos arredondar.
    """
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
    """Normaliza um valor para o payload da LLM, reduzindo tokens e padronizando numeros.

    Texto vazio vira `None`; texto numerico BR vira numero arredondado (`_round_2`); numeros
    nativos sao arredondados; demais tipos passam inalterados.

    Args:
        value: Valor bruto de uma coluna do registro.

    Returns:
        Valor normalizado ou `None`.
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
    """Remove recursivamente chaves com `None`, texto em branco, lista vazia ou dict vazio.

    Args:
        payload: Dicionario do payload da LLM.

    Returns:
        Novo dicionario apenas com valores nao vazios (zero numerico e mantido).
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
    """Formata numero no padrao BR (`1.234,56`).

    Args:
        value: Numero ou texto BR.
        decimals: Casas decimais (negativos viram 0).

    Returns:
        Texto formatado, ou `''` quando `value` nao e numerico.
    """
    num = _parse_brl_number(value)
    if num is None:
        return ""
    us = f"{num:,.{max(int(decimals), 0)}f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


def _norm_emp(series: pd.Series) -> pd.Series:
    """Normaliza a chave `emp` para texto sem espacos e em maiusculas."""
    return series.astype("string").str.strip().str.upper()


def _norm_no_doc(series: pd.Series) -> pd.Series:
    """Normaliza codigos (no_doc, destino) para texto sem espacos e sem sufixo `.0` quando numericos."""
    as_str = series.astype("string").str.strip()
    numeric_mask = as_str.str.fullmatch(r"[-+]?\d+(\.0+)?", na=False)
    out = as_str.copy()
    out.loc[numeric_mask] = out.loc[numeric_mask].str.replace(r"\.0+$", "", regex=True)
    return out


def _norm_date_ddmmyyyy(series: pd.Series) -> pd.Series:
    """Converte datas `dd/mm/aaaa` (com parse livre dayfirst para os demais formatos) em datas normalizadas."""
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce", dayfirst=True)
    fallback = pd.to_datetime(series, errors="coerce", dayfirst=True)
    out = parsed.fillna(fallback)
    return out.dt.normalize()


def _norm_date_any(series: pd.Series) -> pd.Series:
    """Converte datas em qualquer formato reconhecido pelo pandas (dayfirst) em datas normalizadas."""
    return pd.to_datetime(series, errors="coerce", dayfirst=True).dt.normalize()


def _load_input_csv(csv_path: Path) -> pd.DataFrame:
    """Le o CSV do outcome_reader e cria as chaves de juncao por documento.

    Args:
        csv_path: CSV `;` com colunas `emp`, `no_doc`, `data_lancto` e, opcionalmente, `score_r_pct`.

    Returns:
        DataFrame com `csv_row` (1-based), `emp_key`, `no_doc_key`, `data_lancto_key` e `score_r_pct`
        normalizado em [0, 100]; linhas com data invalida sao descartadas.

    Raises:
        ValueError: Se faltar alguma coluna obrigatoria.
    """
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


_AE_SHAP_COLS: list[str] = [
    "shap_mont_mi_z", "shap_tipo_doc_hot", "shap_sin_data", "shap_cos_data",
    "shap_dias_ultimo", "shap_e_primeiro", "shap_log1p_var_median_3m",
]
_TCN_SHAP_COLS: list[str] = [
    "shap_peak_timestep", "shap_peak_contribution", "shap_mont_mi_z",
    "shap_tipo_doc_hot", "shap_sin_data", "shap_cos_data",
    "shap_dias_ultimo", "shap_e_primeiro", "shap_log1p_var_median_3m",
]
_ENSEMBLE_MODELS: list[str] = [
    "isoforest", "lof", "autoencoder", "tcnautoencoder", "ecod", "hbos", "copod",
    "benfordregression", "kdeadaptive", "eif", "knn", "fastabod", "mcd", "gmm",
]


def _load_model_for_ensemble(
    path: Path,
    target_ids: set[str],
    extra_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Le a saida parquet de um modelo filtrada aos ids alvo.

    Args:
        path: Parquet de saida do modelo (`output/<modelo>.parquet`).
        target_ids: Ids canonicos dos registros do relatorio.
        extra_cols: Colunas adicionais (ex.: SHAP) mantidas quando existirem.

    Returns:
        Tupla `(df, max_atipico_degree)`: df com `_id_key`, deduplicado por id; o maximo de
        |atipico_degree| em todo o arquivo (1.0 quando ausente ou nulo). Arquivo ausente ou
        ilegivel devolve `(DataFrame vazio, 1.0)`.
    """
    if not path.exists():
        return pd.DataFrame(), 1.0
    try:
        df = pd.read_parquet(path, engine="pyarrow")
    except (OSError, pa.ArrowException) as exc:
        # Fallback (argos_account): modelo ilegivel conta como "nao sinalizou" para nao abortar o relatorio.
        _log_note(get_general_logger(__file__), f"falha ao ler saida do modelo {path.name}: {exc}", level="erro")
        return pd.DataFrame(), 1.0

    max_deg = 1.0
    if "atipico_degree" in df.columns:
        raw_max = float(df["atipico_degree"].abs().max())
        if raw_max > 0:
            max_deg = raw_max

    want = ["id"]
    for c in (["atipico", "atipico_degree"] + (extra_cols or [])):
        if c in df.columns and c not in want:
            want.append(c)

    df = df[want].copy()
    df["_id_key"] = df["id"].apply(_canonical_doc_number)
    df = df[df["_id_key"].isin(target_ids)].drop_duplicates(subset=["_id_key"]).copy()
    return df, max_deg


def _load_analysis_from_score_panel(panel_score_path: Path, input_df: pd.DataFrame) -> pd.DataFrame:
    """Monta o dataset de analise a partir do painel_score e das saidas parquet de todos os modelos.

    Equivale ao `analise_<periodo>.parquet`: filtra o painel as chaves do CSV, junta limites e
    medias do IQR e, para cada modelo, `atipico_<m>`, `atipico_degree_<m>`, o grau relativo
    `atipico_degree_<m>_pct` (|grau| / maximo do modelo, em [0, 1]) e os SHAP dos autoencoders.
    Modelos sem arquivo ficam com sinal 0.

    Args:
        panel_score_path: Caminho do painel_score.parquet.
        input_df: Saida de `_load_input_csv` (usa `emp_key`, `no_doc_key`, `data_lancto_key`).

    Returns:
        DataFrame com colunas do painel, chaves normalizadas e colunas por modelo.

    Raises:
        FileNotFoundError: Se o painel_score nao existir.
    """
    if not panel_score_path.exists():
        raise FileNotFoundError(
            f"Parquet de analise nao encontrado e painel_score tambem ausente: {panel_score_path}"
        )

    base_cols = [
        "id", "emp", "data_lancto", "no_doc", "destino", "mont_mi",
        "tipo_doc", "tipo_doc_hot", "area_depto", "dias_ultimo", "e_primeiro",
    ]
    score_df = pd.read_parquet(panel_score_path, engine="pyarrow", columns=base_cols)
    score_df["emp_key"] = _norm_emp(score_df["emp"])
    score_df["no_doc_key"] = _norm_no_doc(score_df["no_doc"])
    score_df["data_lancto_key"] = _norm_date_any(score_df["data_lancto"])
    score_df = score_df.dropna(subset=["data_lancto_key"]).copy()

    keys = input_df[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    out = score_df.merge(keys, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner").copy()
    if out.empty:
        return out

    out["_id_key"] = out["id"].apply(_canonical_doc_number)
    target_ids: set[str] = set(out["_id_key"])

    iqr_df, _ = _load_model_for_ensemble(
        OUTPUT_DIR / "iqr.parquet", target_ids,
        extra_cols=["upper_bound", "lower_bound", "avg", "median"],
    )
    if not iqr_df.empty:
        iqr_df = iqr_df.rename(columns={"atipico": "atipico_iqr"})
        iqr_df["signal"] = iqr_df["atipico_iqr"]
        iqr_merge = [c for c in ["_id_key", "upper_bound", "lower_bound", "avg", "median", "signal", "atipico_iqr"] if c in iqr_df.columns]
        out = out.merge(iqr_df[iqr_merge], on="_id_key", how="left")
    else:
        for c in ["upper_bound", "lower_bound", "avg", "median"]:
            out[c] = None
        out["signal"] = 0
        out["atipico_iqr"] = 0
    out["atipico_iqr"] = pd.to_numeric(out["atipico_iqr"], errors="coerce").fillna(0).astype("int8")
    out["signal"] = pd.to_numeric(out["signal"], errors="coerce").fillna(0).astype("int8")
    out["atipico_degree_iqr"] = 0.0
    out["atipico_degree_iqr_pct"] = 0.0

    for model in _ENSEMBLE_MODELS:
        out = _merge_model_signals(out, model, target_ids)

    out = out.drop(columns=["_id_key"])
    return out


def _merge_model_signals(out: pd.DataFrame, model: str, target_ids: set[str]) -> pd.DataFrame:
    """Junta em `out` (por `_id_key`) o sinal, o grau e o grau relativo de um modelo.

    SHAP do autoencoder mantem o nome; SHAP do TCN e renomeado de `shap_X` para `shap_tcn_X`.
    Colunas ausentes sao criadas com 0 e nulos viram 0.

    Args:
        out: Dataset de analise com `_id_key`.
        model: Nome do modelo (arquivo `output/<model>.parquet`).
        target_ids: Ids canonicos dos registros alvo.

    Returns:
        `out` com `atipico_<model>` (int8), `atipico_degree_<model>` e `atipico_degree_<model>_pct`.
    """
    extra: list[str] = (
        _AE_SHAP_COLS if model == "autoencoder"
        else (_TCN_SHAP_COLS if model == "tcnautoencoder" else [])
    )
    m_df, max_deg = _load_model_for_ensemble(OUTPUT_DIR / f"{model}.parquet", target_ids, extra)

    atipico_col = f"atipico_{model}"
    degree_col = f"atipico_degree_{model}"
    pct_col = f"atipico_degree_{model}_pct"

    if not m_df.empty:
        rename_map: dict[str, str] = {}
        if "atipico" in m_df.columns:
            rename_map["atipico"] = atipico_col
        if "atipico_degree" in m_df.columns:
            rename_map["atipico_degree"] = degree_col
        if model == "tcnautoencoder":
            for c in _TCN_SHAP_COLS:
                if c in m_df.columns:
                    rename_map[c] = "shap_tcn_" + c[5:]
        m_df = m_df.rename(columns=rename_map)
        if degree_col in m_df.columns:
            m_df[pct_col] = (m_df[degree_col].abs() / max_deg).clip(0, 1)

        keep = ["_id_key"] + [c for c in [atipico_col, degree_col, pct_col] if c in m_df.columns]
        if model == "autoencoder":
            keep += [c for c in _AE_SHAP_COLS if c in m_df.columns]
        elif model == "tcnautoencoder":
            keep += [f"shap_tcn_{c[5:]}" for c in _TCN_SHAP_COLS if f"shap_tcn_{c[5:]}" in m_df.columns]
        out = out.merge(m_df[keep], on="_id_key", how="left")

    if atipico_col not in out.columns:
        out[atipico_col] = 0
    if degree_col not in out.columns:
        out[degree_col] = 0.0
    if pct_col not in out.columns:
        out[pct_col] = 0.0
    out[atipico_col] = pd.to_numeric(out[atipico_col], errors="coerce").fillna(0).astype("int8")
    out[degree_col] = pd.to_numeric(out[degree_col], errors="coerce").fillna(0.0)
    out[pct_col] = pd.to_numeric(out[pct_col], errors="coerce").fillna(0.0)
    return out


def _load_analysis_parquet(parquet_path: Path) -> pd.DataFrame:
    """Le o `analise_<periodo>.parquet` e cria as chaves de juncao por documento.

    Args:
        parquet_path: Parquet de analise com `emp`, `no_doc`, `data_lancto`, `destino`, `area_depto`, `mont_mi`.

    Returns:
        DataFrame com `emp_key`, `no_doc_key` e `data_lancto_key`; linhas sem data valida sao descartadas.

    Raises:
        ValueError: Se faltar alguma coluna obrigatoria.
    """
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    required = {"emp", "no_doc", "data_lancto", "destino", "area_depto", "mont_mi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet sem colunas obrigatorias: {sorted(missing)}")

    out = df.copy()
    out["emp_key"] = _norm_emp(out["emp"])
    out["no_doc_key"] = _norm_no_doc(out["no_doc"])
    out["data_lancto_key"] = _norm_date_any(out["data_lancto"])
    out = out.dropna(subset=["data_lancto_key"]).copy()
    return out


def _build_id_lookup_from_analysis(analysis_df: pd.DataFrame, target_keys: pd.DataFrame) -> pd.DataFrame:
    """Extrai do dataset de analise os candidatos a id dos documentos alvo.

    Args:
        analysis_df: Dataset de analise com `id`, chaves, `destino`, `area_depto` e `mont_mi`.
        target_keys: Chaves (`emp_key`, `no_doc_key`, `data_lancto_key`) dos documentos alvo.

    Returns:
        Subconjunto de `analysis_df` restrito as chaves alvo, com `id` canonico.

    Raises:
        ValueError: Se faltar alguma coluna necessaria ao lookup.
    """
    cols = ["id", "emp_key", "no_doc_key", "data_lancto_key", "destino", "area_depto", "mont_mi"]
    missing = [col for col in cols if col not in analysis_df.columns]
    if missing:
        raise ValueError(f"Parquet de analise sem colunas necessarias para lookup de id: {missing}")

    key_df = target_keys[["emp_key", "no_doc_key", "data_lancto_key"]].drop_duplicates()
    lookup = analysis_df[cols].copy()
    out = lookup.merge(key_df, on=["emp_key", "no_doc_key", "data_lancto_key"], how="inner")
    out["id"] = out["id"].apply(_canonical_doc_number)
    return out


def _attach_ids(analysis_df: pd.DataFrame, painel_df: pd.DataFrame) -> pd.DataFrame:
    """Atribui `id` a cada registro alvo, preservando o id de origem quando existir.

    Sem id de origem, usa o candidato unico por (chaves, destino, area_depto); com varios
    candidatos, escolhe o de menor |mont_mi_candidato - mont_mi_registro| e, no empate, a
    primeira ocorrencia.

    Args:
        analysis_df: Registros alvo (podem ou nao ter `id`).
        painel_df: Candidatos com `id`, chaves, `destino`, `area_depto` e `mont_mi`.

    Returns:
        `analysis_df` com coluna `id` canonica (`''` quando nao resolvido).

    Raises:
        ValueError: Se um merge interno nao produzir a coluna esperada.
    """
    key_cols = ["emp_key", "no_doc_key", "data_lancto_key", "destino", "area_depto"]
    working = analysis_df.copy()
    painel = painel_df.copy()

    if "id" in working.columns:
        working = working.rename(columns={"id": "id_src"})
    else:
        working["id_src"] = pd.NA

    working["mont_mi"] = pd.to_numeric(working["mont_mi"], errors="coerce")
    painel["mont_mi"] = pd.to_numeric(painel["mont_mi"], errors="coerce")

    working["__row_id"] = range(len(working))

    candidates = painel[key_cols + ["id", "mont_mi"]].copy()
    candidates["__cand_order"] = (
        candidates.groupby(key_cols, dropna=False, observed=True).cumcount()
    )

    group_sizes = (
        candidates.groupby(key_cols, dropna=False, observed=True)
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

    unresolved = working[working["id"].isna()].copy()
    if not unresolved.empty:
        working = _attach_ids_from_multiple_candidates(working, unresolved, candidates, group_sizes, key_cols)

    working["id"] = working["id"].apply(_canonical_doc_number)
    working = working.drop(columns=["__row_id", "id_src", "id_single"], errors="ignore")
    return working


def _attach_ids_from_multiple_candidates(
    working: pd.DataFrame,
    unresolved: pd.DataFrame,
    candidates: pd.DataFrame,
    group_sizes: pd.DataFrame,
    key_cols: list[str],
) -> pd.DataFrame:
    """Resolve ids pendentes escolhendo, entre varios candidatos, o de mont_mi mais proximo.

    Args:
        working: Registros com `__row_id` e `id` parcialmente preenchido.
        unresolved: Linhas de `working` com `id` nulo.
        candidates: Candidatos com `__cand_order` (ordem de ocorrencia por chave).
        group_sizes: Quantidade de candidatos por chave (`__cand_count`).
        key_cols: Colunas de chave da juncao.

    Returns:
        `working` com `id` preenchido pelos candidatos escolhidos.

    Raises:
        ValueError: Se o merge interno nao produzir a coluna `id_multi`.
    """
    multi_keys = group_sizes[group_sizes["__cand_count"] > 1][key_cols]
    multi_candidates = candidates.merge(multi_keys, on=key_cols, how="inner")

    candidate_pairs = unresolved[key_cols + ["__row_id", "mont_mi"]].merge(
        multi_candidates,
        on=key_cols,
        how="left",
        suffixes=("_row", "_cand"),
    )

    candidate_pairs = candidate_pairs[candidate_pairs["id"].notna()].copy()
    if candidate_pairs.empty:
        return working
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
    return working.drop(columns=["id_multi"])


def _load_payments_by_ids(ids: pd.Series) -> pd.DataFrame:
    """Le de base_pagamentos_raw os textos livres do pagamento para os ids pedidos.

    Leitura seletiva (colunas `id` + PAYMENT_TEXT_COLUMNS) com filtro de ids no pyarrow.
    Textos nulos viram `''`; ids duplicados mantem a primeira ocorrencia.

    Args:
        ids: Ids dos registros do relatorio (qualquer tipo; canonicalizados).

    Returns:
        DataFrame com `id` canonico e as colunas de PAYMENT_TEXT_COLUMNS.

    Raises:
        FileNotFoundError: Se RAW_PAYMENTS_PATH nao existir.
    """
    valid_ids = pd.Series(ids.dropna().unique()).apply(_canonical_doc_number)
    valid_ids = valid_ids[valid_ids != ""]
    if valid_ids.empty:
        return pd.DataFrame(columns=["id", *PAYMENT_TEXT_COLUMNS])

    payments = pd.read_parquet(
        RAW_PAYMENTS_PATH,
        columns=["id", *PAYMENT_TEXT_COLUMNS],
        filters=[("id", "in", valid_ids.tolist())],
        engine="pyarrow",
    )
    payments["id"] = payments["id"].apply(_canonical_doc_number)
    for col in PAYMENT_TEXT_COLUMNS:
        payments[col] = payments[col].astype("string").fillna("").str.strip()
    payments = payments[payments["id"].isin(valid_ids)]
    return payments.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)


def _load_base_bp_by_destino(destinos: pd.Series) -> pd.DataFrame:
    """Le do cadastro base_bp nome, cpf_cnpj e termo de cada destino pedido.

    Com mais de uma linha por destino, prioriza a mais completa (mais campos nao vazios entre
    cpf_cnpj, termo e nome), para nao preservar linha vazia quando houver alternativa.

    Args:
        destinos: Codigos de destino dos registros do relatorio.

    Returns:
        DataFrame com `destino` normalizado, `cpf_cnpj`, `termo` e `nome` (um por destino).
        Vazio quando nao ha destino valido ou quando BASE_BP_PATH nao existe.

    Raises:
        ValueError: Se base_bp nao tiver as colunas `destino`, `cpf_cnpj`, `termo`, `nome`.
    """
    destino_values = _norm_no_doc(pd.Series(destinos, dtype="string")).dropna()
    destino_values = destino_values[destino_values != ""]
    if destino_values.empty:
        return pd.DataFrame(columns=BASE_BP_COLUMNS)

    if not BASE_BP_PATH.exists():
        # Fallback (versao anterior do argos_pagamentos): base_bp depende de consulta SAP BP e pode ainda nao
        # existir; o relatorio segue sem nome/cpf_cnpj/termo.
        _log_note(
            get_general_logger(__file__), f"{BASE_BP_PATH} nao encontrado; relatorio sem nome/cpf_cnpj/termo do destino."
        )
        return pd.DataFrame(columns=BASE_BP_COLUMNS)

    base_bp = pd.read_parquet(BASE_BP_PATH, engine="pyarrow")
    missing = set(BASE_BP_COLUMNS) - {str(c) for c in base_bp.columns}
    if missing:
        raise ValueError(f"base_bp sem colunas obrigatorias: {sorted(missing)}")

    subset = base_bp[BASE_BP_COLUMNS].copy()
    subset["destino"] = _norm_no_doc(subset["destino"])
    subset["cpf_cnpj"] = subset["cpf_cnpj"].apply(_canonical_doc_number)
    subset["termo"] = subset["termo"].astype("string").str.strip()
    subset["nome"] = subset["nome"].astype("string").str.strip()
    subset = subset[subset["destino"].isin(destino_values)].copy()
    subset["__fill_score"] = (
        subset["cpf_cnpj"].astype("string").str.strip().ne("").astype("int64")
        + subset["termo"].astype("string").str.strip().ne("").astype("int64")
        + subset["nome"].astype("string").str.strip().ne("").astype("int64")
    )
    subset = subset.sort_values(["destino", "__fill_score"], ascending=[True, False], kind="stable")
    subset = subset.drop_duplicates(subset=["destino"], keep="first")
    return subset.drop(columns=["__fill_score"]).reset_index(drop=True)


def _extract_signaled_models(row: pd.Series) -> list[str]:
    """Lista os modelos com `atipico_<modelo> == 1` no registro (ignora graus e a coluna `atipico`).

    Args:
        row: Registro do dataset enriquecido.

    Returns:
        Nomes dos modelos sinalizadores em ordem alfabetica.
    """
    models: list[str] = []
    for col in row.index:
        if not col.startswith("atipico_"):
            continue
        if col.startswith("atipico_degree_"):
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
    """Seleciona as features do registro enviadas a LLM em `features_context`.

    Exclui chaves de documento, identificadores, cadastro base_bp, textos do pagamento, sinais
    `atipico_*` e campos de saida da LLM. `e_primeiro` e `tipo_doc_hot` sao mantidos mesmo com
    valor zero (nulo vira 0); as demais features nulas ou zeradas sao omitidas.

    Args:
        row: Registro do dataset enriquecido.

    Returns:
        Dicionario feature -> valor normalizado por `_normalize_prompt_value`.
    """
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
        *PAYMENT_TEXT_COLUMNS,
        "motivo_atipicidade",
        "confianca_ia",
    }

    out: dict[str, Any] = {}
    for col in row.index:
        if col in blacklist:
            continue
        if col.startswith("atipico_"):
            continue

        value = row[col]

        if col in categorical_always_keep:
            if _is_missing_scalar(value):
                out[col] = 0
                continue

            normalized_keep = _normalize_prompt_value(value)
            if normalized_keep is None:
                num = _parse_brl_number(value)
                out[col] = int(num) if num is not None else 0
            else:
                out[col] = normalized_keep
            continue

        if _is_missing_scalar(value):
            continue
        normalized = _normalize_prompt_value(value)
        if normalized is None:
            continue
        out[col] = normalized
    return out


def _build_output_row(row_s: pd.Series, models_union: set[str], llm: LLMOutput) -> dict[str, Any]:
    """Monta a linha de saida de um registro com os campos deterministas e a resposta da LLM do grupo.

    Args:
        row_s: Registro do dataset enriquecido (inclui base_bp e textos do pagamento).
        models_union: Modelos que sinalizaram algum registro do documento.
        llm: Resposta da LLM para o documento.

    Returns:
        Dicionario consumido por `_render_html` e `_to_export_dataframe`.
    """
    row_data_lancto_fmt = ""
    row_data_lancto_ts = pd.to_datetime(pd.Series([row_s.get("data_lancto")]), errors="coerce").iloc[0]
    if pd.notna(row_data_lancto_ts):
        row_data_lancto_fmt = row_data_lancto_ts.strftime("%d/%m/%Y")

    return {
        "csv_row": _safe_int(row_s.get("csv_row"), default=0),
        "emp": row_s.get("emp"),
        "no_doc": row_s.get("no_doc"),
        "data_lancto_fmt": row_data_lancto_fmt,
        "area_depto": row_s.get("area_depto"),
        "id": _canonical_doc_number(row_s.get("id", "")),
        "destino": _canonical_doc_number(row_s.get("destino", "")),
        "cpf_cnpj": _canonical_doc_number(row_s.get("cpf_cnpj", "")),
        "termo": _safe_strip(row_s.get("termo")),
        "nome": _safe_strip(row_s.get("nome")),
        "mont_mi_original": _safe_float(row_s.get("mont_mi_original")),
        "mont_mi_original_fmt": _format_brl(row_s.get("mont_mi_original"), decimals=2),
        "score_r_pct": _safe_float(row_s.get("score_r_pct")),
        "n_modelos_sinalizado": len(models_union),
        "modelos_detectaram": sorted(models_union),
        "avg": _safe_float(row_s.get("avg")),
        "median": _safe_float(row_s.get("median")),
        "lower_bound": _safe_float(row_s.get("lower_bound")),
        "upper_bound": _safe_float(row_s.get("upper_bound")),
        "avg_fmt": _format_brl(row_s.get("avg"), decimals=2),
        "median_fmt": _format_brl(row_s.get("median"), decimals=2),
        "lower_bound_fmt": _format_brl(row_s.get("lower_bound"), decimals=2),
        "upper_bound_fmt": _format_brl(row_s.get("upper_bound"), decimals=2),
        **{col: _safe_strip(row_s.get(col)) for col in PAYMENT_TEXT_COLUMNS},
        "features_context": _extract_feature_context(row_s),
        "motivo_atipicidade": llm.motivo,
        "confianca_ia": llm.confianca,
        "llm_bruto": llm.bruto,
    }


def _safe_float(value: Any) -> float | None:
    """Converte para `float`; falha de conversao ou NaN viram `None`."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num):
        return None
    return num


def _safe_strip(value: Any) -> str:
    """Converte para texto sem espacos nas pontas; nulos (None, NaN, pd.NA) viram `''`."""
    if value is None or _is_missing_scalar(value):
        return ""
    return str(value).strip()


def _safe_int(value: Any, *, default: int = 0) -> int:
    """Converte para `int` (truncando); falha de conversao ou NaN devolvem `default`."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num):
        return default
    return int(num)


def _parse_score_r_pct(value: Any) -> float | None:
    """Le o score_r_pct do CSV do outcome_reader: numero com PONTO decimal, em pontos percentuais (ex.: "18.75").

    Nao e BRL: "0.25" e 0,25% (o parse BRL removeria o ponto e leria 25). Texto com virgula (CSV
    antigo ou editado em planilha, ex.: "18,75") e aceito como decimal BRL. Nao ha reescala de [0, 1] para %.

    Args:
        value: Valor da coluna score_r_pct.

    Returns:
        Valor em pontos percentuais, ou `None` para nulo, vazio ou nao numerico.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if _is_missing_scalar(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    if "," in text:
        return _parse_brl_number(text)
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_score_r_pct(value: Any) -> float | None:
    """Interpreta score_r_pct (`_parse_score_r_pct`) e limita ao intervalo [0, 100]."""
    num = _parse_score_r_pct(value)
    if num is None or math.isnan(num):
        return None
    return max(0.0, min(100.0, float(num)))


def _models_context_for_prompt() -> str:
    """Descreve em uma linha cada modelo detector, com os nomes usados em `modelos_detectaram`."""
    return (
        "Modelos detectores (nomes iguais aos enviados em modelos_detectaram):\n"
        "- iqr: desvio por faixa interquartil.\n"
        "- isoforest/eif: isolamento de pontos raros.\n"
        "- lof/knn: anomalia por vizinhanca e densidade local.\n"
        "- hbos/ecod/copod/kdeadaptive: baixa densidade, caudas e dependencia incomum.\n"
        "- gmm: baixa verossimilhanca no padrao gaussiano.\n"
        "- autoencoder/tcnautoencoder: erro de reconstrucao (padrao geral e temporal).\n"
        "- benfordregression: padrao numerico inconsistente com Benford.\n"
        "- fastabod: geometria local angular atipica.\n"
        "- mcd: distancia robusta de Mahalanobis.\n"
    )


def _features_context_for_prompt() -> str:
    """Descreve os campos do payload e a semantica obrigatoria de area_depto, tipo_doc_hot e destino."""
    return (
        "Campos relevantes do caso:\n"
        "- emp, no_doc, data_lancto, area_depto, id, destino, cpf_cnpj, termo, nome, mont_mi.\n"
        "- n_modelos_sinalizado, modelos_detectaram.\n"
        "- media, mediana, lower_bound, upper_bound.\n"
        "- features_context (somente chaves presentes).\n"
        "Semantica adicional obrigatoria:\n"
        "- area_depto=AUTO: lancamentos automatizados por sistemas.\n"
        "- tipo_doc_hot: 0=manual, 1=automatico.\n"
        "- destino: codigo do beneficiario do pagamento; nome, cpf_cnpj e termo vem do cadastro de parceiros.\n"
        "Uso de features_context:\n"
        "- use apenas chaves presentes;\n"
        "- nao assuma significado para chaves ausentes;\n"
        "- valores sao deterministas do pipeline.\n"
    )


def _analysis_heuristics_for_prompt() -> str:
    """Lista as heuristicas de interpretacao que a LLM so pode aplicar com evidencia no payload."""
    return (
        "Heuristicas de interpretacao (usar somente com evidencia):\n"
        "1) Inconsistencia manual x automatico:\n"
        "- area_depto=AUTO com tipo_doc_hot=0 indica incoerencia operacional;\n"
        "- reforcar com shap_tipo_doc_hot ou shap_tcn_tipo_doc_hot relevantes.\n"
        "2) Recencia incomum:\n"
        "- dias_ultimo alto com shap_dias_ultimo ou shap_tcn_dias_ultimo altos indica longa ausencia de ocorrencia.\n"
        "3) Valor fora do padrao historico:\n"
        "- mont_mi fora de lower_bound/upper_bound ou distante de media/mediana;\n"
        "- reforcar com shap_log1p_var_median_3m, shap_mont_mi_z, shap_tcn_log1p_var_median_3m ou shap_tcn_mont_mi_z.\n"
        "4) Novo padrao:\n"
        "- e_primeiro=1 com shap_e_primeiro ou shap_tcn_e_primeiro relevantes indica novo tipo de lancamento.\n"
        "5) Nivel de analise:\n"
        "- priorize motivo no nivel do grupo no_doc (contexto completo), citando ids quando necessario.\n"
    )


def prompts_aws(record: dict[str, Any]) -> tuple[str, str]:
    """Monta os prompts de sistema e de usuario para um documento.

    Args:
        record: Payload do documento (chaves do grupo e `registros_grupo`).

    Returns:
        Tupla `(prompt_system, prompt_user)`; o prompt de usuario termina com o caso em JSON indentado.
    """
    prompt_system = (
        "Voce e um analista de anomalias em pagamentos com foco em explicabilidade. "
        "Seu papel aqui NAO e recalcular sinais e NAO e inventar dados. "
        "Use apenas o contexto fornecido e responda em JSON estrito."
    )

    prompt_user = (
        "Contexto:\n"
        "- Projeto de identificacao de registros atipicos por modelos estatisticos e de aprendizagem de maquina.\n"
        "- As informacoes numericas e cadastrais abaixo foram calculadas em Python e devem ser tratadas como fonte da verdade.\n"
        "- Objetivo: inferir apenas o motivo de atipicidade do grupo (documento de pagamento com seus registros).\n\n"
        + _models_context_for_prompt()
        + "\n"
        + _features_context_for_prompt()
        + "\n"
        + _analysis_heuristics_for_prompt()
        + "\n"
        "Regras:\n"
        "1) Nao invente campos, regras ou valores.\n"
        "2) Se evidencias forem insuficientes, diga explicitamente isso no motivo.\n"
        "3) Confianca deve ser numero de 0 a 100.\n"
        "4) Responda SOMENTE JSON no formato:\n"
        "{\"motivo_atipicidade\": \"...\", \"confianca_ia\": 0}\n\n"
        f"Caso:\n{json.dumps(record, ensure_ascii=False, default=str, indent=2)}"
    )

    return prompt_system, prompt_user


def _extract_text_from_bedrock_response(response: dict[str, Any]) -> str:
    """Extrai o texto da primeira parte de `output.message.content` da API Converse do Bedrock.

    Args:
        response: Resposta completa do `converse`.

    Returns:
        Texto da parte (`text` ou `reasoningContent.reasoningText.text`); `''` sem conteudo;
        `str(part)` para formatos desconhecidos.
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
    """Interpreta a resposta JSON da LLM (`motivo_atipicidade`, `confianca_ia`).

    Aceita texto antes do JSON (extrai o primeiro bloco `{...}`). Confianca e limitada a
    [0, 100]; nao numerica vira `None`. JSON invalido ou nao-objeto devolve o texto bruto
    (ate 2000 caracteres) como motivo e registra o problema via `_log_note` (nivel erro).

    Args:
        raw_text: Texto devolvido pela LLM.

    Returns:
        LLMOutput com motivo, confianca e texto bruto.
    """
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
    except json.JSONDecodeError as exc:
        _log_note(get_general_logger(__file__), f"resposta da LLM nao e JSON valido ({exc}); usando texto bruto.", level="erro")
        return LLMOutput(motivo=text[:2000], confianca=None, bruto=text)
    if not isinstance(payload, dict):
        _log_note(get_general_logger(__file__), "JSON da LLM nao e objeto; usando texto bruto.", level="erro")
        return LLMOutput(motivo=text[:2000], confianca=None, bruto=text)

    motivo = str(payload.get("motivo_atipicidade", "")).strip() or "Motivo nao informado pela LLM."
    conf = payload.get("confianca_ia")
    conf_num = _safe_float(conf)
    if conf_num is not None:
        conf_num = max(0.0, min(100.0, conf_num))
    return LLMOutput(motivo=motivo, confianca=conf_num, bruto=text)


def _call_llm_reason(
    bedrock_client: Any,
    *,
    model_id: str,
    record_payload: dict[str, Any],
    inference_profile_id: str | None = None,
) -> LLMOutput:
    """Chama o Bedrock (Converse) para um documento e interpreta a resposta.

    Falhas que nao sao de proxy sao devolvidas como LLMOutput com `bruto` iniciando por
    `LLM_ERROR:` (o relatorio mantem os campos deterministas; main registra e conta as falhas). Erro de
    modelo sem throughput on-demand gera orientacao para usar Inference Profile.

    Args:
        bedrock_client: Cliente `bedrock-runtime` (qualquer objeto com `converse`).
        model_id: Model ID usado quando nao ha Inference Profile.
        record_payload: Payload do documento (ver `prompts_aws`).
        inference_profile_id: ID/ARN do Inference Profile; tem prioridade sobre `model_id`.

    Returns:
        LLMOutput com a resposta interpretada ou com a falha.

    Raises:
        RuntimeError: Em falha de conexao com o proxy (`ProxyConnectionError`).
    """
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
    except ProxyConnectionError as exc:
        raise RuntimeError(
            "Falha de conexao com proxy durante chamada LLM. "
            "Verifique credenciais/formato de usuario do proxy e conectividade de tunel HTTPS. "
            f"Detalhe: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - boundary do servico externo: falha vira LLM_ERROR (gravado em llm_bruto e contado em main)
        return _llm_error_output(exc)
    raw_text = _extract_text_from_bedrock_response(response)
    return _parse_llm_json(raw_text)


def _llm_error_output(exc: Exception) -> LLMOutput:
    """Converte uma falha da chamada LLM em LLMOutput com `bruto` iniciando por `LLM_ERROR:`.

    O registro no pipeline_log fica a cargo de main (primeira falha via `_log_note` e contagem na etapa 6).

    Args:
        exc: Excecao levantada pelo cliente Bedrock.

    Returns:
        LLMOutput com motivo de indisponibilidade, confianca `None` e `bruto` com o erro (ate 2000 caracteres).
    """
    err_name = type(exc).__name__
    err_text = str(exc).strip()

    low = err_text.lower()
    if "inference profile" in low and "on-demand throughput" in low:
        motivo = (
            "LLM indisponivel para on-demand neste modelo. "
            "Configure um Inference Profile Bedrock e tente novamente."
        )
        guidance = " Use --inference-profile-id <ID/ARN> ou defina AWS_BEDROCK_INFERENCE_PROFILE_ID."
        return LLMOutput(motivo=motivo, confianca=None, bruto=f"LLM_ERROR: {err_name}: {err_text}{guidance}"[:2000])

    motivo = (
        "LLM indisponivel (falha de conexao/rede). "
        "Analise manteve campos deterministas; motivo IA em fallback."
    )
    return LLMOutput(motivo=motivo, confianca=None, bruto=f"LLM_ERROR: {err_name}: {err_text}"[:2000])


def _load_env_local(path: Path = ENV_LOCAL_PATH) -> None:
    """Carrega variaveis `CHAVE=valor` de `.env.local` para `os.environ` (sobrescreve as existentes).

    Ignora linhas vazias, comentarios e linhas sem `=`; aceita prefixo `export ` e remove aspas.

    Args:
        path: Arquivo de variaveis; inexistente nao faz nada.
    """
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        if not key:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


def _prepare_token() -> None:
    """Garante o token Bedrock em AWS_BEARER_TOKEN_BEDROC e AWS_BEARER_TOKEN_BEDROCK.

    Carrega `.env.local` e usa AWS_BEARER_TOKEN_BEDROC (preferencial) ou AWS_BEARER_TOKEN_BEDROCK,
    replicando o valor nas duas variaveis.

    Raises:
        FileNotFoundError: Se nenhuma das duas variaveis estiver definida.
    """
    _load_env_local()

    token_bedroc = os.getenv("AWS_BEARER_TOKEN_BEDROC", "").strip()
    token_bedrock = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    token = token_bedroc or token_bedrock

    if not token:
        raise FileNotFoundError(
            "Token AWS nao encontrado. Defina AWS_BEARER_TOKEN_BEDROC em .env.local no root do projeto."
        )

    os.environ["AWS_BEARER_TOKEN_BEDROC"] = token
    os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token


def _build_bedrock_client(region: str) -> Any:
    """Cria o cliente boto3 `bedrock-runtime` na regiao informada."""
    return boto3.client("bedrock-runtime", region_name=region)


def _log_note(logger: Any, message: str, *, level: str = "aviso") -> None:
    """Mostra a mensagem ao usuario (stderr) e registra evento JSON no pipeline_log.

    Args:
        logger: Logger do pipeline_log.
        message: Texto da nota.
        level: Rotulo do nivel (`aviso`, `info` ou `erro`), prefixado na mensagem.
    """
    print(f"{level.upper()}: {message}", file=sys.stderr)
    now = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="analyze_ia - proxy/llm",
        start_time=now,
        end_time=now,
        result=f"{level}: {message}",
    )


def _looks_loopback_proxy(url: str) -> bool:
    """Indica se a URL de proxy aponta para loopback (127.0.0.1, localhost ou 0.0.0.0)."""
    value = url.lower()
    return "127.0.0.1" in value or "localhost" in value or "0.0.0.0" in value


def _ensure_proxy_configured_for_bedrock(*, non_interactive: bool = False, skip_proxy_setup: bool = False) -> None:
    """Garante proxy valido (nao-loopback) no ambiente antes de chamar o Bedrock.

    Ordem: pula se `skip_proxy_setup` ou ANALYZE_IA_SKIP_PROXY_SETUP; aceita proxy nao-loopback
    ja definido; configura via PROXY_USER/PROXY_PASSWORD; senao, configuracao interativa.

    Args:
        non_interactive: Se True, nao abre configuracao interativa.
        skip_proxy_setup: Se True, nao verifica nem configura proxy.

    Raises:
        RuntimeError: Se nao houver proxy nem credenciais e a execucao for nao interativa.
    """
    logger = get_general_logger(__file__)
    if skip_proxy_setup or os.getenv("ANALYZE_IA_SKIP_PROXY_SETUP", "").strip().lower() in {"1", "true", "yes", "y"}:
        _log_note(logger, "Proxy setup pulado por configuracao explicita.", level="info")
        return

    proxy_keys = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]
    proxy_values = [str(os.getenv(key, "")).strip() for key in proxy_keys]
    proxy_values = [value for value in proxy_values if value]

    if any(not _looks_loopback_proxy(value) for value in proxy_values):
        return

    if proxy_values:
        _log_note(logger, "Proxy atual aponta para loopback/localhost; solicitando configuracao valida para Bedrock.")

    env_user = os.getenv("PROXY_USER", "").strip()
    env_pass = os.getenv("PROXY_PASSWORD", "").strip()
    if env_user and env_pass:
        proxy_url = proxy_helper.configure_proxy(user_id=env_user, password=env_pass)
        _log_note(
            logger,
            f"Proxy configurado automaticamente via PROXY_USER/PROXY_PASSWORD: {proxy_helper._mask_proxy_url(proxy_url)}",
            level="info",
        )
        return

    if non_interactive or not sys.stdin.isatty():
        raise RuntimeError(
            "Proxy nao configurado e execucao nao-interativa detectada. "
            "Defina HTTP_PROXY/HTTPS_PROXY ou PROXY_USER/PROXY_PASSWORD."
        )

    _log_note(logger, "Proxy nao detectado. Iniciando configuracao interativa via proxy.py...", level="info")
    proxy_helper.configure_proxy_interactive()


def _make_input_parquet_path(csv_path: Path, explicit_parquet: str | None) -> Path:
    """Resolve o parquet de analise: o explicito ou `OUTPUT_DIR/analise_<periodo>.parquet`.

    Raises:
        ValueError: Se for preciso inferir o periodo e o nome do CSV nao seguir o padrao.
    """
    if explicit_parquet:
        return Path(explicit_parquet)
    period = _infer_period_from_csv_name(csv_path)
    return OUTPUT_DIR / f"analise_{period}.parquet"


def _resolve_output_paths(csv_path: Path, output_stem: str | None) -> tuple[Path, Path, Path]:
    """Resolve os caminhos HTML, CSV e parquet do relatorio em ANALYZE_OUTPUT_DIR (criado se preciso).

    Args:
        csv_path: CSV de entrada (fornece o periodo quando `output_stem` e omitido).
        output_stem: Prefixo explicito; padrao `analyze_ia_report_<periodo>`.

    Returns:
        Tupla `(html, csv, parquet)` com o mesmo prefixo.

    Raises:
        ValueError: Se for preciso inferir o periodo e o nome do CSV nao seguir o padrao.
    """
    ANALYZE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if output_stem:
        stem = output_stem.strip()
    else:
        period = _infer_period_from_csv_name(csv_path)
        stem = f"analyze_ia_report_{period}"
    base = ANALYZE_OUTPUT_DIR / stem
    return base.with_suffix(".html"), base.with_suffix(".csv"), base.with_suffix(".parquet")


def _render_html(rows: list[dict[str, Any]], csv_name: str, parquet_name: str) -> str:
    """Gera o HTML do relatorio com um card por documento (emp, no_doc, data_lancto).

    Cada card traz os modelos que detectaram, uma tabela por registro (id, destino, cpf_cnpj,
    termo, nome, mont_mi, n modelos, textos do pagamento, features) e o motivo/confianca da LLM.

    Args:
        rows: Linhas de `_build_output_row`.
        csv_name: Nome do CSV de entrada (cabecalho).
        parquet_name: Nome da fonte de analise (cabecalho).

    Returns:
        Documento HTML completo.
    """
    cards: list[str] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("emp", "")), str(row.get("no_doc", "")), str(row.get("data_lancto_fmt", "")))
        grouped.setdefault(key, []).append(row)

    for idx, ((emp, no_doc, data_lancto), group_rows) in enumerate(grouped.items(), start=1):
        cards.append(_render_card(idx, emp, no_doc, data_lancto, group_rows))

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
        <div class=\"meta\">Gerado em: {escape(generated_at)} | CSV: {escape(csv_name)} | Parquet: {escape(parquet_name)} | Registros: {len(rows)} | Grupos no_doc: {len(grouped)}</div>
        {body}
    </div>
</body>
</html>
"""


def _render_card(idx: int, emp: str, no_doc: str, data_lancto: str, group_rows: list[dict[str, Any]]) -> str:
    """Gera o card HTML de um documento (motivo/confianca e unidade vem do primeiro registro).

    Args:
        idx: Posicao do documento no relatorio (1-based).
        emp: Empresa do documento.
        no_doc: Numero do documento.
        data_lancto: Data do lancamento em dd/mm/aaaa.
        group_rows: Linhas dos registros do documento.

    Returns:
        Trecho HTML `<section class='card'>`.
    """
    unidade = str(group_rows[0].get("area_depto", ""))
    motivo = str(group_rows[0].get("motivo_atipicidade", ""))
    confianca = group_rows[0].get("confianca_ia")
    conf_text = "" if confianca is None else f"{float(confianca):.1f}%"
    score_r_val = _normalize_score_r_pct(group_rows[0].get("score_r_pct"))
    score_r_text = "" if score_r_val is None else f"{score_r_val:.2f}%"

    modelos_set = {str(model) for item in group_rows for model in item.get("modelos_detectaram", [])}
    modelos_text = ", ".join(sorted(modelos_set)) if modelos_set else "(nenhum)"

    table_rows = "".join(_render_record_row(item) for item in group_rows)
    return (
        "<section class='card'>"
        f"<div class='l1'>[{idx}] emp: {escape(emp)} | no_doc: {escape(no_doc)} | data_lancto: {escape(data_lancto)} | Unidade: {escape(unidade)} | Registros: {len(group_rows)} | ScoreR: {escape(score_r_text)}</div>"
        "<div class='ctx-title'>Modelos que detectaram (grupo no_doc)</div>"
        f"<div class='l4'>{escape(modelos_text)}</div>"
        "<table class='tbl'>"
        "<thead><tr><th>id</th><th>destino</th><th>cpf_cnpj</th><th>termo</th><th>nome</th><th>mont_mi</th>"
        "<th>n modelos</th><th>textos do pagamento</th><th>features</th></tr></thead>"
        f"<tbody>{table_rows}</tbody>"
        "</table>"
        "<div class='ctx-title'>Motivo de atipicidade (LLM)</div>"
        f"<div class='l6'>{escape(motivo)}</div>"
        f"<div class='l7'>Grau de confianca da IA: {escape(conf_text)}</div>"
        "</section>"
    )


def _render_record_row(item: dict[str, Any]) -> str:
    """Gera a linha `<tr>` de um registro; textos do pagamento vazios aparecem como 'encontra-se em branco na base'."""
    raw_features = item.get("features_context", {})
    features = raw_features if isinstance(raw_features, dict) else {}
    features_html = "<br>".join(
        f"<span class='k'>{escape(str(k))}</span>: <span class='v'>{escape(str(v))}</span>"
        for k, v in features.items()
    ) or "-"
    texts_html = "<br>".join(
        f"<span class='k'>{escape(PAYMENT_TEXT_LABELS[col])}</span>: "
        f"{escape(_safe_strip(item.get(col)) or 'encontra-se em branco na base')}"
        for col in PAYMENT_TEXT_COLUMNS
    )
    return (
        "<tr>"
        f"<td>{escape(_canonical_doc_number(item.get('id', '')))}</td>"
        f"<td>{escape(_canonical_doc_number(item.get('destino', '')))}</td>"
        f"<td>{escape(_canonical_doc_number(item.get('cpf_cnpj', '')))}</td>"
        f"<td>{escape(_safe_strip(item.get('termo')))}</td>"
        f"<td>{escape(_safe_strip(item.get('nome')))}</td>"
        f"<td>{escape(str(item.get('mont_mi_original_fmt', '')))}</td>"
        f"<td>{int(item.get('n_modelos_sinalizado', 0) or 0)}</td>"
        f"<td>{texts_html}</td>"
        f"<td>{features_html}</td>"
        "</tr>"
    )


EXPORT_COLUMNS = [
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
    *PAYMENT_TEXT_COLUMNS,
]


def _to_export_dataframe(records_out: list[dict[str, Any]]) -> pd.DataFrame:
    """Converte as linhas de saida no DataFrame tipado do parquet do relatorio (colunas EXPORT_COLUMNS).

    Args:
        records_out: Linhas de `_build_output_row`.

    Returns:
        DataFrame com EXPORT_COLUMNS; vazio (so colunas) quando nao ha linhas.

    Raises:
        KeyError: Se alguma linha nao tiver um campo obrigatorio (score_r_pct e opcional).
    """
    if not records_out:
        return pd.DataFrame(columns=EXPORT_COLUMNS)

    df = pd.DataFrame(records_out)
    out = pd.DataFrame()
    out["csv_row"] = pd.to_numeric(df["csv_row"], errors="coerce").fillna(0).astype("int64")
    out["emp"] = df["emp"].astype("string")
    out["no_doc"] = df["no_doc"].astype("string")
    out["data_lancto"] = df["data_lancto_fmt"].astype("string")
    out["unidade"] = df["area_depto"].astype("string")
    out["id"] = df["id"].astype("string")
    for col in ["destino", "cpf_cnpj", "termo", "nome"]:
        out[col] = df[col].astype("string")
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
    for col in PAYMENT_TEXT_COLUMNS:
        out[col] = df[col].astype("string")
    return out


def _to_brazilian_csv_frame(parquet_like_df: pd.DataFrame) -> pd.DataFrame:
    """Formata as colunas numericas do relatorio no padrao BR para o CSV (confianca com 1 casa, demais com 2)."""
    out = parquet_like_df.copy()
    for col in ["mont_mi", "score_r_pct", "media", "mediana", "lower_bound", "upper_bound"]:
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
    """Grava o HTML, o parquet (snappy) e o CSV `;` com numeros no padrao BR do relatorio.

    Args:
        html: Documento HTML do relatorio.
        rows: Linhas de `_build_output_row`.
        html_path: Destino do HTML.
        csv_path: Destino do CSV.
        parquet_path: Destino do parquet.
    """
    html_path.write_text(html, encoding="utf-8")

    parquet_df = _to_export_dataframe(rows)
    parquet_df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")

    csv_df = _to_brazilian_csv_frame(parquet_df)
    csv_df.to_csv(csv_path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
    main()
