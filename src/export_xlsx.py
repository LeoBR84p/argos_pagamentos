"""Relatorio xlsx dos pagamentos analisados pelo analyze_ia, com os campos da base de pagamentos e do cadastro BP.

Entrada: o relatorio do analyze_ia (output/analyze/analyze_ia_report_<periodo>.parquet, o mais recente ou
--input), com uma linha por pagamento (id) e o motivo da LLM por documento. Os campos que o relatorio nao traz
com o tipo original (data_lancto, tipo_doc, user2, destino, txt_hist_completo) sao lidos de
input/base_pagamentos_raw.parquet pelos ids do relatorio; nome e cpf_cnpj do destino vem do cadastro de
parceiros (input/processed/base_bp.parquet). Nao recalcula motivos nem sinais (isso pertence ao analyze_ia).

Saida: output/relatorio_<periodo>.xlsx (uma aba por bloco de ate 1.048.575 linhas).

Uso:
    python src/export_xlsx.py                       # relatorio mais recente do analyze_ia
    python src/export_xlsx.py --input <parquet>     # relatorio especifico
    python src/export_xlsx.py --skip-if-stale       # nao faz nada se o relatorio do analyze_ia
                                                    # for mais antigo que o CSV de entrada mais recente
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from openpyxl import Workbook
from openpyxl.cell import Cell, WriteOnlyCell
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from tqdm import tqdm

from analyze_ia import _load_base_bp_by_destino
from helpers import get_general_logger, log_execution_event
from paths import ANALYZE_DIR, OUTPUT_DIR, RAW_PAYMENTS_PATH

REPORT_GLOB = "analyze_ia_report_*.parquet"
INPUT_CSV_GLOB = "analyze_ia_*.csv"
# Colunas lidas da base de pagamentos (so as que o relatorio nao traz, ou nao traz com o tipo original).
PAYMENT_COLUMNS = ["id", "data_lancto", "tipo_doc", "user2", "destino", "txt_hist_completo"]
OUTPUT_COLUMNS = [
    "id", "emp", "no_doc", "data_lancto", "unidade", "tipo_doc", "mont_mi",
    "motivo_atipicidade_LLM", "user", "destino", "nome_destino", "cpf_cnpj", "txt_hist_completo",
    "modelos_detectaram",
]
DATE_COLUMNS = {"data_lancto"}
EXCEL_MAX_ROWS = 1_048_575  # linhas de dados por aba (1.048.576 menos o cabecalho)
COLUMN_WIDTHS = {"motivo_atipicidade_LLM": 80, "txt_hist_completo": 40, "nome_destino": 40, "modelos_detectaram": 40}
_NUMBER_RE = re.compile(r"[-+]?\d+(\.0+)?")
TOTAL_STEPS = 4


def main(argv: list[str] | None = None) -> int:
    """Gera o xlsx do relatorio do analyze_ia em 4 etapas registradas no pipeline_log.

    Etapas: resolver o relatorio (mais recente ou `--input`); ler relatorio, base de pagamentos
    (por id) e base_bp (por destino); montar as colunas OUTPUT_COLUMNS; gravar o xlsx.

    Args:
        argv: Argumentos de linha de comando (`None` usa `sys.argv`).

    Returns:
        0 em sucesso ou quando pulado por `--skip-if-stale`; 1 quando nao ha relatorio do analyze_ia.

    Raises:
        FileNotFoundError: Se a base de pagamentos nao existir.
        ValueError: Se o relatorio ou a base de pagamentos nao tiverem as colunas esperadas.
    """
    parser = argparse.ArgumentParser(description="Gera o xlsx dos pagamentos analisados pelo analyze_ia.")
    parser.add_argument("--input", type=Path, default=None, help=f"Relatorio do analyze_ia (padrao: {REPORT_GLOB} mais recente).")
    parser.add_argument("--payments", type=Path, default=RAW_PAYMENTS_PATH, help="Base de pagamentos (padrao: a da ingestao).")
    parser.add_argument("--output", type=Path, default=None, help="Arquivo xlsx (padrao: output/relatorio_<periodo>.xlsx).")
    parser.add_argument("--skip-if-stale", action="store_true",
                        help="Nao faz nada (exit 0) se nao houver relatorio ou se ele for anterior ao CSV do outcome_reader.")
    args = parser.parse_args(argv)
    logger = get_general_logger(__file__)

    with tqdm(total=TOTAL_STEPS, desc="Pipeline export_xlsx", unit="etapa") as pbar:
        start = datetime.now()
        report_path = args.input or _latest(ANALYZE_DIR, REPORT_GLOB)
        if report_path is None or (args.skip_if_stale and _is_stale(report_path)):
            reason = "nenhum relatorio do analyze_ia" if report_path is None else f"{report_path.name} anterior ao ultimo analyze_ia_*.csv"
            _log_step(logger, 1, "resolver relatorio", start, f"pulado: {reason}" if args.skip_if_stale else f"erro: {reason}")
            if args.skip_if_stale:
                print(f"export_xlsx pulado: {reason}. Rode python src/proxy.py --run \"python src/analyze_ia.py\" e depois este script.")
                return 0
            print(f"ERRO: {reason} em {ANALYZE_DIR}. Rode o analyze_ia antes.", file=sys.stderr)
            return 1
        _log_step(logger, 1, "resolver relatorio", start, f"relatorio={report_path.name}")
        pbar.update(1)

        start = datetime.now()
        report = _read_report(report_path)
        payments = _fetch_payment_fields(report["id"].unique().tolist(), args.payments)
        base_bp = _load_base_bp_by_destino(pd.concat([payments["destino"], report["destino"]], ignore_index=True))
        _log_step(logger, 2, "ler relatorio, pagamentos e base_bp", start,
                  f"linhas_relatorio={len(report)}; ids_na_base={len(payments)}; destinos_base_bp={len(base_bp)}")
        pbar.update(1)

        start = datetime.now()
        export_df, n_missing = build_export_frame(report, payments, base_bp)
        del report, payments, base_bp
        if n_missing:
            print(f"AVISO: {n_missing} id(s) do relatorio sem correspondencia na base de pagamentos (campos do pagamento vazios).", file=sys.stderr)
        no_name = int((export_df["nome_destino"] == "").sum())
        if no_name:
            print(f"AVISO: {no_name} linha(s) sem nome_destino no cadastro de parceiros (base_bp).", file=sys.stderr)
        _log_step(logger, 3, "montar colunas do xlsx", start,
                  f"linhas={len(export_df)}; ids_sem_pagamento={n_missing}; sem_nome_destino={no_name}")
        pbar.update(1)

        start = datetime.now()
        out_path = args.output or OUTPUT_DIR / f"relatorio_{_period_from_report(report_path)}.xlsx"
        n_sheets = write_xlsx(export_df, out_path)
        print(f"xlsx: {out_path} ({len(export_df):,} linha(s), {n_sheets} aba(s); fonte: {report_path.name})")
        _log_step(logger, 4, "gravar xlsx", start, f"linhas={len(export_df)}; abas={n_sheets}; saida={out_path.name}")
        pbar.update(1)
    return 0


def _log_step(logger: logging.Logger, step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
    """Registra a etapa `step_idx/TOTAL_STEPS - step_name` no pipeline_log, com fim = agora."""
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step=f"{step_idx}/{TOTAL_STEPS} - {step_name}",
        start_time=step_start,
        end_time=datetime.now(),
        result=result,
    )


def _latest(directory: Path, pattern: str) -> Path | None:
    """Devolve o arquivo mais recente (mtime) de `directory` que casa com `pattern`, ou `None`."""
    files = [p for p in directory.glob(pattern) if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _is_stale(report: Path) -> bool:
    """Indica se o relatorio e mais antigo que o CSV de entrada mais recente (outcome_reader rodou depois)."""
    latest_csv = _latest(OUTPUT_DIR, INPUT_CSV_GLOB)
    return latest_csv is not None and latest_csv.stat().st_mtime > report.stat().st_mtime


def _canonical_code(series: pd.Series) -> pd.Series:
    """Converte codigos (id, destino, no_doc) para texto: `'123.0'` vira `'123'`; nulo vira `''`."""
    text = series.astype("string").str.strip().fillna("")
    numeric_like = text.str.fullmatch(_NUMBER_RE.pattern).fillna(False).astype(bool)
    return text.mask(numeric_like, text.str.replace(r"\.0+$", "", regex=True)).astype(str)


def _read_report(path: Path) -> pd.DataFrame:
    """Le o relatorio parquet do analyze_ia e canonicaliza `id` e `destino`.

    Args:
        path: `analyze_ia_report_<periodo>.parquet`.

    Returns:
        DataFrame do relatorio.

    Raises:
        ValueError: Se faltar alguma coluna usada no xlsx.
    """
    df = pd.read_parquet(path)
    required = ("id", "emp", "no_doc", "unidade", "destino", "mont_mi", "motivo_atipicidade", "modelos_detectaram")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Relatorio do analyze_ia {path} sem as colunas {missing}; rode o analyze_ia novamente.")
    df = df.copy()
    df["id"] = _canonical_code(df["id"])
    df["destino"] = _canonical_code(df["destino"])
    return df


def _fetch_payment_fields(ids: list[str], payments_path: Path) -> pd.DataFrame:
    """Le da base de pagamentos as colunas PAYMENT_COLUMNS dos ids pedidos (filtro de ids no pyarrow).

    Args:
        ids: Ids canonicos do relatorio.
        payments_path: base_pagamentos_raw.parquet.

    Returns:
        DataFrame com PAYMENT_COLUMNS, `id` canonico e um registro por id (primeira ocorrencia).

    Raises:
        FileNotFoundError: Se `payments_path` nao existir.
        ValueError: Se a base nao tiver alguma coluna de PAYMENT_COLUMNS.
    """
    if not payments_path.exists():
        raise FileNotFoundError(f"Base de pagamentos nao encontrada: {payments_path}. Rode a ingestao.")
    available = pq.read_schema(payments_path).names
    missing = [c for c in PAYMENT_COLUMNS if c not in available]
    if missing:
        raise ValueError(f"Base de pagamentos {payments_path.name} sem as colunas {missing} (disponiveis: {available}).")
    out = pd.read_parquet(payments_path, columns=PAYMENT_COLUMNS, filters=[("id", "in", ids)], engine="pyarrow")
    for col in ["tipo_doc", "user2", "destino", "txt_hist_completo"]:
        out[col] = out[col].astype("string")
    out["id"] = _canonical_code(out["id"])
    return out.drop_duplicates(subset="id", keep="first").reset_index(drop=True)


def build_export_frame(report: pd.DataFrame, payments: pd.DataFrame, base_bp: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Monta as colunas OUTPUT_COLUMNS do xlsx a partir do relatorio, da base de pagamentos e da base_bp.

    `destino` vem da base de pagamentos e, sem correspondencia, do relatorio; `mont_mi` vem do
    relatorio (valor com sinal por natureza calculado em features.py). nome_destino/cpf_cnpj sao
    da base_bp por destino (`''` quando o destino nao esta no cadastro).

    Args:
        report: Relatorio do analyze_ia (`_read_report`).
        payments: Campos da base de pagamentos por id (`_fetch_payment_fields`).
        base_bp: Cadastro por destino (`destino`, `nome`, `cpf_cnpj`).

    Returns:
        Tupla `(frame, n_missing)`: frame com OUTPUT_COLUMNS e quantidade de linhas do relatorio sem id na base.
    """
    merged = report.merge(payments, on="id", how="left", suffixes=("_rel", ""), validate="many_to_one")
    n_missing = int((~report["id"].isin(payments["id"])).sum())
    destino = _canonical_code(merged["destino"]).where(merged["destino"].notna(), merged["destino_rel"])
    bp = base_bp.drop_duplicates(subset="destino").set_index("destino")
    out = pd.DataFrame({
        "id": merged["id"],
        "emp": merged["emp"].astype("string"),
        "no_doc": _canonical_code(merged["no_doc"]),
        "data_lancto": pd.to_datetime(merged["data_lancto"], errors="coerce"),
        "unidade": merged["unidade"].astype("string"),
        "tipo_doc": merged["tipo_doc"].astype("string"),
        "mont_mi": pd.to_numeric(merged["mont_mi"], errors="coerce"),
        "motivo_atipicidade_LLM": merged["motivo_atipicidade"].astype("string"),
        "user": merged["user2"].astype("string"),
        "destino": destino,
        "nome_destino": destino.map(bp["nome"]).fillna("").astype(str),
        "cpf_cnpj": destino.map(bp["cpf_cnpj"]).fillna("").astype(str),
        "txt_hist_completo": merged["txt_hist_completo"].astype("string"),
        "modelos_detectaram": merged["modelos_detectaram"].astype("string"),
    })
    return out[OUTPUT_COLUMNS], n_missing


def _period_from_report(path: Path) -> str:
    """Extrai o periodo do nome `analyze_ia_report_<periodo>.parquet` (outro nome devolve o proprio stem)."""
    stem = path.stem
    return stem[len("analyze_ia_report_"):] if stem.startswith("analyze_ia_report_") else stem


def write_xlsx(df: pd.DataFrame, path: Path) -> int:
    """Grava o xlsx em modo write-only com escrita atomica (arquivo .tmp renomeado ao final).

    Cabecalho em negrito congelado, autofiltro, datas dd/mm/aaaa e mont_mi com 2 casas; divide
    em abas de ate EXCEL_MAX_ROWS linhas.

    Args:
        df: Frame com OUTPUT_COLUMNS.
        path: Arquivo xlsx de saida (diretorio criado se preciso).

    Returns:
        Quantidade de abas gravadas (minimo 1).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    n_sheets = max(1, -(-len(df) // EXCEL_MAX_ROWS))
    last_col = get_column_letter(len(OUTPUT_COLUMNS))
    for s in range(n_sheets):
        chunk = df.iloc[s * EXCEL_MAX_ROWS:(s + 1) * EXCEL_MAX_ROWS]
        ws = wb.create_sheet(title="lancamentos" if n_sheets == 1 else f"lancamentos_{s + 1}")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{last_col}{len(chunk) + 1}"
        for idx, col in enumerate(OUTPUT_COLUMNS):
            ws.column_dimensions[get_column_letter(idx + 1)].width = COLUMN_WIDTHS.get(col, 16)
        header = []
        for col in OUTPUT_COLUMNS:
            cell = WriteOnlyCell(ws, value=col)
            cell.font = Font(bold=True)
            header.append(cell)
        ws.append(header)
        for row in chunk.itertuples(index=False, name=None):
            ws.append([_xlsx_cell(ws, col, value) for col, value in zip(OUTPUT_COLUMNS, row)])
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    tmp.replace(path)
    return n_sheets


# Any: aba write-only do openpyxl (sem tipo publico estavel) e escalar heterogeneo vindo de itertuples.
def _xlsx_cell(ws: Any, col: str, value: Any) -> Cell | None:
    """Cria a celula write-only de `value` na coluna `col` (nulo vira celula vazia).

    Args:
        ws: Aba write-only de destino.
        col: Nome da coluna (define o formato: data, mont_mi numerico ou texto).
        value: Valor da linha.

    Returns:
        Celula formatada, ou `None` para valor nulo.
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if col in DATE_COLUMNS:
        cell = WriteOnlyCell(ws, value=pd.Timestamp(value).to_pydatetime())
        cell.number_format = "DD/MM/YYYY"
        return cell
    if col == "mont_mi":
        cell = WriteOnlyCell(ws, value=float(value))
        cell.number_format = "#,##0.00"
        return cell
    return WriteOnlyCell(ws, value=str(value))


if __name__ == "__main__":
    raise SystemExit(main())
