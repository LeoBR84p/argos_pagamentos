import argparse
import hashlib
import logging
import os
import time
from typing import Any
import win32com.client
import pyarrow as pa
import pandas as pd
import pyarrow.parquet as pq
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from config import VARIANTE, DATA_DE, DATA_ATE
from helpers import get_general_logger, log_pipeline_step, ensure_project_dirs
from paths import MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, BASE_USERS, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR, ETL_PATH

# ── Mapeamento de colunas SAP → nomes canônicos ───────────────────────────────
COL_MAP: dict[str, str] = {
    """Extrai relatório FBL1N do SAP via GUI Scripting e salva como parquet.

    Fluxo:
        1. Conecta à sessão SAP ativa.
        2. Abre FBL1N e carrega variante via diálogo.
        3. Preenche datas e flags de seleção.
        4. Executa e exporta como planilha XLSX.
        5. Converte o XLSX exportado para parquet snappy.
        6. Consolida os registros em base_pagamentos_raw.parquet (zstd-15).

    Args:
        overwrite: Se True, registros já existentes na base com o mesmo record_hash
            são substituídos (upsert). Se False, apenas registros novos são inseridos.

    Raises:
        RuntimeError: Se não houver sessão SAP disponível.
    """
    ensure_project_dirs()
    logger = get_general_logger(__file__)
    total_steps = 8

    # converter datas ISO para formato SAP (DD.MM.AAAA)
    data_de_sap = datetime.strptime(DATA_DE, "%Y-%m-%d").strftime("%d.%m.%Y")
    data_ate_sap = datetime.strptime(DATA_ATE, "%Y-%m-%d").strftime("%d.%m.%Y")

    # caminhos de saída
    nome_base = f"sap_fbl1n_{DATA_DE}_{DATA_ATE}"
    caminho_xlsx = Path(ETL_PATH) / f"{nome_base}.xlsx"
    caminho_parquet = Path(ETL_PATH) / f"{nome_base}.parquet"

    with tqdm(total=total_steps, desc="Pipeline ETL SAP", unit="etapa") as pbar:
        # conexão com SAP GUI
        step_start = datetime.now()
        try:
            sap_gui_auto = win32com.client.GetObject("SAPGUI")
            application = sap_gui_auto.GetScriptingEngine
            connection = application.Children(0)
            session = connection.Children(0)
        except (OSError, AttributeError, RuntimeError) as e:
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"1/{total_steps} - conexão sap",
                start_time=step_start,
                end_time=step_end,
                result=f"ERRO: {e}",
            )
            raise RuntimeError(f"Falha ao conectar ao SAP GUI: {e}") from e
        session.findById("wnd[0]").maximize
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - conexão sap",
            start_time=step_start,
            end_time=step_end,
            result="sessão conectada",
        )
        pbar.set_postfix_str("sessão=ok")
        pbar.update(1)

        # abrir fbl1n
        step_start = datetime.now()
        session.findById("wnd[0]/tbar[0]/okcd").text = "/nFBL1N"
        session.findById("wnd[0]").sendVKey(0)
        time.sleep(1)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - abrir fbl1n",
            start_time=step_start,
            end_time=step_end,
            result="transação aberta",
        )
        pbar.set_postfix_str("transação=FBL1N")
        pbar.update(1)

        # carregar variante via botão obter variante (btn[17])
        step_start = datetime.now()
        session.findById("wnd[0]/tbar[1]/btn[17]").press()
        time.sleep(0.5)
        session.findById("wnd[1]/usr/txtV-LOW").text = VARIANTE
        session.findById("wnd[1]/usr/txtENAME-LOW").text = ""
        session.findById("wnd[1]/tbar[0]/btn[8]").press()
        time.sleep(0.5)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - carregar variante",
            start_time=step_start,
            end_time=step_end,
            result=f"variante={VARIANTE}",
        )
        pbar.set_postfix_str(f"variante={VARIANTE}")
        pbar.update(1)

        # preencher tela: radio button, datas, flags
        step_start = datetime.now()
        session.findById("wnd[0]/usr/radX_AISEL").select()
        time.sleep(0.3)
        session.findById("wnd[0]/usr/ctxtSO_BUDAT-LOW").text = data_de_sap
        session.findById("wnd[0]/usr/ctxtSO_BUDAT-HIGH").text = data_ate_sap
        session.findById("wnd[0]/usr/chkX_NORM").selected = True
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - preencher filtros",
            start_time=step_start,
            end_time=step_end,
            result=f"data_de={data_de_sap}; data_ate={data_ate_sap}",
        )
        pbar.set_postfix_str(f"período={DATA_DE}..{DATA_ATE}")
        pbar.update(1)

        # executar relatório (F8)
        step_start = datetime.now()
        session.findById("wnd[0]/tbar[1]/btn[8]").press()
        time.sleep(5)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - executar relatório",
            start_time=step_start,
            end_time=step_end,
            result="relatório executado",
        )
        pbar.set_postfix_str("execução=ok")
        pbar.update(1)

        # exportar: lista > exportar > planilha
        step_start = datetime.now()
        session.findById("wnd[0]/mbar/menu[0]/menu[3]/menu[2]").select()
        time.sleep(0.5)

        session.findById(
            "wnd[1]/usr/subSUBSCREEN_STEPLOOP:SAPLSPO5:0150/sub:SAPLSPO5:0150/radSPOPLI-SELFLAG[0,0]"
        ).select()
        session.findById("wnd[1]/tbar[0]/btn[0]").press()
        time.sleep(0.5)

        session.findById("wnd[1]/usr/ctxtDY_PATH").text = str(caminho_xlsx.parent)
        session.findById("wnd[1]/usr/ctxtDY_FILENAME").text = caminho_xlsx.name
        session.findById("wnd[1]/tbar[0]/btn[0]").press()
        time.sleep(2)
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"6/{total_steps} - exportar arquivo",
            start_time=step_start,
            end_time=step_end,
            result=f"xlsx={caminho_xlsx}",
        )
        pbar.set_postfix_str(f"xlsx={caminho_xlsx.name}")
        pbar.update(1)

        # converter xlsx para parquet
        step_start = datetime.now()
        df, read_stats = _read_sap_export(caminho_xlsx)
        df.columns = df.columns.str.strip()

        rows_segment_mismatch = _stat_to_int(read_stats.get("rows_segment_mismatch", 0))
        rows_ignored = _stat_to_int(read_stats.get("rows_ignored", 0))

        if rows_segment_mismatch > 0:
            print(
                "ALERTA: "
                f"{rows_segment_mismatch} linha(s) com quantidade de segmentos diferente de {EXPECTED_PIPE_SEGMENTS} "
                "foram ignoradas no parser SAP."
            )
            sample_mismatch_lines = read_stats.get("sample_segment_mismatch_line_numbers", [])
            if sample_mismatch_lines:
                print(f"ALERTA: linhas com segmentos diferentes (amostra): {sample_mismatch_lines}")
        if rows_ignored > 0:
            print(
                "INFO: "
                f"{rows_ignored} linha(s) foram ignoradas durante a leitura do arquivo exportado pelo SAP."
            )
            sample_ignored_lines = read_stats.get("sample_ignored_line_numbers", [])
            if sample_ignored_lines:
                print(f"INFO: linhas ignoradas (amostra): {sample_ignored_lines}")
            skipped_rows_file = str(read_stats.get("skipped_rows_file", "") or "")
            if skipped_rows_file:
                print(f"INFO: arquivo com linhas ignoradas: {skipped_rows_file}")

COL_MAP: dict[str, str] = {
    "Empr": "emp",
    "Nº doc.": "no_doc",
    "Ti": "tipo_doc",
    "Data lçto.": "data_lancto",
    "Mont.em MI": "mont_mi",
    "Moe": "mi",
    "Fornecedor": "destino",
    "Pré-ed": "user1",
    "Usuári": "user2",
    "DocCompens": "doc_comp",
    "Tp.": "tp_pagto",
    "C": "camara",
    "M": "modalidade",
    "Referência": "txt_referencia",
    "Atribuição": "txt_atribuicao",
    "Histórico Padrão": "txt_hist_padrao",
    "Estorno c/": "estorno",
    "Razão": "no_conta",
    "Histórico": "txt_hist_completo",
    "Ref.fatura": "txt_fatura",
    "Texto cabeçalho documento": "txt_cabecalho",
}

EXPECTED_PIPE_SEGMENTS: int = 23
MAX_TRACKED_LINE_SAMPLES: int = 20
RESIDUAL_TMP_SKIPPED_FILES: tuple[str, ...] = (
    "_tmp_spool_test_skipped.xlsx",
    "_tmp_spool_bad_segments_skipped.xlsx",
)


# Tempos de espera SAP — valores calibrados para uso interativo em rede corporativa.
_SAP_SLEEP_OPEN_FBL1N: float = 1.0
_SAP_SLEEP_VARIANT_PRESS: float = 0.5
_SAP_SLEEP_FILL_FILTERS: float = 0.3
_SAP_SLEEP_EXECUTE_REPORT: float = 5.0
_SAP_SLEEP_EXPORT_FORMAT: float = 0.5
_SAP_SLEEP_EXPORT_SAVE: float = 2.0

# Schema Parquet de saída — definido como constante de módulo para evitar
# recriação a cada escrita e garantir consistência entre main() e _run_fix_mode().
_OUTPUT_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("record_hash", pa.string()),
        pa.field("emp", pa.dictionary(pa.int32(), pa.string())),
        pa.field("no_doc", pa.string()),
        pa.field("tipo_doc", pa.dictionary(pa.int32(), pa.string())),
        pa.field("data_lancto", pa.date64()),
        pa.field("mont_mi", pa.float64()),
        pa.field("natureza", pa.dictionary(pa.int32(), pa.int8())),
        pa.field("mi", pa.dictionary(pa.int32(), pa.string())),
        pa.field("destino", pa.dictionary(pa.int32(), pa.string())),
        pa.field("user1", pa.dictionary(pa.int32(), pa.string())),
        pa.field("user2", pa.dictionary(pa.int32(), pa.string())),
        pa.field("doc_comp", pa.string()),
        pa.field("tp_pagto", pa.dictionary(pa.int32(), pa.string())),
        pa.field("camara", pa.dictionary(pa.int32(), pa.string())),
        pa.field("modalidade", pa.dictionary(pa.int32(), pa.string())),
        pa.field("txt_referencia", pa.string()),
        pa.field("txt_atribuicao", pa.string()),
        pa.field("txt_hist_padrao", pa.string()),
        pa.field("estorno", pa.dictionary(pa.int32(), pa.string())),
        pa.field("no_conta", pa.dictionary(pa.int32(), pa.string())),
        pa.field("txt_hist_completo", pa.string()),
        pa.field("txt_fatura", pa.string()),
        pa.field("txt_cabecalho", pa.string()),
    ]
)

_TOTAL_STEPS: int = 7


def main() -> None:
    """Extrai relatório FBL1N do SAP via GUI Scripting e salva como parquet."""
    ensure_project_dirs(MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, BASE_USERS, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR)
    logger = get_general_logger(__file__)

    data_de_sap = datetime.strptime(DATA_DE, "%Y-%m-%d").strftime("%d.%m.%Y")
    data_ate_sap = datetime.strptime(DATA_ATE, "%Y-%m-%d").strftime("%d.%m.%Y")
    nome_base = f"sap_fbl1n_{DATA_DE}_{DATA_ATE}"
    caminho_xlsx = Path(ETL_PATH) / f"{nome_base}.xlsx"
    caminho_parquet = Path(ETL_PATH) / f"{nome_base}.parquet"

    with tqdm(total=_TOTAL_STEPS, desc="Pipeline ETL SAP", unit="etapa", dynamic_ncols=True) as pbar:
        session = _sap_connect(logger, pbar)
        _sap_open_fbl1n(session, logger, pbar)
        _sap_load_variant(session, logger, pbar)
        _sap_fill_filters(session, data_de_sap, data_ate_sap, logger, pbar)
        _sap_execute_report(session, logger, pbar)
        _sap_export_xlsx(session, caminho_xlsx, logger, pbar)
        _sap_convert_to_parquet(caminho_xlsx, caminho_parquet, logger, pbar)

    print(f"XLSX salvo: {caminho_xlsx}")
    print(f"Parquet salvo: {caminho_parquet}")


def _sap_connect(logger: logging.Logger, pbar: tqdm) -> Any:
    """Conecta à sessão SAP GUI ativa e retorna o objeto de sessão."""
    step_start = datetime.now()
    try:
        sap_gui_auto = win32com.client.GetObject("SAPGUI")
        application = sap_gui_auto.GetScriptingEngine
        connection = application.Children(0)
        session = connection.Children(0)
    except (OSError, AttributeError, RuntimeError) as e:
        log_pipeline_step(logger, executed_file=__file__, step_idx=1, total_steps=_TOTAL_STEPS, step_name="conexão sap", step_start=step_start, result=f"ERRO: {e}")
        raise RuntimeError(f"Falha ao conectar ao SAP GUI: {e}") from e
    session.findById("wnd[0]").maximize
    log_pipeline_step(logger, executed_file=__file__, step_idx=1, total_steps=_TOTAL_STEPS, step_name="conexão sap", step_start=step_start, result="sessão conectada")
    pbar.set_postfix_str("sessão=ok")
    pbar.update(1)
    return session


def _sap_open_fbl1n(session: Any, logger: logging.Logger, pbar: tqdm) -> None:
    """Navega para a transação FBL1N na sessão SAP."""
    step_start = datetime.now()
    session.findById("wnd[0]/tbar[0]/okcd").text = "/nFBL1N"
    session.findById("wnd[0]").sendVKey(0)
    time.sleep(_SAP_SLEEP_OPEN_FBL1N)
    log_pipeline_step(logger, executed_file=__file__, step_idx=2, total_steps=_TOTAL_STEPS, step_name="abrir fbl1n", step_start=step_start, result="transação aberta")
    pbar.set_postfix_str("transação=FBL1N")
    pbar.update(1)


def _sap_load_variant(session: Any, logger: logging.Logger, pbar: tqdm) -> None:
    """Carrega a variante de seleção via botão Obter variante (btn[17])."""
    step_start = datetime.now()
    session.findById("wnd[0]/tbar[1]/btn[17]").press()
    time.sleep(_SAP_SLEEP_VARIANT_PRESS)
    session.findById("wnd[1]/usr/txtV-LOW").text = VARIANTE
    session.findById("wnd[1]/usr/txtENAME-LOW").text = ""
    session.findById("wnd[1]/tbar[0]/btn[8]").press()
    time.sleep(_SAP_SLEEP_VARIANT_PRESS)
    log_pipeline_step(logger, executed_file=__file__, step_idx=3, total_steps=_TOTAL_STEPS, step_name="carregar variante", step_start=step_start, result=f"variante={VARIANTE}")
    pbar.set_postfix_str(f"variante={VARIANTE}")
    pbar.update(1)


def _sap_fill_filters(session: Any, data_de_sap: str, data_ate_sap: str, logger: logging.Logger, pbar: tqdm) -> None:
    """Preenche radio button, datas e flag de documentos normais na tela FBL1N."""
    step_start = datetime.now()
    session.findById("wnd[0]/usr/radX_AISEL").select()
    time.sleep(_SAP_SLEEP_FILL_FILTERS)
    session.findById("wnd[0]/usr/ctxtSO_BUDAT-LOW").text = data_de_sap
    session.findById("wnd[0]/usr/ctxtSO_BUDAT-HIGH").text = data_ate_sap
    session.findById("wnd[0]/usr/chkX_NORM").selected = True
    log_pipeline_step(logger, executed_file=__file__, step_idx=4, total_steps=_TOTAL_STEPS, step_name="preencher filtros", step_start=step_start, result=f"data_de={data_de_sap}; data_ate={data_ate_sap}")
    pbar.set_postfix_str(f"período={DATA_DE}..{DATA_ATE}")
    pbar.update(1)


def _sap_execute_report(session: Any, logger: logging.Logger, pbar: tqdm) -> None:
    """Executa o relatório FBL1N pressionando F8."""
    step_start = datetime.now()
    session.findById("wnd[0]/tbar[1]/btn[8]").press()
    time.sleep(_SAP_SLEEP_EXECUTE_REPORT)
    log_pipeline_step(logger, executed_file=__file__, step_idx=5, total_steps=_TOTAL_STEPS, step_name="executar relatório", step_start=step_start, result="relatório executado")
    pbar.set_postfix_str("execução=ok")
    pbar.update(1)


def _sap_export_xlsx(session: Any, caminho_xlsx: Path, logger: logging.Logger, pbar: tqdm) -> None:
    """Exporta o resultado do FBL1N como planilha XLSX via menu Lista > Exportar."""
    step_start = datetime.now()
    session.findById("wnd[0]/mbar/menu[0]/menu[3]/menu[2]").select()
    time.sleep(_SAP_SLEEP_EXPORT_FORMAT)
    session.findById(
        "wnd[1]/usr/subSUBSCREEN_STEPLOOP:SAPLSPO5:0150/sub:SAPLSPO5:0150/radSPOPLI-SELFLAG[0,0]"
    ).select()
    session.findById("wnd[1]/tbar[0]/btn[0]").press()
    time.sleep(_SAP_SLEEP_EXPORT_FORMAT)
    session.findById("wnd[1]/usr/ctxtDY_PATH").text = str(caminho_xlsx.parent)
    session.findById("wnd[1]/usr/ctxtDY_FILENAME").text = caminho_xlsx.name
    session.findById("wnd[1]/tbar[0]/btn[0]").press()
    time.sleep(_SAP_SLEEP_EXPORT_SAVE)
    log_pipeline_step(logger, executed_file=__file__, step_idx=6, total_steps=_TOTAL_STEPS, step_name="exportar arquivo", step_start=step_start, result=f"xlsx={caminho_xlsx}")
    pbar.set_postfix_str(f"xlsx={caminho_xlsx.name}")
    pbar.update(1)


def _sap_convert_to_parquet(caminho_xlsx: Path, caminho_parquet: Path, logger: logging.Logger, pbar: tqdm) -> None:
    """Lê o XLSX exportado, normaliza e escreve em parquet com compressão zstd nível 15."""
    step_start = datetime.now()
    df, read_stats = _read_sap_export(caminho_xlsx)
    df.columns = df.columns.str.strip()

    rows_segment_mismatch = int(read_stats["rows_segment_mismatch"])
    rows_ignored = int(read_stats["rows_ignored"])

    if rows_segment_mismatch > 0:
        tqdm.write(f"ALERTA: {rows_segment_mismatch} linha(s) com segmentos diferentes de {EXPECTED_PIPE_SEGMENTS} ignoradas.")
        sample_mismatch_lines = read_stats.get("sample_segment_mismatch_line_numbers", [])
        if sample_mismatch_lines:
            tqdm.write(f"ALERTA: linhas com segmentos diferentes (amostra): {sample_mismatch_lines}")
    if rows_ignored > 0:
        tqdm.write(f"INFO: {rows_ignored} linha(s) ignoradas durante a leitura do arquivo SAP.")
        sample_ignored_lines = read_stats.get("sample_ignored_line_numbers", [])
        if sample_ignored_lines:
            tqdm.write(f"INFO: linhas ignoradas (amostra): {sample_ignored_lines}")
        skipped_rows_file = str(read_stats.get("skipped_rows_file", "") or "")
        if skipped_rows_file:
            tqdm.write(f"INFO: arquivo com linhas ignoradas: {skipped_rows_file}")

    df = _normalize_and_type_df(df, "XLSX SAP", start_id=1)
    table = pa.Table.from_pandas(df, schema=_OUTPUT_SCHEMA, preserve_index=False)
    pq.write_table(table, caminho_parquet, compression="zstd", compression_level=15)

    log_pipeline_step(
        logger,
        executed_file=__file__,
        step_idx=7,
        total_steps=_TOTAL_STEPS,
        step_name="converter parquet",
        step_start=step_start,
        result=(
            f"linhas={len(df)}; parquet={caminho_parquet}; "
            f"source_type={read_stats['source_type']}; "
            f"linhas_pipe={read_stats['pipe_lines_total']}; "
            f"linhas_ignoradas={rows_ignored}; "
            f"linhas_segmentos_diferentes_23={rows_segment_mismatch}"
        ),
    )
    pbar.set_postfix_str(f"linhas={len(df):,}")
    pbar.update(1)


def _build_record_hash(df: pd.DataFrame) -> pd.Series:
    """Computa SHA-256 de (emp, no_doc, ano_lancto, doc_comp) para identificação única de registros.

    A chave é construída concatenando os campos com separador '|' para evitar ambiguidades
    entre valores que poderiam colidir por concatenação simples. O ano é derivado de
    `data_lancto`, que deve estar como dtype datetime no DataFrame de entrada.

    Args:
        df: DataFrame com colunas `emp`, `no_doc`, `data_lancto` (datetime) e
            `doc_comp` já normalizadas por `_normalize_and_type_df`.

    Returns:
        Série de strings hexadecimais SHA-256 (64 caracteres cada), indexada como `df`.
    """
    ano = pd.to_datetime(df["data_lancto"]).dt.year.astype(str)
    chaves = (
        df["emp"].astype(str).str.strip()
        + "|" + df["no_doc"].astype(str).str.strip()
        + "|" + ano
        + "|" + df["doc_comp"].fillna("").astype(str).str.strip()
    )
    return pd.Series(
        [hashlib.sha256(str(s).encode("utf-8")).hexdigest() for s in chaves],
        index=df.index,
        dtype="string",
        name="record_hash",
    )


def _parse_mont_mi_and_natureza(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Converte montantes SAP para float e deriva indicador categórico de natureza.

    O valor em `mont_mi` é tratado no formato brasileiro (milhar '.' e decimal ',').
    O sinal à direita ('-') é removido do valor numérico e convertido para a coluna
    `natureza` (1 quando negativo e 0 caso contrário).
    """
    s = series.astype("string").str.strip()
    neg_mask = s.str.endswith("-", na=False)
    natureza = pd.Series(
        pd.Categorical(neg_mask.astype("int8"), categories=[0, 1]),
        index=series.index,
        name="natureza",
    )

    s = s.str.replace("-", "", regex=False)
    s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    mont = pd.to_numeric(s, errors="coerce").astype("float64")
    return mont, natureza


def _is_xlsx_zip(path: Path) -> bool:
    """Retorna True quando o arquivo possui assinatura ZIP (xlsx real).

    Le os 4 primeiros bytes e compara com a assinatura PK\x03\x04 (formato ZIP,
    base do XLSX). Em caso de erro de IO o arquivo e considerado nao-XLSX e a
    causa e registrada em log para diagnostico.
    """
    try:
        with path.open("rb") as f:
            return f.read(4) == b"PK\x03\x04"
    except OSError:
        return False


def _read_sap_text_spool(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Lê exportação textual do SAP em streaming e retorna DataFrame e estatísticas."""
    rows = []
    skipped_records = []
    stats = {
        "source_type": "text_spool",
        "pipe_lines_total": 0,
        "rows_parsed": 0,
        "rows_ignored": 0,
        "rows_header_or_separator": 0,
        "rows_segment_mismatch": 0,
        "sample_ignored_line_numbers": [],
        "sample_segment_mismatch_line_numbers": [],
        "skipped_rows_file": "",
    }

    # leitura em streaming para reduzir consumo de memoria em arquivos grandes
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            line_stripped = line.strip()
            if not line_stripped.startswith("|"):
                continue

            stats["pipe_lines_total"] += 1

            if "Empr" in line_stripped or "Ref.fatura" in line_stripped:
                stats["rows_ignored"] += 1
                stats["rows_header_or_separator"] += 1
                skipped_records.append(
                    {
                        "line_no": line_no,
                        "reason": "header_or_separator",
                        "segments": len(line.split("|")),
                        "raw_line": line.rstrip("\n"),
                    }
                )
                if len(stats["sample_ignored_line_numbers"]) < MAX_TRACKED_LINE_SAMPLES:
                    stats["sample_ignored_line_numbers"].append(line_no)
                continue
            if set(line_stripped).issubset({"|", "-"}):
                stats["rows_ignored"] += 1
                stats["rows_header_or_separator"] += 1
                skipped_records.append(
                    {
                        "line_no": line_no,
                        "reason": "header_or_separator",
                        "segments": len(line.split("|")),
                        "raw_line": line.rstrip("\n"),
                    }
                )
                if len(stats["sample_ignored_line_numbers"]) < MAX_TRACKED_LINE_SAMPLES:
                    stats["sample_ignored_line_numbers"].append(line_no)
                continue

            parts = line.split("|")
            if len(parts) != EXPECTED_PIPE_SEGMENTS:
                stats["rows_ignored"] += 1
                stats["rows_segment_mismatch"] += 1
                skipped_records.append(
                    {
                        "line_no": line_no,
                        "reason": "segment_mismatch",
                        "segments": len(parts),
                        "raw_line": line.rstrip("\n"),
                    }
                )
                if len(stats["sample_ignored_line_numbers"]) < MAX_TRACKED_LINE_SAMPLES:
                    stats["sample_ignored_line_numbers"].append(line_no)
                if len(stats["sample_segment_mismatch_line_numbers"]) < MAX_TRACKED_LINE_SAMPLES:
                    stats["sample_segment_mismatch_line_numbers"].append(line_no)
                continue

            fields = [parts[idx].strip() for idx in range(1, 22)]
            rows.append(fields)
            stats["rows_parsed"] += 1

    if not rows:
        raise ValueError("Não foi possível extrair linhas de dados do arquivo exportado pelo SAP.")

    if skipped_records:
        skipped_path = path.with_name(f"{path.stem}_skipped.xlsx")
        pd.DataFrame(skipped_records).to_excel(skipped_path, index=False)
        stats["skipped_rows_file"] = str(skipped_path)

    return pd.DataFrame(rows, columns=list(COL_MAP.keys())), stats


def _read_sap_export(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Lê exportação SAP em xlsx ou spool textual, preservando estatísticas de leitura."""
    if _is_xlsx_zip(path):
        try:
            df = pd.read_excel(path, dtype=str, engine="openpyxl")
        except Exception as exc:
            logging.getLogger("ingestion").warning("openpyxl falhou, tentando sem engine: %s", exc, exc_info=True)
            df = pd.read_excel(path, dtype=str)
        stats = {
            "source_type": "xlsx",
            "pipe_lines_total": 0,
            "rows_parsed": int(len(df)),
            "rows_ignored": 0,
            "rows_header_or_separator": 0,
            "rows_segment_mismatch": 0,
            "sample_ignored_line_numbers": [],
            "sample_segment_mismatch_line_numbers": [],
            "skipped_rows_file": "",
        }
        return df, stats
    return _read_sap_text_spool(path)



def _normalize_and_type_df(df: pd.DataFrame, source_label: str, start_id: int = 1) -> pd.DataFrame:
    """Padroniza colunas SAP, aplica tipagem final e cria id sequencial em texto."""
    df.columns = df.columns.map(lambda x: str(x).strip())

    # remove colunas extras comuns de exportacao
    df = df.drop(columns=["Unnamed: 0", "Unnamed: 5", "", "nan"], errors="ignore")

    missing_cols = [col for col in COL_MAP if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas esperadas ausentes no {source_label}: {missing_cols}")

    df = df[list(COL_MAP.keys())].rename(columns=COL_MAP)

    category_cols = [
        "emp",
        "tipo_doc",
        "mi",
        "destino",
        "user1",
        "user2",
        "tp_pagto",
        "camara",
        "modalidade",
        "no_conta",
        "estorno",
    ]
    string_cols = [
        "no_doc",
        "doc_comp",
        "txt_referencia",
        "txt_atribuicao",
        "txt_hist_padrao",
        "txt_hist_completo",
        "txt_fatura",
        "txt_cabecalho",
    ]

    for col in category_cols:
        df[col] = df[col].astype("string").str.strip().str.upper().astype("category")
    for col in string_cols:
        df[col] = df[col].astype("string").str.strip()

    mont_mi, natureza = _parse_mont_mi_and_natureza(df["mont_mi"])
    df["mont_mi"] = mont_mi
    df["natureza"] = natureza.astype("category")
    df["data_lancto"] = pd.to_datetime(
        df["data_lancto"].astype("string").str.strip(),
        format="%d.%m.%Y",
        errors="coerce",
    ).dt.normalize()

    df.insert(0, "id", pd.Series(range(start_id, start_id + len(df)), dtype="int64").astype("string"))
    df.insert(1, "record_hash", _build_record_hash(df))
    return df



def _select_file_by_index(files: list[Path], label: str) -> Path:
    """Solicita ao usuário o índice de arquivo em lista e retorna o Path escolhido."""
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo disponivel para seleção: {label}")

    print(f"\nSelecione {label}:")
    for idx, fp in enumerate(files, start=1):
        print(f"{idx}. {fp.name}")

    while True:
        choice = input(f"Indice de {label} [1-{len(files)}]: ").strip()
        if not choice.isdigit():
            print("Entrada invalida. Digite apenas o numero do indice.")
            continue
        pos = int(choice)
        if 1 <= pos <= len(files):
            return files[pos - 1]
        print("Indice fora do intervalo.")


def _run_fix_mode() -> None:
    """Executa o modo interativo de correcao e consolidacao do arquivo de ingestao."""
    ensure_project_dirs(MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, BASE_USERS, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR)
    etl_dir = Path(ETL_PATH)
    xlsx_files = sorted([p for p in etl_dir.glob("*.xlsx") if not p.name.endswith("_skipped.xlsx")])
    parquet_files = sorted(etl_dir.glob("*.parquet"))

    if not xlsx_files:
        print("Nenhum arquivo .xlsx encontrado para correcao em ETL_PATH.")
        return
    if not parquet_files:
        print("Nenhum arquivo .parquet encontrado para destino em ETL_PATH.")
        return

    src_xlsx = _select_file_by_index(xlsx_files, "arquivo xlsx corrigido")
    dst_parquet = _select_file_by_index(parquet_files, "arquivo parquet destino (append)")

    raw_df = pd.read_excel(src_xlsx, dtype=str)
    raw_cols = len(raw_df.columns)
    print(f"\nLayout detectado no xlsx: {raw_cols} coluna(s)")
    if raw_cols != EXPECTED_PIPE_SEGMENTS:
        print(
            "ERRO: layout invalido para modo fix. "
            f"Esperado: {EXPECTED_PIPE_SEGMENTS} colunas. Encontrado: {raw_cols}."
        )
        return

    confirm = input("Confirmar append no parquet destino? [Y/n]: ").strip()
    if confirm not in {"Y", "y", ""}:
        print("Operacao cancelada pelo usuario.")
        return

    if dst_parquet.exists():
        existing = pq.read_table(dst_parquet)
        if "id" in existing.column_names and existing.num_rows > 0:
            existing_ids = pd.to_numeric(existing.column("id").to_pandas(), errors="coerce")
            last_id = int(existing_ids.max()) if existing_ids.notna().any() else 0
        else:
            last_id = int(existing.num_rows)
        normalized_df = _normalize_and_type_df(raw_df, "XLSX corrigido", start_id=last_id + 1)
        new_table = pa.Table.from_pandas(normalized_df, schema=_OUTPUT_SCHEMA, preserve_index=False)
        new_table = new_table.cast(existing.schema, safe=False)
        combined = pa.concat_tables([existing, new_table])
        pq.write_table(combined, dst_parquet, compression="zstd", compression_level=15)
        print(f"Append concluido: +{len(normalized_df):,} linha(s) em {dst_parquet}")
        print(f"Total final: {combined.num_rows:,} linha(s)")
    else:
        normalized_df = _normalize_and_type_df(raw_df, "XLSX corrigido", start_id=1)
        new_table = pa.Table.from_pandas(normalized_df, schema=_OUTPUT_SCHEMA, preserve_index=False)
        pq.write_table(new_table, dst_parquet, compression="zstd", compression_level=15)
        print(f"Parquet destino criado: {dst_parquet} com {len(normalized_df):,} linha(s)")


def _merge_into_base(new_table: pa.Table, overwrite: bool) -> tuple[int, int]:
    """Acumula registros em base_pagamentos_raw.parquet usando record_hash como chave de controle.

    Sem a flag `overwrite`, apenas registros com `record_hash` ausente na base são inseridos.
    Com `overwrite`, registros com hash coincidente são substituídos (upsert) e novos são
    adicionados. A escrita final é atômica via rename de arquivo temporário.

    Args:
        new_table: Tabela PyArrow com schema completo, incluindo coluna `record_hash`.
        overwrite: Se True, realiza upsert por `record_hash`; se False, insere somente
            registros ainda ausentes.

    Returns:
        Tupla (registros_adicionados, registros_atualizados).

    Raises:
        KeyError: Se a coluna `record_hash` estiver ausente em `new_table` ou na base existente.
    """
    base_path = RAW_PAYMENTS_PATH

    if not base_path.exists():
        tmp_path = base_path.with_suffix(".tmp.parquet")
        pq.write_table(new_table, tmp_path, compression="zstd", compression_level=15)
        os.replace(tmp_path, base_path)
        return new_table.num_rows, 0

    existing = pq.read_table(base_path)

    if "record_hash" not in existing.schema.names:
        raise KeyError(
            f"Base '{base_path.name}' não possui coluna 'record_hash'. "
            "Recrie o arquivo base para usar o controle de chave."
        )

    existing_hash_set: set[str] = set(existing.column("record_hash").to_pylist())
    new_hash_list: list[str] = new_table.column("record_hash").to_pylist()

    if overwrite:
        new_hash_set = set(new_hash_list)
        keep_mask = pa.array([h not in new_hash_set for h in existing.column("record_hash").to_pylist()])
        existing_filtered = existing.filter(keep_mask)
        updated_count = existing.num_rows - existing_filtered.num_rows
        combined = pa.concat_tables([existing_filtered, new_table.cast(existing.schema, safe=False)])
        added_count = len(new_hash_list) - updated_count
    else:
        keep_new = pa.array([h not in existing_hash_set for h in new_hash_list])
        new_filtered = new_table.filter(keep_new)
        added_count = new_filtered.num_rows
        updated_count = 0
        if added_count == 0:
            return 0, 0
        combined = pa.concat_tables([existing, new_filtered.cast(existing.schema, safe=False)])

    tmp_path = base_path.with_suffix(".tmp.parquet")
    pq.write_table(combined, tmp_path, compression="zstd", compression_level=15)
    os.replace(tmp_path, base_path)
    return added_count, updated_count


def _run_import_parquet_mode(overwrite: bool) -> None:
    """Importa um parquet de extração SAP já existente para a base consolidada.

    Lê um arquivo `sap_fbl1n_*.parquet` do diretório ETL_PATH (selecionado interativamente),
    adiciona a coluna `record_hash` caso ausente e consolida em `base_pagamentos_raw.parquet`
    usando `_merge_into_base`. É o modo de uso quando a extração do SAP já foi realizada
    anteriormente e apenas a consolidação precisa ser executada.

    Args:
        overwrite: Repassado para `_merge_into_base`; quando True, realiza upsert por
            `record_hash` em vez de apenas inserir registros novos.
    """
    ensure_project_dirs()
    etl_dir = Path(ETL_PATH)
    parquet_files = sorted(
        p for p in etl_dir.glob("sap_fbl1n_*.parquet")
        if not p.name.startswith("base_")
    )

    if not parquet_files:
        print("Nenhum arquivo sap_fbl1n_*.parquet encontrado em ETL_PATH.")
        return

    src_parquet = _select_file_by_index(parquet_files, "arquivo parquet de extração SAP")

    existing_tbl = pq.read_table(src_parquet)
    print(f"\nArquivo selecionado: {src_parquet.name}")
    print(f"Linhas: {existing_tbl.num_rows:,}")

    overwrite_flag = "--overwrite" if overwrite else "(somente novos)"
    confirm = input(f"Confirmar importação para a base consolidada? {overwrite_flag} [Y/n]: ").strip()
    if confirm not in {"Y", "y", ""}:
        print("Operação cancelada pelo usuário.")
        return

    # se record_hash já existe, usa diretamente; caso contrário, reconstrói via normalize
    if "record_hash" in existing_tbl.schema.names:
        table = existing_tbl.cast(_output_schema(), safe=False)
    else:
        df = existing_tbl.to_pandas()
        # determina start_id a partir da base existente para evitar colisão de id
        if RAW_PAYMENTS_PATH.exists():
            base_ids = pd.to_numeric(
                pq.read_table(RAW_PAYMENTS_PATH, columns=["id"]).column("id").to_pandas(),
                errors="coerce",
            )
            start_id = int(base_ids.max()) + 1 if base_ids.notna().any() else 1
        else:
            start_id = 1
        # verifica se já está no formato normalizado (tem coluna 'id' com sequencial)
        if "id" in df.columns and all(c in df.columns for c in COL_MAP.values()):
            df["data_lancto"] = pd.to_datetime(df["data_lancto"])
            df["record_hash"] = _build_record_hash(df)
            df["id"] = pd.Series(range(start_id, start_id + len(df)), dtype="int64").astype("string")
            table = pa.Table.from_pandas(df, schema=_output_schema(), preserve_index=False)
        else:
            # parquet no formato bruto SAP (colunas em português)
            normalized_df = _normalize_and_type_df(df, src_parquet.name, start_id=start_id)
            table = pa.Table.from_pandas(normalized_df, schema=_output_schema(), preserve_index=False)

    added, updated = _merge_into_base(table, overwrite)
    print(f"Importação concluída: adicionados={added:,} | atualizados={updated:,}")
    print(f"Base consolidada: {RAW_PAYMENTS_PATH}")


def _cleanup_residual_tmp_spool_files() -> None:
    """Remove arquivos residuais de spool temporario gerados em cenarios de teste."""
    project_root = Path(__file__).resolve().parents[1]
    candidate_dirs = {
        project_root,
        Path.cwd(),
        Path(ETL_PATH),
        Path(INPUT_DIR),
    }

    logger = get_general_logger(__file__)
    for base_dir in candidate_dirs:
        for filename in RESIDUAL_TMP_SKIPPED_FILES:
            candidate = base_dir / filename
            if not candidate.exists():
                continue
            try:
                candidate.unlink()
                logger.info("arquivo residual removido: %s", candidate)
            except OSError as exc:
                logger.warning("falha ao remover residual %s: %s", candidate, exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL SAP FBL1N")
    parser.add_argument("--fix", action="store_true", help="Executa modo interativo de correcao e append em parquet")
    parser.add_argument(
        "--import-parquet",
        action="store_true",
        dest="import_parquet",
        help=(
            "Importa um sap_fbl1n_*.parquet ja existente para a base consolidada "
            "sem precisar do SAP aberto. Util para acumulacoes mensais de arquivos ja extraidos."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Upsert na base acumulada: registros com record_hash coincidente sao substituidos. "
            "Sem esta flag, apenas registros novos sao inseridos."
        ),
    )
    args = parser.parse_args()

    try:
        if args.fix:
            _run_fix_mode()
        elif args.import_parquet:
            _run_import_parquet_mode(overwrite=args.overwrite)
        else:
            main(overwrite=args.overwrite)
    finally:
        _cleanup_residual_tmp_spool_files()
