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
from paths import MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR, ETL_PATH, RAW_PAYMENTS_PATH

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

_TOTAL_STEPS: int = 8

# Versão da chave de record_hash gravada na metadata do schema da base consolidada.
# v1: emp|no_doc|ano|doc_comp (colidia entre partidas do mesmo documento).
# v2: chave de _RECORD_HASH_KEY_COLUMNS. Bases com versão diferente não são mescladas,
# pois hashes de versões distintas nunca coincidem e duplicariam todos os registros.
RECORD_HASH_VERSION: int = 2
_RECORD_HASH_VERSION_KEY: bytes = b"record_hash_version"
_RECORD_HASH_KEY_COLUMNS: tuple[str, ...] = (
    "emp",
    "no_doc",
    "data_lancto",
    "doc_comp",
    "destino",
    "no_conta",
    "mont_mi",
    "natureza",
    "txt_atribuicao",
)


def main(overwrite: bool = False) -> None:
    """Extrai relatório FBL1N do SAP via GUI Scripting e consolida em base_pagamentos_raw.parquet.

    Fluxo:
        1. Conecta à sessão SAP ativa.
        2. Abre FBL1N e carrega variante via diálogo.
        3. Preenche datas e flags de seleção.
        4. Executa o relatório.
        5. Exporta como planilha XLSX.
        6. Converte o XLSX para parquet (ETL_PATH).
        7. Converte XLSX → parquet intermediário.
        8. Consolida os registros em base_pagamentos_raw.parquet (zstd-15).

    Args:
        overwrite: Se True, registros com mesmo record_hash são substituídos (upsert).
            Se False, apenas registros novos são inseridos.

    Raises:
        RuntimeError: Se não houver sessão SAP disponível.
    """
    ensure_project_dirs(MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR)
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
        table = _sap_convert_to_parquet(caminho_xlsx, caminho_parquet, logger, pbar)

        # consolidar na base acumulada
        step_start = datetime.now()
        added, updated = _merge_into_base(table, overwrite)
        log_pipeline_step(
            logger,
            executed_file=__file__,
            step_idx=8,
            total_steps=_TOTAL_STEPS,
            step_name="consolidar base",
            step_start=step_start,
            result=(
                f"registros_adicionados={added}; registros_atualizados={updated}; "
                f"base={RAW_PAYMENTS_PATH.name}; overwrite={overwrite}"
            ),
        )
        pbar.set_postfix_str(f"base: +{added} ~{updated}")
        pbar.update(1)

    total_novos = table.num_rows
    duplicatas_ignoradas = total_novos - added - updated
    print(f"Base consolidada: {RAW_PAYMENTS_PATH}")
    print(f"  Registros na extração : {total_novos:>10,}")
    print(f"  + adicionados à base  : {added:>10,}")
    print(f"  ~ atualizados (upsert): {updated:>10,}")
    print(f"  = duplicatas ignoradas: {duplicatas_ignoradas:>10,}")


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


def _sap_convert_to_parquet(caminho_xlsx: Path, caminho_parquet: Path, logger: logging.Logger, pbar: tqdm) -> pa.Table:
    """Lê o XLSX exportado, normaliza e escreve em parquet com compressão zstd nível 15.

    Returns:
        Tabela PyArrow normalizada, para uso na consolidação em base_pagamentos_raw.parquet.
    """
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
    return table


def _build_record_hash(df: pd.DataFrame) -> pd.Series:
    """Computa SHA-256 da chave de partida FBL1N (versão `RECORD_HASH_VERSION`).

    A chave concatena, com separador '|', os campos de `_RECORD_HASH_KEY_COLUMNS` com o
    ano de `data_lancto` no lugar da data:
    `emp|no_doc|ano(data_lancto)|doc_comp|destino|no_conta|mont_mi|natureza|txt_atribuicao`.
    Incluir destino, conta, montante, natureza e atribuição distingue partidas distintas
    de um mesmo documento, que colidiam na chave v1 (`emp|no_doc|ano|doc_comp`).

    Normalização estável (mesma partida gera o mesmo hash independentemente da origem,
    XLSX normalizado ou parquet relido, e do dtype pandas/categórico):
        - textos e categorias: `strip`; nulo -> "";
        - ano: inteiro sem casas decimais; `data_lancto` nula -> "";
        - `mont_mi`: `f"{v:.2f}"` (duas casas fixas, ex.: 100.0 e 100.00001 -> "100.00");
          NaN -> "";
        - `natureza`: inteiro 0/1; nulo -> "".

    Args:
        df: DataFrame com as colunas de `_RECORD_HASH_KEY_COLUMNS`; `data_lancto` deve ser
            conversível por `pd.to_datetime` e `natureza` conversível para inteiro.

    Returns:
        Série de strings hexadecimais SHA-256 (64 caracteres cada), indexada como `df`.

    Raises:
        KeyError: Se alguma coluna de `_RECORD_HASH_KEY_COLUMNS` estiver ausente em `df`.
    """
    def _text(col: str) -> pd.Series:
        return df[col].astype("string").str.strip().fillna("")

    ano = pd.to_datetime(df["data_lancto"]).dt.year.astype("Int64").astype("string").fillna("")
    mont = df["mont_mi"].astype("float64")
    mont_txt = pd.Series(
        ["" if pd.isna(v) else f"{v:.2f}" for v in mont],
        index=df.index,
        dtype="string",
    )
    natureza = df["natureza"].astype("Int64").astype("string").fillna("")
    chaves = (
        _text("emp")
        + "|" + _text("no_doc")
        + "|" + ano
        + "|" + _text("doc_comp")
        + "|" + _text("destino")
        + "|" + _text("no_conta")
        + "|" + mont_txt
        + "|" + natureza
        + "|" + _text("txt_atribuicao")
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
    ensure_project_dirs(MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR)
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
    adicionados. O `id` recebido em `new_table` é descartado e reatribuído por
    `_assign_stable_ids`: registros substituídos preservam o `id` da base e registros novos
    continuam a partir de `max(id) + 1`, mantendo junções por `id` com saídas anteriores.
    A base existente só é mesclada se a metadata do schema indicar
    `record_hash_version == RECORD_HASH_VERSION`; toda escrita (atômica, via
    `_write_base_atomically`) grava essa metadata.

    Args:
        new_table: Tabela PyArrow com schema completo, incluindo coluna `record_hash`
            calculada por `_build_record_hash` na versão atual.
        overwrite: Se True, realiza upsert por `record_hash`; se False, insere somente
            registros ainda ausentes.

    Returns:
        Tupla (registros_adicionados, registros_atualizados).

    Raises:
        ValueError: Se a base existente não tiver a metadata `record_hash_version` igual a
            `RECORD_HASH_VERSION` (base gerada com chave de hash anterior).
        KeyError: Se a coluna `record_hash` estiver ausente em `new_table` ou na base existente.
    """
    base_path = RAW_PAYMENTS_PATH

    if not base_path.exists():
        new_table = _assign_stable_ids(new_table, None)
        _write_base_atomically(new_table, base_path)
        return new_table.num_rows, 0

    base_metadata = pq.read_schema(base_path).metadata or {}
    base_version = base_metadata.get(_RECORD_HASH_VERSION_KEY)
    if base_version != str(RECORD_HASH_VERSION).encode("ascii"):
        raise ValueError(
            f"Base '{base_path}' foi gerada com outra chave de record_hash "
            f"(record_hash_version={base_version!r}; esperado {RECORD_HASH_VERSION}). "
            f"Renomeie ou remova '{base_path.name}' e reimporte as extrações executando "
            "`python src/ingestion.py --import-parquet` uma vez para cada arquivo "
            "sap_fbl1n_*.parquet."
        )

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
        new_table = _assign_stable_ids(new_table, existing)
        combined = pa.concat_tables([existing_filtered, new_table.cast(existing.schema, safe=False)])
        added_count = len(new_hash_list) - updated_count
    else:
        keep_new = pa.array([h not in existing_hash_set for h in new_hash_list])
        new_filtered = new_table.filter(keep_new)
        added_count = new_filtered.num_rows
        updated_count = 0
        if added_count == 0:
            return 0, 0
        new_filtered = _assign_stable_ids(new_filtered, existing)
        combined = pa.concat_tables([existing, new_filtered.cast(existing.schema, safe=False)])

    _write_base_atomically(combined, base_path)
    return added_count, updated_count


def _write_base_atomically(table: pa.Table, base_path: Path) -> None:
    """Grava a base consolidada com a versão de record_hash na metadata, de forma atômica.

    Acrescenta `record_hash_version = RECORD_HASH_VERSION` à metadata do schema (preservando
    as demais chaves, como a metadata `pandas`), escreve em `<base>.tmp.parquet` com zstd
    nível 15 e substitui o arquivo final via `os.replace`, de modo que leitores nunca vejam
    arquivo parcial.

    Args:
        table: Tabela completa da base consolidada a gravar.
        base_path: Caminho final da base (RAW_PAYMENTS_PATH).
    """
    metadata = dict(table.schema.metadata or {})
    metadata[_RECORD_HASH_VERSION_KEY] = str(RECORD_HASH_VERSION).encode("ascii")
    tmp_path = base_path.with_suffix(".tmp.parquet")
    pq.write_table(table.replace_schema_metadata(metadata), tmp_path, compression="zstd", compression_level=15)
    os.replace(tmp_path, base_path)


def _assign_stable_ids(new_table: pa.Table, existing: pa.Table | None) -> pa.Table:
    """Reatribui a coluna `id` de `new_table` para que seja única e estável na base consolidada.

    Cada linha nova é pareada com a base por (`record_hash`, ordem de ocorrência do hash):
    a k-ésima linha de um hash em `new_table` recebe o `id` da k-ésima linha com o mesmo
    hash em `existing` (preservação do `id` no upsert, inclusive quando a base já contém
    hashes repetidos). Linhas sem par recebem ids sequenciais a partir de `max(id) + 1`
    da base (ou de 1 quando não há base ou nenhum `id` numérico). Ids não numéricos na base
    são ignorados no cálculo do máximo e não são reaproveitados.

    Args:
        new_table: Tabela a consolidar, com colunas `id` e `record_hash`.
        existing: Base consolidada atual (com `id` e `record_hash`) ou None quando a base
            ainda não existe.

    Returns:
        `new_table` com a coluna `id` substituída por strings de inteiros, na mesma ordem
        de linhas.

    Raises:
        KeyError: Se `id` ou `record_hash` estiverem ausentes em `new_table` ou `existing`.
    """
    id_idx = new_table.schema.get_field_index("id")
    if id_idx < 0:
        raise KeyError("Tabela de entrada não possui coluna 'id'.")
    new_keys = pd.DataFrame({"record_hash": new_table.column("record_hash").to_pandas()})
    new_keys["occ"] = new_keys.groupby("record_hash", sort=False, dropna=False).cumcount()
    if existing is None:
        existing_keys = pd.DataFrame({"record_hash": pd.Series(dtype="string"), "id": pd.Series(dtype="float64")})
    else:
        existing_keys = pd.DataFrame(
            {
                "record_hash": existing.column("record_hash").to_pandas(),
                "id": pd.to_numeric(existing.column("id").to_pandas(), errors="coerce"),
            }
        )
    existing_keys["occ"] = existing_keys.groupby("record_hash", sort=False, dropna=False).cumcount()
    next_id = int(existing_keys["id"].max()) + 1 if existing_keys["id"].notna().any() else 1

    # merge left preserva a ordem de new_keys; (record_hash, occ) é único em existing_keys
    matched = new_keys.merge(existing_keys, on=["record_hash", "occ"], how="left")
    missing = matched["id"].isna()
    matched.loc[missing, "id"] = range(next_id, next_id + int(missing.sum()))
    ids = pa.array(matched["id"].astype("int64").astype(str).tolist(), type=pa.string())
    return new_table.set_column(id_idx, pa.field("id", pa.string()), ids)


def _cast_to_output_schema(table: pa.Table) -> pa.Table:
    """Converte tabela lida de parquet para `_OUTPUT_SCHEMA`, recodificando dicionários perdidos.

    O Parquet só preserva dictionary encoding de colunas textuais: `natureza`
    (`dictionary<int32, int8>`) volta como `int8` puro, e `Table.cast` não converte valor
    simples em dicionário (`ArrowNotImplementedError`). Colunas cujo tipo alvo é dicionário
    e que chegam sem dicionário são convertidas para o tipo de valor e reencodadas antes
    do cast final. As colunas são selecionadas e ordenadas conforme `_OUTPUT_SCHEMA`.

    Args:
        table: Tabela com todas as colunas de `_OUTPUT_SCHEMA` (colunas extras são ignoradas).

    Returns:
        Tabela com schema exatamente igual a `_OUTPUT_SCHEMA`.

    Raises:
        KeyError: Se alguma coluna de `_OUTPUT_SCHEMA` estiver ausente em `table`.
    """
    columns = []
    for field in _OUTPUT_SCHEMA:
        column = table.column(field.name)
        if pa.types.is_dictionary(field.type) and not pa.types.is_dictionary(column.type):
            column = column.cast(field.type.value_type, safe=False).dictionary_encode()
        columns.append(column.cast(field.type, safe=False))
    return pa.Table.from_arrays(columns, schema=_OUTPUT_SCHEMA)


def _run_import_parquet_mode(overwrite: bool) -> None:
    """Importa um parquet de extração SAP já existente para a base consolidada.

    Lê um arquivo `sap_fbl1n_*.parquet` do diretório ETL_PATH (selecionado interativamente)
    e consolida em `base_pagamentos_raw.parquet` via `_merge_into_base`. O `record_hash` é
    SEMPRE recalculado com a chave atual (`RECORD_HASH_VERSION`), mesmo que o parquet já
    traga a coluna (extrações antigas têm hash v1): parquet já normalizado passa por
    `_rehash_normalized_table`; parquet no layout bruto SAP (colunas em português) passa
    por `_normalize_and_type_df`. É o modo de uso quando a extração do SAP já foi
    realizada e também o caminho para recriar a base após mudança de versão do hash.

    Args:
        overwrite: Repassado para `_merge_into_base`; quando True, realiza upsert por
            `record_hash` em vez de apenas inserir registros novos.
    """
    ensure_project_dirs(MODEL_ARTIFACTS_DIR, LOG_DIR, INPUT_DIR, PROCESSED_DIR, OUTPUT_DIR, ANALYZE_DIR, TESTS_DIR)
    etl_dir = Path(ETL_PATH)
    parquet_files = sorted(
        p for p in etl_dir.glob("sap_fbl1n_*.parquet")
        if not p.name.startswith("base_")
    )

    if not parquet_files:
        print("Nenhum arquivo sap_fbl1n_*.parquet encontrado em ETL_PATH.")
        return

    src_parquet = _select_file_by_index(parquet_files, "arquivo parquet de extração SAP")

    source_table = pq.read_table(src_parquet)
    print(f"\nArquivo selecionado: {src_parquet.name}")
    print(f"Linhas: {source_table.num_rows:,}")

    overwrite_flag = "--overwrite" if overwrite else "(somente novos)"
    confirm = input(f"Confirmar importação para a base consolidada? {overwrite_flag} [Y/n]: ").strip()
    if confirm not in {"Y", "y", ""}:
        print("Operação cancelada pelo usuário.")
        return

    if set(COL_MAP.values()).issubset(source_table.schema.names):
        table = _rehash_normalized_table(source_table)
    else:
        # parquet no formato bruto SAP (colunas em português); ids provisórios, os
        # definitivos (estáveis e únicos na base) são atribuídos por _merge_into_base
        normalized_df = _normalize_and_type_df(source_table.to_pandas(), src_parquet.name, start_id=1)
        table = pa.Table.from_pandas(normalized_df, schema=_OUTPUT_SCHEMA, preserve_index=False)

    added, updated = _merge_into_base(table, overwrite)
    print(f"Importação concluída: adicionados={added:,} | atualizados={updated:,}")
    print(f"Base consolidada: {RAW_PAYMENTS_PATH}")


def _rehash_normalized_table(source_table: pa.Table) -> pa.Table:
    """Recalcula `record_hash` e ids provisórios de uma extração já normalizada.

    Descarta `id` e `record_hash` porventura presentes (o hash pode ser de versão
    anterior), calcula o hash atual por `_build_record_hash` convertendo para pandas apenas
    as colunas de `_RECORD_HASH_KEY_COLUMNS`, atribui ids provisórios 1..n (substituídos
    por `_merge_into_base`) e converte o resultado para `_OUTPUT_SCHEMA`.

    Args:
        source_table: Tabela lida de `sap_fbl1n_*.parquet` com todas as colunas de
            `COL_MAP.values()` já normalizadas.

    Returns:
        Tabela com schema exatamente igual a `_OUTPUT_SCHEMA` e `record_hash` na versão
        `RECORD_HASH_VERSION`.
    """
    key_df = source_table.select(list(_RECORD_HASH_KEY_COLUMNS)).to_pandas()
    record_hash = pa.array(_build_record_hash(key_df).tolist(), type=pa.string())
    del key_df
    ids = pa.array([str(i) for i in range(1, source_table.num_rows + 1)], type=pa.string())
    table = source_table.select([c for c in source_table.schema.names if c not in {"id", "record_hash"}])
    table = table.append_column("id", ids).append_column("record_hash", record_hash)
    return _cast_to_output_schema(table)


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
