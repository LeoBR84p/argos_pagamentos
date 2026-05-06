from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pywintypes
import win32com.client
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event, ensure_project_dirs
from paths import BASE_BP_PATH, INPUT_DIR, PROCESSED_DIR, RAW_PAYMENTS_PATH


SAP_MAX_INTERVAL_DISTANCE = 1000
SAP_MISSING_BATCH_TRIGGER = 5000
SAP_BATCH_SIZE = 15
SAP_INTERVAL_VISIBLE_ROWS = 15
SAP_TXT_CPCODEPAGE = "4110"


def main() -> None:
    """Orquestra geracao da base BP ou atualizacao via SAP conforme argumentos CLI."""
    args = _parse_args()
    logger = get_general_logger(__file__)

    step_start = datetime.now()
    ensure_project_dirs(INPUT_DIR, PROCESSED_DIR)
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="1/2 - preparar diretorios",
        start_time=step_start,
        end_time=step_end,
        result="diretorios verificados",
    )

    if args.updatesap:
        step_start = datetime.now()
        pending_count, updated_rows = update_bp_from_sap(
            max_distance=args.max_distance,
            batch_size=args.batch_size,
            logger=logger,
        )
        step_end = datetime.now()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step="2/2 - atualizar base_bp via SAP",
            start_time=step_start,
            end_time=step_end,
            result=(
                f"pendentes={pending_count}; destinos_atualizados={updated_rows}; "
                f"max_distance={args.max_distance}; batch_size={args.batch_size}"
            ),
        )
        return

    step_start = datetime.now()
    out_path, rows_written = build_base_bp_from_parquet()
    step_end = datetime.now()
    log_execution_event(
        logger,
        executed_file=__file__,
        process_step="2/2 - extrair destinos unicos e gravar parquet",
        start_time=step_start,
        end_time=step_end,
        result=f"parquet={out_path.name}; registros_gravados={rows_written}",
    )


def _parse_args() -> argparse.Namespace:
    """Interpreta argumentos CLI com defaults seguros para execucao local e testes."""
    parser = argparse.ArgumentParser(description="Geracao e atualizacao de base_bp.parquet")
    parser.add_argument(
        "--updatesap",
        action="store_true",
        help="Atualiza base_bp.parquet via consulta SAP BP para destinos pendentes",
    )
    parser.add_argument(
        "--max-distance",
        type=int,
        default=SAP_MAX_INTERVAL_DISTANCE,
        help="Distancia maxima entre inicio e fim de cada range SAP (padrao: 1000)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=SAP_BATCH_SIZE,
        help="Quantidade de ranges enviados por batch SAP",
    )
    args, _ = parser.parse_known_args()
    return args


def _missing_mask(series: pd.Series) -> pd.Series:
    """Retorna mascara booleana de valores ausentes/vazios em Series de qualquer dtype."""
    s = series.astype("string")
    return s.isna() | s.str.strip().eq("")


def _ensure_bp_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Garante schema minimo da base BP e padroniza tipos das colunas principais."""
    out = df.copy()
    if "nome" not in out.columns:
        out["nome"] = ""
    if "termo" not in out.columns:
        out["termo"] = ""
    if "cpf_cnpj" not in out.columns:
        out["cpf_cnpj"] = ""

    out["destino"] = out["destino"].astype("string").map(_canonical_destino)
    out["nome"] = out["nome"].astype("string").fillna("").str.strip()
    out["termo"] = out["termo"].astype("string").fillna("").str.strip().astype("category")
    out["cpf_cnpj"] = out["cpf_cnpj"].astype("string").fillna("").str.strip()
    out["destino"] = out["destino"].astype("category")
    return out


def _save_base_bp(df: pd.DataFrame, out_path: Path = BASE_BP_PATH) -> None:
    """Grava DataFrame da base BP em parquet snappy no caminho informado."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table_out = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table_out, out_path, compression="snappy")


def _chunked(items: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    """Divide lista de ranges em lotes de tamanho fixo."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def _build_optimal_ranges(destinos: pd.Series, max_distance: int = SAP_MAX_INTERVAL_DISTANCE) -> list[tuple[str, str]]:
    """Gera ranges numericos otimos para cobertura total com limite de distancia por intervalo."""
    nums = sorted({int(v) for v in destinos.astype("string") if re.fullmatch(r"\d+", str(v))})
    ranges: list[tuple[str, str]] = []

    i = 0
    while i < len(nums):
        start = nums[i]
        limit = start + max_distance
        j = i
        while j + 1 < len(nums) and nums[j + 1] <= limit:
            j += 1
        ranges.append((str(start), str(nums[j])))
        i = j + 1
    return ranges


def _connect_sap_session() -> Any:
    """Conecta na sessao SAP GUI ativa e retorna o objeto de sessao."""
    sap_gui_auto = win32com.client.GetObject("SAPGUI")
    application = sap_gui_auto.GetScriptingEngine
    connection = application.Children(0)
    session = connection.Children(0)
    session.findById("wnd[0]").maximize
    return session


def _try_press(session: Any, control_id: str) -> bool:
    """Tenta acionar um controle SAP por id e retorna True em caso de sucesso.

    Falhas COM/AttributeError sao silenciadas (este helper e usado como sonda
    para descobrir qual id existe na tela atual), mas a causa e registrada em
    `debug` no logger geral para diagnostico de quebras de layout do SAP.
    """
    try:
        session.findById(control_id).press()
        return True
    except Exception as exc:  # noqa: BLE001 - sonda de id; loga e segue
        get_general_logger(__file__).debug(
            "_try_press falhou em %s: %s", control_id, exc
        )
        return False


def _try_select(session: Any, control_id: str) -> bool:
    """Tenta selecionar um controle SAP por id e retorna True em caso de sucesso.

    Veja `_try_press` para a politica de logging em `debug`.
    """
    try:
        session.findById(control_id).select()
        return True
    except Exception as exc:  # noqa: BLE001 - sonda de id; loga e segue
        get_general_logger(__file__).debug(
            "_try_select falhou em %s: %s", control_id, exc
        )
        return False


def _close_secondary_windows(session: Any) -> None:
    """Fecha janelas SAP secundarias remanescentes para estabilizar a navegacao."""
    for win in (3, 2, 1):
        _try_press(session, f"wnd[{win}]/tbar[0]/btn[12]")


def _open_bp_selection(session: Any, retries: int = 3) -> None:
    """Abre transacao BP e navega ate a tela de entrada de intervalos com retry resiliente."""
    last_exc: Exception | None = None

    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            _close_secondary_windows(session)

            session.findById("wnd[0]/tbar[0]/okcd").text = "/nBP"
            session.findById("wnd[0]").sendVKey(0)
            time.sleep(0.5)
            session.findById("wnd[0]").sendVKey(4)
            time.sleep(0.5)

            more_pressed = False
            for win in (1, 2, 3):
                more_id = (
                    f"wnd[{win}]/usr/tabsG_SELONETABSTRIP/tabpTAB002/"
                    "ssubSUBSCR_PRESEL:SAPLSDH4:0220/sub:SAPLSDH4:0220/"
                    "btnG_SELFLD_TAB-MORE[4,56]"
                )
                if _try_press(session, more_id):
                    more_pressed = True
                    break

            if not more_pressed:
                raise RuntimeError("Botao MORE de selecao de campos nao encontrado no popup SAP.")

            intl_selected = False
            for win in (2, 3, 4):
                intl_id = f"wnd[{win}]/usr/tabsTAB_STRIP/tabpINTL"
                if _try_select(session, intl_id):
                    intl_selected = True
                    break

            if not intl_selected:
                raise RuntimeError("Aba INTL nao encontrada no popup de intervalos SAP.")

            return
        except Exception as exc:
            last_exc = exc
            time.sleep(0.6)

    raise RuntimeError("Falha ao abrir tela de selecao BP no SAP apos retries.") from last_exc


def _try_set_field_text(session: Any, field_id: str, value: str) -> bool:
    """Tenta preencher campo SAP por id e retorna True em caso de sucesso.

    Tenta tres estrategias: setattr direto em `text`/`Text`, e fallback com
    `setFocus()` + `caretPosition`. Falhas em todas sao registradas em `debug`
    com o `field_id` para diagnostico de mudancas de layout SAP.
    """
    try:
        control = session.findById(field_id)
    except pywintypes.com_error as exc:
        get_general_logger(__file__).debug(
            "_try_set_field_text findById falhou em %s: %s", field_id, exc
        )
        return False

    for attr in ("text", "Text"):
        try:
            setattr(control, attr, value)
            return True
        except (AttributeError, pywintypes.com_error):
            continue

    try:
        control.setFocus()
        control.caretPosition = len(value)
        control.text = value
        return True
    except Exception as exc:  # noqa: BLE001 - todas as estrategias falharam
        get_general_logger(__file__).debug(
            "_try_set_field_text fallback falhou em %s: %s", field_id, exc
        )
        return False


def _clear_range_rows(session: Any, row_count: int) -> None:
    """Limpa linhas de intervalo na tela SAP para evitar residuos de execucoes anteriores."""
    for row in range(max(0, int(row_count))):
        low_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-ILOW_I[1,{row}]"
        )
        high_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-IHIGH_I[2,{row}]"
        )
        low_ok = _try_set_field_text(session, low_id, "")
        high_ok = _try_set_field_text(session, high_id, "")

        # Quando a linha nao e editavel/visivel, interrompe a limpeza sem falhar.
        if not low_ok and not high_ok:
            break


def _detect_editable_interval_rows(session: Any, max_rows: int = SAP_INTERVAL_VISIBLE_ROWS) -> int:
    """Detecta quantas linhas de intervalo estao editaveis na grade SAP atual."""
    editable = 0
    for row in range(max(1, int(max_rows))):
        low_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-ILOW_I[1,{row}]"
        )
        high_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-IHIGH_I[2,{row}]"
        )

        try:
            low_ctrl = session.findById(low_id)
            high_ctrl = session.findById(high_id)
        except pywintypes.com_error:
            break

        low_current = str(getattr(low_ctrl, "text", "") or "")
        high_current = str(getattr(high_ctrl, "text", "") or "")
        low_ok = _try_set_field_text(session, low_id, low_current)
        high_ok = _try_set_field_text(session, high_id, high_current)
        if low_ok and high_ok:
            editable += 1
        else:
            break
    return editable


def _fill_ranges_and_run(session: Any, ranges: list[tuple[str, str]], editable_rows: int) -> None:
    """Preenche ranges na tela SAP e executa a consulta."""
    if len(ranges) > editable_rows:
        raise ValueError(
            f"Batch com {len(ranges)} ranges excede limite editavel da grade SAP ({editable_rows})."
        )

    _clear_range_rows(session, editable_rows)
    for row, (low, high) in enumerate(ranges):
        low_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-ILOW_I[1,{row}]"
        )
        high_id = (
            f"wnd[2]/usr/tabsTAB_STRIP/tabpINTL/ssubSCREEN_HEADER:SAPLALDB:3020/"
            f"tblSAPLALDBINTERVAL/txtRSCSEL_255-IHIGH_I[2,{row}]"
        )

        if not _try_set_field_text(session, low_id, low):
            raise RuntimeError(f"Falha ao preencher LOW do range na linha {row} (id SAP: {low_id})")
        if not _try_set_field_text(session, high_id, high):
            raise RuntimeError(f"Falha ao preencher HIGH do range na linha {row} (id SAP: {high_id})")

    session.findById("wnd[2]/tbar[0]/btn[8]").press()
    session.findById(
        "wnd[1]/usr/tabsG_SELONETABSTRIP/tabpTAB002/ssubSUBSCR_PRESEL:SAPLSDH4:0220/chkG_SELPOP_STATE-BUTTON"
    ).selected = True
    session.findById("wnd[1]/tbar[0]/btn[0]").press()
    time.sleep(0.6)


def _set_sap_txt_codepage(session: Any, codepage: str = SAP_TXT_CPCODEPAGE) -> bool:
    """Define o code page da exportacao TXT no SAP, priorizando CPCODEPAGE=4110 (UTF-8)."""
    candidate_ids = [
        "wnd[2]/usr/ctxtDY_FILE_ENCODING",
        "wnd[2]/usr/ctxtCPCODEPAGE",
        "wnd[3]/usr/ctxtCPCODEPAGE",
        "wnd[3]/usr/txtCPCODEPAGE",
    ]
    for field_id in candidate_ids:
        if _try_set_field_text(session, field_id, codepage):
            return True
    return False


def _to_nullable_int32(series: pd.Series) -> pd.Series:
    """Converte serie textual para Int32 anulavel descartando valores fora de faixa."""
    int32_min = -(2**31)
    int32_max = (2**31) - 1

    def _parse(value: Any) -> Any:
        """Interpreta a rotina principal da funcao."""
        text = "" if pd.isna(value) else str(value).strip()
        if text == "":
            return pd.NA
        if not re.fullmatch(r"[-+]?\d+", text):
            return pd.NA
        try:
            num = int(text)
        except Exception:
            return pd.NA
        if num < int32_min or num > int32_max:
            return pd.NA
        return num

    return series.map(_parse).astype("Int32")


def _export_result_to_txt(session: Any, output_txt: Path) -> bool:
    """Exporta o resultado da consulta SAP para arquivo TXT tabulado.

    Returns:
        True se a exportacao foi realizada com sucesso.
        False se a consulta nao retornou registros (tecla de exportacao desabilitada).

    Raises:
        pywintypes.com_error: Para erros COM que nao sejam resultado vazio.
    """
    output_txt.parent.mkdir(parents=True, exist_ok=True)

    try:
        session.findById("wnd[1]").sendVKey(14)
    except pywintypes.com_error as exc:
        # SCODE 617 com mensagem 'virtual key is not enabled' indica resultado vazio
        if len(exc.args) >= 3 and isinstance(exc.args[2], tuple) and exc.args[2][0] == 617:
            print("SAP: nenhum registro retornado para este batch (resultado vazio). Ignorando.")
            return False
        raise
    session.findById(
        "wnd[2]/usr/subSUBSCREEN_STEPLOOP:SAPLSPO5:0150/sub:SAPLSPO5:0150/radSPOPLI-SELFLAG[1,0]"
    ).select()
    session.findById("wnd[2]/tbar[0]/btn[0]").press()
    session.findById("wnd[2]/usr/ctxtDY_PATH").text = str(output_txt.parent)
    session.findById("wnd[2]/usr/ctxtDY_FILENAME").text = output_txt.name

    if not _set_sap_txt_codepage(session, SAP_TXT_CPCODEPAGE):
        print(
            "Aviso: nao foi possivel setar explicitamente CPCODEPAGE=4110; "
            "seguindo com codepage padrao da sessao SAP."
        )

    session.findById("wnd[2]/tbar[0]/btn[0]").press()
    time.sleep(0.8)

    session.findById("wnd[1]/tbar[0]/btn[12]").press()
    return True


def _read_sap_bp_txt(path: Path) -> pd.DataFrame:
    """LÃª TXT exportado do SAP BP e retorna DataFrame tipado com colunas relevantes."""
    cols = ["nome", "nome2", "termo", "cpf_cnpj", "ctpn", "destino"]
    encodings_to_try = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16"]
    last_exc: Exception | None = None
    raw_df: pd.DataFrame | None = None
    for enc in encodings_to_try:
        try:
            raw_df = pd.read_csv(
                path,
                sep="\t",
                skiprows=3,
                header=None,
                dtype=str,
                engine="python",
                on_bad_lines="skip",
                encoding=enc,
            )
            break
        except UnicodeDecodeError as exc:
            last_exc = exc

    if raw_df is None:
        raise RuntimeError(
            f"Falha ao ler TXT SAP {path.name} com encodings suportados: {encodings_to_try}"
        ) from last_exc

    # Remove colunas totalmente vazias e corrige deslocamento comum por tab inicial.
    raw_df = raw_df.dropna(axis=1, how="all").copy()
    if raw_df.shape[1] < 6:
        raise RuntimeError(
            f"Layout invalido no TXT SAP {path.name}: esperado >=6 colunas, obtido {raw_df.shape[1]}"
        )

    # Em alguns layouts SAP existe uma coluna inicial vazia; usa as 6 ultimas colunas uteis.
    if raw_df.shape[1] > 6:
        raw_df = raw_df.iloc[:, -6:].copy()

    df = raw_df.copy()
    df.columns = cols

    # remove possivel linha de cabecalho residual dentro do corpo
    mask_header = (
        df["destino"].astype("string").str.lower().str.contains(r"destino|\bpn\b", na=False)
        | df["ctpn"].astype("string").str.lower().str.contains("ctpn", na=False)
    )
    df = df[~mask_header].copy()

    for col in ["nome", "nome2", "cpf_cnpj", "destino"]:
        df[col] = df[col].astype("string").fillna("").str.strip()

    df["termo"] = df["termo"].astype("string").fillna("").str.strip().astype("category")
    df["ctpn"] = _to_nullable_int32(df["ctpn"])
    df["destino"] = df["destino"].map(_canonical_destino).astype("string").str.strip()
    df = df[df["destino"] != ""].drop_duplicates(subset=["destino"], keep="first").reset_index(drop=True)
    df["destino"] = df["destino"].astype("category")
    return df


def _merge_bp_updates(base_df: pd.DataFrame, sap_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Aplica preenchimento em nome/termo/cpf_cnpj para destinos pendentes da base BP."""
    out = base_df.copy()
    out["destino_str"] = out["destino"].astype("string")
    out["nome"] = out["nome"].astype("string")
    out["termo"] = out["termo"].astype("string")
    out["cpf_cnpj"] = out["cpf_cnpj"].astype("string")

    sap_idx = sap_df.copy()
    sap_idx["destino_str"] = sap_idx["destino"].astype("string")
    sap_idx = sap_idx.set_index("destino_str")

    updated_rows = 0
    for col in ["nome", "termo", "cpf_cnpj"]:
        missing_before = _missing_mask(out[col])
        mapped = out.loc[missing_before, "destino_str"].map(sap_idx[col])
        fill_mask = mapped.notna() & mapped.astype("string").str.strip().ne("")
        if fill_mask.any():
            idx_to_fill = mapped.index[fill_mask]
            out.loc[idx_to_fill, col] = mapped.loc[idx_to_fill].astype("string")
            updated_rows += int(len(idx_to_fill))

    out = out.drop(columns=["destino_str"])
    out = _ensure_bp_columns(out)
    return out, updated_rows


def update_bp_from_sap(
    max_distance: int = SAP_MAX_INTERVAL_DISTANCE,
    batch_size: int = SAP_BATCH_SIZE,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Atualiza base_bp.parquet com dados do SAP para destinos com campos faltantes."""
    active_logger: logging.Logger = logger if logger is not None else get_general_logger(__file__)

    stage_start = datetime.now()
    if not BASE_BP_PATH.exists():
        raise FileNotFoundError(f"Parquet base BP nao encontrado: {BASE_BP_PATH}")

    base_df = pq.read_table(BASE_BP_PATH).to_pandas()
    if "destino" not in base_df.columns:
        raise KeyError("A coluna 'destino' e obrigatoria em base_bp.parquet")

    base_df = _ensure_bp_columns(base_df)

    missing_mask = _missing_mask(base_df["nome"]) | _missing_mask(base_df["termo"]) | _missing_mask(base_df["cpf_cnpj"])
    pending = base_df.loc[missing_mask, "destino"].astype("string").drop_duplicates().sort_values().reset_index(drop=True)
    pending_count = int(len(pending))
    pending_set = set(pending.astype(str).tolist())
    stage_end = datetime.now()
    log_execution_event(
        active_logger,
        executed_file=__file__,
        process_step="1/4 - updatesap carregar base e mapear pendencias",
        start_time=stage_start,
        end_time=stage_end,
        result=f"base_linhas={len(base_df)}; pendencias={pending_count}",
    )

    if pending_count == 0:
        print("Nenhum destino pendente para atualizar em nome/termo/cpf_cnpj.")
        return 0, 0

    stage_start = datetime.now()
    ranges = _build_optimal_ranges(pending, max_distance=max_distance)

    if pending_count > SAP_MISSING_BATCH_TRIGGER:
        print(
            f"Pendencias acima de {SAP_MISSING_BATCH_TRIGGER:,} destinos; processamento em batches SAP sera aplicado."
        )

    session = _connect_sap_session()
    _open_bp_selection(session)
    editable_rows = _detect_editable_interval_rows(session, SAP_INTERVAL_VISIBLE_ROWS)
    if editable_rows <= 0:
        raise RuntimeError("Nao foi possivel detectar linhas editaveis na grade de intervalos SAP.")

    effective_batch_size = min(max(1, int(batch_size)), editable_rows)
    if effective_batch_size != int(batch_size):
        print(f"batch_size ajustado para {effective_batch_size} (linhas editaveis detectadas no SAP).")

    all_batches = _chunked(ranges, effective_batch_size)
    stage_end = datetime.now()
    log_execution_event(
        active_logger,
        executed_file=__file__,
        process_step="2/4 - updatesap preparar sessao e batches",
        start_time=stage_start,
        end_time=stage_end,
        result=(
            f"ranges={len(ranges)}; batches={len(all_batches)}; "
            f"linhas_editaveis={editable_rows}; batch_size_efetivo={effective_batch_size}"
        ),
    )

    sap_frames: list[pd.DataFrame] = []
    cumulative_found: set[str] = set()
    generated_txt_files: list[Path] = []

    try:
        with tqdm(total=len(all_batches), desc="Atualizacao BP SAP", unit="batch") as pbar:
            for idx, batch in enumerate(all_batches, start=1):
                batch_start = datetime.now()
                if idx > 1:
                    _open_bp_selection(session)
                _fill_ranges_and_run(session, batch, editable_rows)
                txt_out = PROCESSED_DIR / f"sap_bp_update_batch_{idx:03d}.txt"
                has_records = _export_result_to_txt(session, txt_out)
                if not has_records:
                    pbar.set_postfix_str("batch vazio")
                    pbar.update(1)
                    continue
                generated_txt_files.append(txt_out)
                parsed = _read_sap_bp_txt(txt_out)
                sap_frames.append(parsed)

                found_now = set(parsed["destino"].astype("string").astype(str).tolist())
                cumulative_found.update(found_now.intersection(pending_set))
                progress_done = len(cumulative_found)

                print(f"Batch {idx}/{len(all_batches)} concluido: {len(parsed):,} registros lidos de {txt_out.name}")
                print(f"Progresso de atualizacao: {progress_done}/{pending_count} destinos")

                batch_end = datetime.now()
                log_execution_event(
                    active_logger,
                    executed_file=__file__,
                    process_step=f"3/4 - updatesap batch {idx}/{len(all_batches)}",
                    start_time=batch_start,
                    end_time=batch_end,
                    result=(
                        f"ranges_no_batch={len(batch)}; registros_lidos={len(parsed)}; "
                        f"progresso={progress_done}/{pending_count}; arquivo={txt_out.name}"
                    ),
                )
                pbar.set_postfix_str(f"progresso={progress_done}/{pending_count}")
                pbar.update(1)

        if not sap_frames:
            print("Nenhum dado retornado pelo SAP para atualizacao.")
            return pending_count, 0

        sap_df = pd.concat(sap_frames, ignore_index=True)
        sap_df = sap_df.drop_duplicates(subset=["destino"], keep="first")

        stage_start = datetime.now()
        merged, updated_rows = _merge_bp_updates(base_df, sap_df)
        _save_base_bp(merged, BASE_BP_PATH)

        pending_after_mask = (
            _missing_mask(merged["nome"]) | _missing_mask(merged["termo"]) | _missing_mask(merged["cpf_cnpj"])
        )
        pending_after = set(merged.loc[pending_after_mask, "destino"].astype("string").astype(str).tolist())
        updated_destinos = int(len(pending_set - pending_after))
        stage_end = datetime.now()
        log_execution_event(
            active_logger,
            executed_file=__file__,
            process_step="4/4 - updatesap consolidar merge e salvar parquet",
            start_time=stage_start,
            end_time=stage_end,
            result=(
                f"destinos_retorno_sap={len(sap_df)}; destinos_atualizados={updated_destinos}; "
                f"preenchimentos={updated_rows}; parquet={BASE_BP_PATH.name}"
            ),
        )

        print(f"Atualizacao concluida. Destinos pendentes analisados: {pending_count:,}")
        print(f"Progresso final de atualizacao: {updated_destinos}/{pending_count} destinos")
        print(f"Preenchimentos aplicados (nome/termo/cpf_cnpj): {updated_rows:,}")
        return pending_count, updated_destinos
    finally:
        removed = 0
        for txt_file in generated_txt_files:
            try:
                if txt_file.exists():
                    txt_file.unlink()
                    removed += 1
            except OSError as exc:
                active_logger.warning("Falha ao remover TXT de batch %s: %s", txt_file.name, exc)
                continue
        if removed > 0:
            print(f"Arquivos TXT de batch removidos ao final: {removed}")


def _resolve_source_path() -> Path:
    """Resolve caminho da base consolidada de pagamentos (base_pagamentos_raw.parquet)."""
    if not RAW_PAYMENTS_PATH.exists():
        raise FileNotFoundError(f"Base consolidada nao encontrada: {RAW_PAYMENTS_PATH}")
    return RAW_PAYMENTS_PATH


def _canonical_destino(value: Any) -> str:
    """Normaliza destino removendo .0 de numeros e trim de espacos."""
    if pd.isna(value):
        return ""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def build_base_bp_from_parquet(source_path: Path | None = None) -> tuple[Path, int]:
    """Le parquet SAP consolidado e atualiza base_bp.parquet de forma incremental.

    Regras:
    - Fonte: input/base_pagamentos_raw.parquet
    - Coluna obrigatoria: destino
    - Remove nulos/vazios e normaliza representacao textual
    - Unicidade final por destino
    - Nao sobrescreve cadastros existentes: adiciona somente destinos novos
    """
    src = _resolve_source_path() if source_path is None else Path(source_path)
    table = pq.read_table(src, columns=["destino"])
    df = table.to_pandas()

    if "destino" not in df.columns:
        raise KeyError("Coluna obrigatoria ausente no parquet de entrada: destino")

    incoming = pd.DataFrame({"destino": df["destino"].map(_canonical_destino)})
    incoming = incoming[incoming["destino"].str.strip() != ""].drop_duplicates().sort_values("destino").reset_index(drop=True)

    if BASE_BP_PATH.exists():
        existing = pq.read_table(BASE_BP_PATH).to_pandas()
        if "destino" not in existing.columns:
            raise KeyError("A coluna 'destino' e obrigatoria em base_bp.parquet")
        existing = _ensure_bp_columns(existing)
    else:
        existing = pd.DataFrame(columns=["destino", "nome", "termo", "cpf_cnpj"])
        existing = _ensure_bp_columns(existing)

    existing_destinos = set(existing["destino"].astype("string").astype(str).tolist())
    novos_destinos = incoming[~incoming["destino"].isin(existing_destinos)].copy()

    novos_destinos["nome"] = pd.Series([""] * len(novos_destinos), dtype="string")
    novos_destinos["termo"] = pd.Series([""] * len(novos_destinos), dtype="string")
    novos_destinos["cpf_cnpj"] = pd.Series([""] * len(novos_destinos), dtype="string")

    out = pd.concat([existing, novos_destinos], ignore_index=True)
    out = out.drop_duplicates(subset=["destino"], keep="first").sort_values("destino").reset_index(drop=True)
    out = _ensure_bp_columns(out)

    out_path = BASE_BP_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tqdm(total=1, desc="Gerando base_bp", unit="etapa") as pbar:
        _save_base_bp(out, out_path)
        pbar.update(1)

    rows_written = int(len(out))
    print(
        f"Concluido: {rows_written:,} destinos unicos em {out_path} "
        f"(novos adicionados: {len(novos_destinos):,})"
    )
    return out_path, rows_written


if __name__ == "__main__":
    main()

