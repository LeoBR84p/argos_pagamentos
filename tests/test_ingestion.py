"""Testes unitarios de src/ingestion.py (ETL SAP FBL1N) sem SAP GUI nem I/O fora de diretorios temporarios.

win32com e substituido por modulo fake em sys.modules antes do import (o pacote so existe no Windows);
as chamadas ao SAP sao feitas contra MagicMock e time.sleep e anulado.
"""
import hashlib
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _install_fake_win32com() -> None:
    """Registra win32com/win32com.client falsos (GetObject) quando pywin32 nao esta instalado."""
    if "win32com.client" in sys.modules:
        return
    client = types.ModuleType("win32com.client")
    setattr(client, "GetObject", MagicMock(name="GetObject"))
    pkg = types.ModuleType("win32com")
    setattr(pkg, "client", client)
    sys.modules.setdefault("win32com", pkg)
    sys.modules.setdefault("win32com.client", client)


_install_fake_win32com()

import ingestion  # noqa: E402


def _sap_raw_frame(n: int = 2) -> pd.DataFrame:
    """DataFrame no layout exportado pelo SAP (cabecalhos em portugues de COL_MAP), todo em texto."""
    rows = []
    for i in range(n):
        row = {col: f"v{i}" for col in ingestion.COL_MAP}
        row.update(
            {
                "Empr": " bnde ",
                "Nº doc.": f" 10{i} ",
                "Ti": "kz",
                "Data lçto.": "05.03.2024",
                "Mont.em MI": "1.234,50-" if i % 2 == 0 else "10,00",
                "Fornecedor": f"{5000 + i}",
                "DocCompens": f"20{i}",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, dtype=str)


def _spool_line(values: list[str]) -> str:
    """Linha de spool textual SAP: '|' + campos separados por '|' + '|' (23 segmentos com 21 campos)."""
    return "|" + "|".join(values) + "|\n"


def _normalized_table(n: int = 2, start_id: int = 1) -> pa.Table:
    """Tabela Arrow no schema final de ingestao (_OUTPUT_SCHEMA)."""
    df = ingestion._normalize_and_type_df(_sap_raw_frame(n), "teste", start_id=start_id)
    return pa.Table.from_pandas(df, schema=ingestion._OUTPUT_SCHEMA, preserve_index=False)


class TestParsingHelpers(unittest.TestCase):
    def test_parse_mont_mi_and_natureza(self):
        """Formato BR com sinal a direita: '-' vira natureza=1 e o valor fica sem sinal."""
        mont, nat = ingestion._parse_mont_mi_and_natureza(pd.Series(["1.234,50-", "10,00", None, "abc"]))
        self.assertAlmostEqual(mont.iloc[0], 1234.5)
        self.assertAlmostEqual(mont.iloc[1], 10.0)
        self.assertTrue(pd.isna(mont.iloc[2]))
        self.assertTrue(pd.isna(mont.iloc[3]))
        self.assertEqual(nat.tolist(), [1, 0, 0, 0])
        self.assertEqual(list(nat.cat.categories), [0, 1])

    @staticmethod
    def _hash_frame(n: int = 1, **overrides: object) -> pd.DataFrame:
        """DataFrame minimo com as colunas da chave de record_hash (partida base repetida n vezes)."""
        base = {
            "emp": ["BNDE"] * n,
            "no_doc": ["100"] * n,
            "data_lancto": pd.to_datetime(["2024-03-05"] * n),
            "doc_comp": ["200"] * n,
            "destino": ["5000"] * n,
            "no_conta": ["2110"] * n,
            "mont_mi": [100.0] * n,
            "natureza": pd.Categorical([1] * n, categories=[0, 1]),
            "txt_atribuicao": ["ATR"] * n,
        }
        base.update(overrides)
        return pd.DataFrame(base)

    def test_build_record_hash_is_deterministic_and_uses_year(self):
        """Mesmo ano -> mesmo hash; ano diferente -> hash diferente; 64 hex; nome record_hash."""
        df = self._hash_frame(3, data_lancto=pd.to_datetime(["2024-01-01", "2024-12-31", "2025-01-01"]))
        h = ingestion._build_record_hash(df)
        self.assertEqual(h.iloc[0], h.iloc[1])
        self.assertNotEqual(h.iloc[0], h.iloc[2])
        self.assertEqual(len(h.iloc[0]), 64)
        self.assertEqual(h.name, "record_hash")

    def test_build_record_hash_matches_documented_key(self):
        """Hash = SHA-256 de emp|no_doc|ano|doc_comp|destino|no_conta|mont_mi(2 casas)|natureza|txt_atribuicao."""
        h = ingestion._build_record_hash(self._hash_frame(1))
        expected = hashlib.sha256("BNDE|100|2024|200|5000|2110|100.00|1|ATR".encode("utf-8")).hexdigest()
        self.assertEqual(h.iloc[0], expected)

    def test_build_record_hash_distinguishes_partidas_of_same_document(self):
        """Partidas do mesmo documento que diferem em destino/no_conta/mont_mi/natureza/txt_atribuicao nao colidem."""
        variants = {
            "destino": ["5000", "5001"],
            "no_conta": ["2110", "2111"],
            "mont_mi": [100.0, 100.01],
            "natureza": pd.Categorical([1, 0], categories=[0, 1]),
            "txt_atribuicao": ["ATR", "OUTRA"],
        }
        for col, values in variants.items():
            with self.subTest(coluna=col):
                h = ingestion._build_record_hash(self._hash_frame(2, **{col: values}))
                self.assertNotEqual(h.iloc[0], h.iloc[1])

    def test_build_record_hash_is_stable_across_representations(self):
        """Strip, nulo = '', mont_mi arredondado a 2 casas e natureza int/categoria geram o mesmo hash."""
        reference = self._hash_frame(1)
        variant = self._hash_frame(
            1,
            emp=[" BNDE "],
            destino=pd.Categorical(["5000 "]),
            mont_mi=[100.00001],
            natureza=pd.Series([1], dtype="int8"),
            data_lancto=pd.Series([datetime(2024, 3, 5).date()], dtype="object"),
        )
        self.assertEqual(
            ingestion._build_record_hash(reference).iloc[0], ingestion._build_record_hash(variant).iloc[0]
        )
        nulls = self._hash_frame(1, doc_comp=[None], txt_atribuicao=[pd.NA], mont_mi=[float("nan")])
        nulls["natureza"] = pd.Series([pd.NA], dtype="Int64")
        nulls["data_lancto"] = pd.Series([pd.NaT])
        expected = hashlib.sha256("BNDE|100|||5000|2110|||".encode("utf-8"))
        self.assertEqual(ingestion._build_record_hash(nulls).iloc[0], expected.hexdigest())

    def test_normalize_and_type_df(self):
        """Renomeia, faz upper/strip nas categorias, converte datas e cria id sequencial a partir de start_id."""
        raw = _sap_raw_frame(2)
        raw["Unnamed: 0"] = "lixo"
        df = ingestion._normalize_and_type_df(raw, "teste", start_id=10)
        self.assertEqual(df.columns[:2].tolist(), ["id", "record_hash"])
        self.assertEqual(df["id"].tolist(), ["10", "11"])
        self.assertEqual(df["emp"].astype(str).tolist(), ["BNDE", "BNDE"])
        self.assertEqual(df["tipo_doc"].astype(str).tolist(), ["KZ", "KZ"])
        self.assertEqual(df["no_doc"].tolist(), ["100", "101"])
        self.assertEqual(df["data_lancto"].iloc[0], pd.Timestamp("2024-03-05"))
        self.assertEqual(df["natureza"].astype(int).tolist(), [1, 0])
        self.assertNotIn("Unnamed: 0", df.columns)
        pa.Table.from_pandas(df, schema=ingestion._OUTPUT_SCHEMA, preserve_index=False)

    def test_normalize_and_type_df_missing_columns(self):
        """Colunas SAP ausentes levantam ValueError citando a origem."""
        raw = _sap_raw_frame(1).drop(columns=["Fornecedor"])
        with self.assertRaisesRegex(ValueError, "Fornecedor"):
            ingestion._normalize_and_type_df(raw, "XLSX X")


class TestReadSapExport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_is_xlsx_zip(self):
        """Assinatura PK\\x03\\x04 identifica xlsx; texto e arquivo ausente nao."""
        xlsx = self.tmp / "a.xlsx"
        xlsx.write_bytes(b"PK\x03\x04resto")
        txt = self.tmp / "b.xlsx"
        txt.write_text("|a|b|", encoding="utf-8")
        self.assertTrue(ingestion._is_xlsx_zip(xlsx))
        self.assertFalse(ingestion._is_xlsx_zip(txt))
        self.assertFalse(ingestion._is_xlsx_zip(self.tmp / "nao_existe.xlsx"))

    def test_read_sap_text_spool_parses_and_tracks_skipped(self):
        """Spool: cabecalho/separador/segmentos errados sao ignorados e gravados em *_skipped.xlsx."""
        header = _spool_line(list(ingestion.COL_MAP.keys()))
        data = _spool_line([f"x{i}" for i in range(21)])
        bad = "|a|b|c|\n"
        sep = "|----|----|\n"
        path = self.tmp / "spool.xlsx"
        path.write_text("titulo\n" + header + sep + data + bad + data, encoding="utf-8")
        df, stats = ingestion._read_sap_text_spool(path)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.columns.tolist(), list(ingestion.COL_MAP.keys()))
        self.assertEqual(stats["pipe_lines_total"], 5)
        self.assertEqual(stats["rows_ignored"], 3)
        self.assertEqual(stats["rows_header_or_separator"], 2)
        self.assertEqual(stats["rows_segment_mismatch"], 1)
        self.assertEqual(stats["sample_segment_mismatch_line_numbers"], [5])
        self.assertTrue(Path(str(stats["skipped_rows_file"])).exists())

    def test_read_sap_text_spool_without_data_raises(self):
        """Sem nenhuma linha de dados valida levanta ValueError."""
        path = self.tmp / "vazio.txt"
        path.write_text("sem pipes\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ingestion._read_sap_text_spool(path)

    def test_read_sap_text_spool_clean_file_has_no_skipped_file(self):
        """Sem linhas ignoradas nao grava arquivo *_skipped."""
        path = self.tmp / "limpo.txt"
        path.write_text(_spool_line([f"x{i}" for i in range(21)]), encoding="utf-8")
        _df, stats = ingestion._read_sap_text_spool(path)
        self.assertEqual(stats["skipped_rows_file"], "")
        self.assertFalse((self.tmp / "limpo_skipped.xlsx").exists())

    def test_read_sap_export_xlsx_branch(self):
        """xlsx real e lido por pd.read_excel (openpyxl) com estatisticas de source_type=xlsx."""
        path = self.tmp / "a.xlsx"
        path.write_bytes(b"PK\x03\x04")
        frame = _sap_raw_frame(3)
        with patch.object(ingestion.pd, "read_excel", return_value=frame) as read_mock:
            df, stats = ingestion._read_sap_export(path)
        self.assertEqual(read_mock.call_args.kwargs["engine"], "openpyxl")
        self.assertEqual(stats["source_type"], "xlsx")
        self.assertEqual(stats["rows_parsed"], 3)
        self.assertIs(df, frame)

    def test_read_sap_export_xlsx_falls_back_without_engine(self):
        """Falha do openpyxl e registrada em WARNING e a leitura e refeita sem engine."""
        path = self.tmp / "a.xlsx"
        path.write_bytes(b"PK\x03\x04")
        frame = _sap_raw_frame(1)
        with patch.object(ingestion.pd, "read_excel", side_effect=[ValueError("x"), frame]) as read_mock:
            with self.assertLogs("ingestion", level="WARNING"):
                df, _stats = ingestion._read_sap_export(path)
        self.assertEqual(read_mock.call_count, 2)
        self.assertIs(df, frame)

    def test_read_sap_export_text_branch(self):
        """Arquivo sem assinatura ZIP segue para o leitor de spool textual."""
        path = self.tmp / "a.xlsx"
        path.write_text(_spool_line([f"x{i}" for i in range(21)]), encoding="utf-8")
        _df, stats = ingestion._read_sap_export(path)
        self.assertEqual(stats["source_type"], "text_spool")


class TestSapSteps(unittest.TestCase):
    def setUp(self):
        self.logger = MagicMock()
        self.pbar = MagicMock()
        self.session = MagicMock()
        patcher_sleep = patch.object(ingestion.time, "sleep")
        patcher_log = patch.object(ingestion, "log_pipeline_step")
        self.sleep_mock = patcher_sleep.start()
        self.log_mock = patcher_log.start()
        self.addCleanup(patcher_sleep.stop)
        self.addCleanup(patcher_log.stop)

    def test_sap_connect_success(self):
        """Sessao = Children(0).Children(0) do scripting engine; etapa 1 registrada."""
        gui = MagicMock()
        with patch.object(ingestion.win32com.client, "GetObject", return_value=gui):
            session = ingestion._sap_connect(self.logger, self.pbar)
        self.assertIs(session, gui.GetScriptingEngine.Children(0).Children(0))
        self.assertEqual(self.log_mock.call_args.kwargs["step_idx"], 1)
        self.assertEqual(self.log_mock.call_args.kwargs["result"], "sessão conectada")
        self.pbar.update.assert_called_once_with(1)

    def test_sap_connect_failure_raises_runtime_error(self):
        """Erro de COM/SAP vira RuntimeError e a etapa e registrada com ERRO."""
        with patch.object(ingestion.win32com.client, "GetObject", side_effect=OSError("sem sap")):
            with self.assertRaisesRegex(RuntimeError, "Falha ao conectar"):
                ingestion._sap_connect(self.logger, self.pbar)
        self.assertIn("ERRO", self.log_mock.call_args.kwargs["result"])
        self.pbar.update.assert_not_called()

    def test_sap_navigation_steps(self):
        """Abrir FBL1N, variante, filtros, executar e exportar registram etapas 2..6 em ordem."""
        ingestion._sap_open_fbl1n(self.session, self.logger, self.pbar)
        ingestion._sap_load_variant(self.session, self.logger, self.pbar)
        ingestion._sap_fill_filters(self.session, "01.05.2026", "31.05.2026", self.logger, self.pbar)
        ingestion._sap_execute_report(self.session, self.logger, self.pbar)
        ingestion._sap_export_xlsx(self.session, Path("/tmp/x/arq.xlsx"), self.logger, self.pbar)
        steps = [c.kwargs["step_idx"] for c in self.log_mock.call_args_list]
        self.assertEqual(steps, [2, 3, 4, 5, 6])
        self.assertEqual(self.pbar.update.call_count, 5)
        self.session.findById.assert_any_call("wnd[0]/tbar[0]/okcd")
        self.session.findById.assert_any_call("wnd[1]/usr/ctxtDY_FILENAME")
        self.assertIn("variante=", self.log_mock.call_args_list[1].kwargs["result"])

    def test_sap_convert_to_parquet_writes_zstd_and_reports_stats(self):
        """Converte export em parquet no schema final e alerta linhas ignoradas/segmentos errados."""
        stats = {
            "source_type": "text_spool",
            "pipe_lines_total": 5,
            "rows_ignored": 2,
            "rows_segment_mismatch": 1,
            "sample_segment_mismatch_line_numbers": [4],
            "sample_ignored_line_numbers": [1, 4],
            "skipped_rows_file": "x_skipped.xlsx",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "out.parquet"
            with (
                patch.object(ingestion, "_read_sap_export", return_value=(_sap_raw_frame(2), stats)),
                patch.object(ingestion.tqdm, "write") as write_mock,
            ):
                table = ingestion._sap_convert_to_parquet(Path("x.xlsx"), out, self.logger, self.pbar)
            self.assertEqual(table.num_rows, 2)
            self.assertEqual(pq.read_table(out).schema.names, ingestion._OUTPUT_SCHEMA.names)
        messages = " ".join(str(c.args[0]) for c in write_mock.call_args_list)
        self.assertIn("ALERTA", messages)
        self.assertIn("x_skipped.xlsx", messages)
        self.assertEqual(self.log_mock.call_args.kwargs["step_idx"], 7)


class TestMergeIntoBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name) / "base_pagamentos_raw.parquet"
        patcher = patch.object(ingestion, "RAW_PAYMENTS_PATH", self.base)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def test_creates_base_when_missing(self):
        """Sem base existente grava a tabela inteira (escrita atomica, sem .tmp residual)."""
        added, updated = ingestion._merge_into_base(_normalized_table(2), overwrite=False)
        self.assertEqual((added, updated), (2, 0))
        self.assertEqual(pq.read_table(self.base).num_rows, 2)
        self.assertFalse(self.base.with_suffix(".tmp.parquet").exists())

    def test_insert_only_new_hashes(self):
        """Sem overwrite so insere hashes novos; nada novo retorna (0, 0) sem regravar."""
        ingestion._merge_into_base(_normalized_table(2), overwrite=False)
        self.assertEqual(ingestion._merge_into_base(_normalized_table(2), overwrite=False), (0, 0))
        added, updated = ingestion._merge_into_base(_normalized_table(3), overwrite=False)
        self.assertEqual((added, updated), (1, 0))
        self.assertEqual(pq.read_table(self.base).num_rows, 3)

    def test_overwrite_upserts_by_hash_preserving_ids(self):
        """Com overwrite, hashes coincidentes sao substituidos mantendo o id da base; novos seguem max(id)+1."""
        ingestion._merge_into_base(_normalized_table(2), overwrite=False)
        before = dict(zip(*pq.read_table(self.base).select(["record_hash", "id"]).to_pydict().values()))
        added, updated = ingestion._merge_into_base(_normalized_table(3, start_id=50), overwrite=True)
        self.assertEqual((added, updated), (1, 2))
        after = pq.read_table(self.base).to_pandas()
        self.assertEqual(sorted(after["id"].tolist()), ["1", "2", "3"])
        for record_hash, old_id in before.items():
            self.assertEqual(after.loc[after["record_hash"] == record_hash, "id"].tolist(), [old_id])

    def test_insert_only_continues_ids_after_max(self):
        """Extracao nova com ids reiniciados em 1 recebe ids a partir de max(id)+1 da base (sem colisao)."""
        ingestion._merge_into_base(_normalized_table(2), overwrite=False)
        ingestion._merge_into_base(_normalized_table(4, start_id=1), overwrite=False)
        ids = pq.read_table(self.base).column("id").to_pylist()
        self.assertEqual(ids, ["1", "2", "3", "4"])

    def test_creates_base_reassigns_ids_from_one(self):
        """Base inexistente: ids provisorios da tabela sao substituidos por 1..n."""
        ingestion._merge_into_base(_normalized_table(2, start_id=70), overwrite=False)
        self.assertEqual(pq.read_table(self.base).column("id").to_pylist(), ["1", "2"])

    def test_existing_base_without_record_hash_raises(self):
        """Base com metadata da versao atual mas sem record_hash levanta KeyError."""
        meta = {b"record_hash_version": str(ingestion.RECORD_HASH_VERSION).encode("ascii")}
        pq.write_table(pa.table({"id": ["1"]}).replace_schema_metadata(meta), self.base)
        with self.assertRaises(KeyError):
            ingestion._merge_into_base(_normalized_table(1), overwrite=False)

    def test_written_base_records_hash_version_metadata(self):
        """Criacao, insercao e upsert gravam record_hash_version na metadata e preservam a metadata pandas."""
        expected = str(ingestion.RECORD_HASH_VERSION).encode("ascii")
        ingestion._merge_into_base(_normalized_table(2), overwrite=False)
        self.assertEqual(pq.read_schema(self.base).metadata[b"record_hash_version"], expected)
        ingestion._merge_into_base(_normalized_table(3), overwrite=False)
        self.assertEqual(pq.read_schema(self.base).metadata[b"record_hash_version"], expected)
        ingestion._merge_into_base(_normalized_table(3), overwrite=True)
        metadata = pq.read_schema(self.base).metadata
        self.assertEqual(metadata[b"record_hash_version"], expected)
        self.assertIn(b"pandas", metadata)

    def test_base_without_version_metadata_raises_with_migration_instructions(self):
        """Base legada (sem metadata de versao ou com versao antiga) levanta ValueError e nao e alterada."""
        legacy = _normalized_table(2)
        for metadata in (None, {b"record_hash_version": b"1"}):
            with self.subTest(metadata=metadata):
                pq.write_table(legacy.replace_schema_metadata(metadata), self.base)
                with self.assertRaises(ValueError) as ctx:
                    ingestion._merge_into_base(_normalized_table(3), overwrite=True)
                message = str(ctx.exception)
                self.assertIn("base_pagamentos_raw.parquet", message)
                self.assertIn("python src/ingestion.py --import-parquet", message)
                self.assertIn("sap_fbl1n_*.parquet", message)
                self.assertEqual(pq.read_table(self.base).num_rows, 2)


class TestAssignStableIds(unittest.TestCase):
    def test_repeated_hash_pairs_by_occurrence(self):
        """Hash repetido: k-esima ocorrencia herda o k-esimo id da base; excedente recebe id novo."""
        existing = pa.table({"id": ["7", "3", "x"], "record_hash": ["h1", "h1", "h2"]})
        new = pa.table({"id": ["1", "2", "3", "4"], "record_hash": ["h1", "h2", "h1", "h1"]})
        out = ingestion._assign_stable_ids(new, existing)
        # "x" nao e numerico: h2 nao herda id; max numerico da base = 7
        self.assertEqual(out.column("id").to_pylist(), ["7", "8", "3", "9"])
        self.assertEqual(out.column("record_hash").to_pylist(), ["h1", "h2", "h1", "h1"])

    def test_without_base_starts_at_one(self):
        """Sem base, ids sao 1..n na ordem das linhas."""
        new = pa.table({"id": ["9", "9"], "record_hash": ["a", "b"]})
        self.assertEqual(ingestion._assign_stable_ids(new, None).column("id").to_pylist(), ["1", "2"])

    def test_missing_id_column_raises(self):
        """Tabela sem coluna id levanta KeyError."""
        with self.assertRaises(KeyError):
            ingestion._assign_stable_ids(pa.table({"record_hash": ["a"]}), None)


class TestInteractiveModes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        for name in ("ETL_PATH", "INPUT_DIR"):
            p = patch.object(ingestion, name, self.tmp)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(ingestion, "ensure_project_dirs")
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def test_select_file_by_index(self):
        """Repete a pergunta ate receber indice valido (texto e fora de faixa sao rejeitados)."""
        files = [Path("a.xlsx"), Path("b.xlsx")]
        with patch("builtins.input", side_effect=["x", "9", "2"]), patch("builtins.print"):
            self.assertEqual(ingestion._select_file_by_index(files, "arquivo"), Path("b.xlsx"))

    def test_select_file_by_index_empty_raises(self):
        """Lista vazia levanta FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            ingestion._select_file_by_index([], "arquivo")

    def test_fix_mode_returns_without_files(self):
        """Sem xlsx (ou sem parquet destino) o modo fix apenas avisa e retorna."""
        with patch("builtins.print") as print_mock:
            ingestion._run_fix_mode()
        self.assertIn("Nenhum arquivo .xlsx", print_mock.call_args.args[0])
        (self.tmp / "a.xlsx").write_bytes(b"x")
        with patch("builtins.print") as print_mock:
            ingestion._run_fix_mode()
        self.assertIn("Nenhum arquivo .parquet", print_mock.call_args.args[0])

    def _prepare_fix_files(self) -> tuple[Path, Path]:
        xlsx = self.tmp / "corrigido.xlsx"
        xlsx.write_bytes(b"x")
        dst = self.tmp / "destino.parquet"
        pq.write_table(_normalized_table(2), dst)
        return xlsx, dst

    def test_fix_mode_rejects_invalid_layout(self):
        """Layout com numero de colunas diferente de EXPECTED_PIPE_SEGMENTS e recusado."""
        xlsx, dst = self._prepare_fix_files()
        with (
            patch.object(ingestion, "_select_file_by_index", side_effect=[xlsx, dst]),
            patch.object(ingestion.pd, "read_excel", return_value=_sap_raw_frame(1)),
            patch("builtins.input") as input_mock,
            patch("builtins.print") as print_mock,
        ):
            ingestion._run_fix_mode()
        input_mock.assert_not_called()
        self.assertIn("layout invalido", print_mock.call_args.args[0])

    def _fix_frame(self) -> pd.DataFrame:
        raw = _sap_raw_frame(1)
        raw["Unnamed: 0"] = ""
        raw["Unnamed: 5"] = ""
        self.assertEqual(len(raw.columns), ingestion.EXPECTED_PIPE_SEGMENTS)
        return raw

    def test_fix_mode_cancel(self):
        """Resposta diferente de Y/y/vazio cancela sem alterar o parquet destino."""
        xlsx, dst = self._prepare_fix_files()
        with (
            patch.object(ingestion, "_select_file_by_index", side_effect=[xlsx, dst]),
            patch.object(ingestion.pd, "read_excel", return_value=self._fix_frame()),
            patch("builtins.input", return_value="n"),
            patch("builtins.print"),
        ):
            ingestion._run_fix_mode()
        self.assertEqual(pq.read_table(dst).num_rows, 2)

    def test_fix_mode_appends_with_next_id(self):
        """Append no parquet existente continua o id a partir do maior id atual."""
        xlsx, dst = self._prepare_fix_files()
        with (
            patch.object(ingestion, "_select_file_by_index", side_effect=[xlsx, dst]),
            patch.object(ingestion.pd, "read_excel", return_value=self._fix_frame()),
            patch("builtins.input", return_value=""),
            patch("builtins.print"),
        ):
            ingestion._run_fix_mode()
        ids = pq.read_table(dst).column("id").to_pylist()
        self.assertEqual(ids, ["1", "2", "3"])

    def test_fix_mode_creates_missing_destination(self):
        """Destino inexistente e criado com ids a partir de 1."""
        xlsx, dst = self._prepare_fix_files()
        # outro parquet mantem a lista de destinos nao vazia; o destino escolhido nao existe
        dst.rename(self.tmp / "outro.parquet")
        with (
            patch.object(ingestion, "_select_file_by_index", side_effect=[xlsx, dst]),
            patch.object(ingestion.pd, "read_excel", return_value=self._fix_frame()),
            patch("builtins.input", return_value="Y"),
            patch("builtins.print"),
        ):
            ingestion._run_fix_mode()
        self.assertEqual(pq.read_table(dst).column("id").to_pylist(), ["1"])

    def test_import_parquet_mode_without_files(self):
        """Sem sap_fbl1n_*.parquet no ETL_PATH apenas avisa."""
        with patch("builtins.print") as print_mock:
            ingestion._run_import_parquet_mode(overwrite=False)
        self.assertIn("Nenhum arquivo sap_fbl1n_", print_mock.call_args.args[0])

    def test_import_parquet_mode_cancel(self):
        """Resposta negativa cancela antes de consolidar."""
        src = self.tmp / "sap_fbl1n_2026.parquet"
        pq.write_table(_normalized_table(1), src)
        with (
            patch.object(ingestion, "_select_file_by_index", return_value=src),
            patch("builtins.input", return_value="n"),
            patch("builtins.print"),
            patch.object(ingestion, "_merge_into_base") as merge_mock,
        ):
            ingestion._run_import_parquet_mode(overwrite=True)
        merge_mock.assert_not_called()

    def test_import_parquet_mode_consolidates(self):
        """Parquet ja normalizado (com record_hash) e convertido para _OUTPUT_SCHEMA e consolidado."""
        src = self.tmp / "sap_fbl1n_2026.parquet"
        pq.write_table(_normalized_table(1), src)
        with (
            patch.object(ingestion, "_select_file_by_index", return_value=src),
            patch("builtins.input", return_value=""),
            patch("builtins.print"),
            patch.object(ingestion, "_merge_into_base", return_value=(1, 0)) as merge_mock,
        ):
            ingestion._run_import_parquet_mode(overwrite=False)
        merge_mock.assert_called_once()
        table, overwrite = merge_mock.call_args.args
        self.assertEqual(table.schema, ingestion._OUTPUT_SCHEMA)
        self.assertFalse(overwrite)

    def test_import_parquet_mode_recomputes_legacy_hash(self):
        """record_hash antigo (v1) presente no parquet e descartado e recalculado com a chave atual."""
        normalized = _normalized_table(2)
        expected_hashes = normalized.column("record_hash").to_pylist()
        hash_idx = normalized.schema.get_field_index("record_hash")
        legacy = normalized.set_column(hash_idx, "record_hash", pa.array(["v1", "v1"], type=pa.string()))
        src = self.tmp / "sap_fbl1n_2026.parquet"
        pq.write_table(legacy.drop_columns(["id"]), src)
        with (
            patch.object(ingestion, "_select_file_by_index", return_value=src),
            patch("builtins.input", return_value=""),
            patch("builtins.print"),
            patch.object(ingestion, "_merge_into_base", return_value=(2, 0)) as merge_mock,
        ):
            ingestion._run_import_parquet_mode(overwrite=False)
        table = merge_mock.call_args.args[0]
        self.assertEqual(table.schema, ingestion._OUTPUT_SCHEMA)
        self.assertEqual(table.column("record_hash").to_pylist(), expected_hashes)
        self.assertEqual(table.column("id").to_pylist(), ["1", "2"])

    def test_import_parquet_mode_creates_project_dirs(self):
        """Modo --import-parquet cria os mesmos diretorios do modo padrao (nao chama sem argumentos)."""
        with patch("builtins.print"):
            ingestion._run_import_parquet_mode(overwrite=False)
        ensure_mock = ingestion.ensure_project_dirs
        assert isinstance(ensure_mock, MagicMock)
        self.assertEqual(
            ensure_mock.call_args.args,
            (
                ingestion.MODEL_ARTIFACTS_DIR,
                ingestion.LOG_DIR,
                ingestion.INPUT_DIR,
                ingestion.PROCESSED_DIR,
                ingestion.OUTPUT_DIR,
                ingestion.ANALYZE_DIR,
                ingestion.TESTS_DIR,
            ),
        )

    def test_import_parquet_mode_raw_sap_layout(self):
        """Parquet no layout bruto SAP (sem record_hash) e normalizado e consolidado na base real."""
        src = self.tmp / "sap_fbl1n_2026.parquet"
        pq.write_table(pa.Table.from_pandas(_sap_raw_frame(2), preserve_index=False), src)
        base = self.tmp / "base_pagamentos_raw.parquet"
        with (
            patch.object(ingestion, "RAW_PAYMENTS_PATH", base),
            patch.object(ingestion, "_select_file_by_index", return_value=src),
            patch("builtins.input", return_value="y"),
            patch("builtins.print"),
        ):
            ingestion._run_import_parquet_mode(overwrite=False)
        self.assertEqual(pq.read_table(base).column("id").to_pylist(), ["1", "2"])

    def test_cleanup_residual_tmp_spool_files(self):
        """Remove residuos de spool conhecidos; falha de unlink e registrada em WARNING."""
        residual = self.tmp / ingestion.RESIDUAL_TMP_SKIPPED_FILES[0]
        residual.write_bytes(b"x")
        logger = MagicMock()
        with patch.object(ingestion, "get_general_logger", return_value=logger):
            ingestion._cleanup_residual_tmp_spool_files()
        self.assertFalse(residual.exists())
        logger.info.assert_called()
        residual.write_bytes(b"x")
        with (
            patch.object(ingestion, "get_general_logger", return_value=logger),
            patch.object(Path, "unlink", side_effect=OSError("bloqueado")),
        ):
            ingestion._cleanup_residual_tmp_spool_files()
        logger.warning.assert_called()


class TestMain(unittest.TestCase):
    @pytest.mark.smoke
    def test_main_runs_all_steps_with_mocked_sap(self):
        """Smoke: main() percorre as 8 etapas com SAP, conversao e consolidacao mockados."""
        table = _normalized_table(3)
        with (
            patch.object(ingestion, "ensure_project_dirs"),
            patch.object(ingestion, "get_general_logger", return_value=MagicMock()),
            patch.object(ingestion, "_sap_connect", return_value=MagicMock()) as connect_mock,
            patch.object(ingestion, "_sap_open_fbl1n"),
            patch.object(ingestion, "_sap_load_variant"),
            patch.object(ingestion, "_sap_fill_filters") as fill_mock,
            patch.object(ingestion, "_sap_execute_report"),
            patch.object(ingestion, "_sap_export_xlsx") as export_mock,
            patch.object(ingestion, "_sap_convert_to_parquet", return_value=table),
            patch.object(ingestion, "_merge_into_base", return_value=(2, 1)) as merge_mock,
            patch.object(ingestion, "log_pipeline_step") as log_mock,
            patch("builtins.print") as print_mock,
        ):
            ingestion.main(overwrite=True)
        connect_mock.assert_called_once()
        expected_de = datetime.strptime(ingestion.DATA_DE, "%Y-%m-%d").strftime("%d.%m.%Y")
        self.assertEqual(fill_mock.call_args.args[1], expected_de)
        self.assertEqual(export_mock.call_args.args[1].name, f"sap_fbl1n_{ingestion.DATA_DE}_{ingestion.DATA_ATE}.xlsx")
        merge_mock.assert_called_once_with(table, True)
        self.assertEqual(log_mock.call_args.kwargs["step_idx"], 8)
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list)
        self.assertIn("duplicatas ignoradas", printed)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
