"""Testes unitarios de src/base_bp.py (cadastro de parceiros por destino) sem SAP GUI.

pywintypes/win32com sao substituidos por modulos fake em sys.modules antes do import (pywin32 so existe
no Windows); a sessao SAP e um MagicMock ou controles falsos, e time.sleep e anulado.
"""
import sys
import tempfile
import types
import unittest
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


class _FakeComError(Exception):
    """Substituto de pywintypes.com_error (args: hresult, mensagem, excepinfo, argerror)."""


def _install_fake_pywin32() -> None:
    """Registra pywintypes e win32com.client falsos quando pywin32 nao esta instalado."""
    if "pywintypes" not in sys.modules:
        pywintypes = types.ModuleType("pywintypes")
        setattr(pywintypes, "com_error", _FakeComError)
        sys.modules["pywintypes"] = pywintypes
    if "win32com.client" not in sys.modules:
        client = types.ModuleType("win32com.client")
        setattr(client, "GetObject", MagicMock(name="GetObject"))
        pkg = types.ModuleType("win32com")
        setattr(pkg, "client", client)
        sys.modules.setdefault("win32com", pkg)
        sys.modules.setdefault("win32com.client", client)


_install_fake_pywin32()

import base_bp  # noqa: E402

COM_ERROR = base_bp.pywintypes.com_error


class _Control:
    """Controle SAP falso: `text` so aceita escrita apos setFocus() quando `needs_focus`."""

    def __init__(self, *, needs_focus: bool = False, broken: bool = False) -> None:
        self._text = ""
        self._focused = False
        self._needs_focus = needs_focus
        self._broken = broken
        self.caretPosition = 0

    def setFocus(self) -> None:
        if self._broken:
            raise COM_ERROR(-1, "quebrado", None, None)
        self._focused = True

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if self._broken or (self._needs_focus and not self._focused):
            raise AttributeError("somente leitura")
        self._text = value

    @property
    def Text(self) -> str:
        return self._text

    @Text.setter
    def Text(self, value: str) -> None:
        raise AttributeError("somente leitura")


def _sap_txt(rows: list[list[str]]) -> str:
    """TXT tabulado como exportado pelo SAP BP: 3 linhas de preambulo + coluna inicial vazia."""
    lines = ["Lista BP", "", "-----"]
    lines.append("\t".join(["", "Nome", "Nome 2", "Termo", "CPF/CNPJ", "CtPN", "Destino"]))
    lines.extend("\t".join(["", *r]) for r in rows)
    return "\n".join(lines) + "\n"


class TestPureHelpers(unittest.TestCase):
    def test_missing_mask(self):
        """Nulos e strings em branco sao ausentes, independente do dtype."""
        mask = base_bp._missing_mask(pd.Series(["a", "", "  ", None, 1], dtype=object))
        self.assertEqual(mask.tolist(), [False, True, True, True, False])

    def test_canonical_destino(self):
        """Remove '.0' de numeros, faz trim e converte nulos em ''."""
        self.assertEqual(base_bp._canonical_destino(" 5001.0 "), "5001")
        self.assertEqual(base_bp._canonical_destino("5001.00"), "5001")
        self.assertEqual(base_bp._canonical_destino("ABC.0"), "ABC.0")
        self.assertEqual(base_bp._canonical_destino(None), "")
        self.assertEqual(base_bp._canonical_destino(float("nan")), "")
        self.assertEqual(base_bp._canonical_destino("  "), "")

    def test_ensure_bp_columns_adds_missing_and_types(self):
        """Cria nome/termo/cpf_cnpj vazios e tipa destino/termo como category."""
        out = base_bp._ensure_bp_columns(pd.DataFrame({"destino": ["5001.0", "X"]}))
        self.assertEqual(out["destino"].astype(str).tolist(), ["5001", "X"])
        self.assertEqual(out["nome"].tolist(), ["", ""])
        self.assertEqual(str(out["termo"].dtype), "category")
        self.assertEqual(str(out["destino"].dtype), "category")

    def test_chunked_and_optimal_ranges(self):
        """Ranges cobrem destinos numericos com distancia maxima; nao numericos sao ignorados."""
        ranges = base_bp._build_optimal_ranges(pd.Series(["10", "20", "1500", "ABC", "1510", "10"]), max_distance=100)
        self.assertEqual(ranges, [("10", "20"), ("1500", "1510")])
        self.assertEqual(base_bp._build_optimal_ranges(pd.Series([], dtype="string")), [])
        self.assertEqual(base_bp._chunked([("1", "1"), ("2", "2"), ("3", "3")], 2), [[("1", "1"), ("2", "2")], [("3", "3")]])

    def test_to_nullable_int32(self):
        """Inteiros validos em faixa int32; vazio, texto e fora de faixa viram NA."""
        out = base_bp._to_nullable_int32(pd.Series(["5", " -3 ", "", None, "x", "9999999999"]))
        self.assertEqual(str(out.dtype), "Int32")
        self.assertEqual(out.iloc[0], 5)
        self.assertEqual(out.iloc[1], -3)
        self.assertTrue(out.iloc[2:].isna().all())

    def test_merge_bp_updates_fills_only_missing(self):
        """Preenche so campos vazios com o retorno do SAP e conta os preenchimentos."""
        base = base_bp._ensure_bp_columns(
            pd.DataFrame({"destino": ["1", "2", "3"], "nome": ["", "B", ""], "termo": ["", "", ""], "cpf_cnpj": ["", "", ""]})
        )
        sap = pd.DataFrame({"destino": ["1", "2"], "nome": ["A", "OUTRO"], "termo": ["T", ""], "cpf_cnpj": ["111", "222"]})
        out, updated = base_bp._merge_bp_updates(base, sap)
        by_dest = out.set_index(out["destino"].astype(str))
        self.assertEqual(by_dest.loc["1", "nome"], "A")
        self.assertEqual(by_dest.loc["2", "nome"], "B")
        self.assertEqual(by_dest.loc["3", "nome"], "")
        self.assertEqual(by_dest.loc["2", "cpf_cnpj"], "222")
        self.assertEqual(updated, 4)


class TestSapControls(unittest.TestCase):
    def setUp(self):
        p = patch.object(base_bp.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def test_connect_sap_session(self):
        """Sessao = Children(0).Children(0) do scripting engine."""
        gui = MagicMock()
        with patch.object(base_bp.win32com.client, "GetObject", return_value=gui):
            session = base_bp._connect_sap_session()
        self.assertIs(session, gui.GetScriptingEngine.Children(0).Children(0))

    def test_try_press_and_select(self):
        """Sucesso retorna True; excecao do SAP e sondada e retorna False."""
        session = MagicMock()
        self.assertTrue(base_bp._try_press(session, "id"))
        self.assertTrue(base_bp._try_select(session, "id"))
        session.findById.side_effect = COM_ERROR(-1, "x", None, None)
        self.assertFalse(base_bp._try_press(session, "id"))
        self.assertFalse(base_bp._try_select(session, "id"))

    def test_close_secondary_windows_presses_three_windows(self):
        """Tenta fechar wnd[3], wnd[2] e wnd[1] nessa ordem."""
        session = MagicMock()
        base_bp._close_secondary_windows(session)
        ids = [c.args[0] for c in session.findById.call_args_list]
        self.assertEqual(ids, [f"wnd[{w}]/tbar[0]/btn[12]" for w in (3, 2, 1)])

    def test_open_bp_selection_success(self):
        """Com botao MORE e aba INTL encontrados retorna sem erro."""
        with patch.object(base_bp, "_try_press", return_value=True), patch.object(base_bp, "_try_select", return_value=True):
            base_bp._open_bp_selection(MagicMock())

    def test_open_bp_selection_retries_and_raises(self):
        """Sem botao MORE (ou sem aba INTL) tenta `retries` vezes e levanta RuntimeError encadeado."""
        with patch.object(base_bp, "_try_press", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                base_bp._open_bp_selection(MagicMock(), retries=2)
        self.assertIn("MORE", str(ctx.exception.__cause__))
        with patch.object(base_bp, "_try_press", return_value=True), patch.object(base_bp, "_try_select", return_value=False) as sel:
            with self.assertRaises(RuntimeError) as ctx:
                base_bp._open_bp_selection(MagicMock(), retries=1)
        self.assertIn("INTL", str(ctx.exception.__cause__))
        self.assertEqual(sel.call_count, 3)

    def test_try_set_field_text_strategies(self):
        """findById falho -> False; text direto; fallback via setFocus; todas falham -> False."""
        session = MagicMock()
        session.findById.side_effect = COM_ERROR(-1, "x", None, None)
        self.assertFalse(base_bp._try_set_field_text(session, "id", "v"))

        plain = _Control()
        session = MagicMock()
        session.findById.return_value = plain
        self.assertTrue(base_bp._try_set_field_text(session, "id", "v"))
        self.assertEqual(plain.text, "v")

        focus = _Control(needs_focus=True)
        session.findById.return_value = focus
        self.assertTrue(base_bp._try_set_field_text(session, "id", "abc"))
        self.assertEqual((focus.text, focus.caretPosition), ("abc", 3))

        session.findById.return_value = _Control(broken=True)
        self.assertFalse(base_bp._try_set_field_text(session, "id", "v"))

    def test_clear_and_detect_editable_rows(self):
        """Limpa ate a primeira linha nao editavel e conta as linhas editaveis."""
        controls = {}

        def _find(control_id: str) -> _Control:
            row = int(control_id.rsplit(",", 1)[1].rstrip("]"))
            if row >= 3:
                raise COM_ERROR(-1, "nao existe", None, None)
            return controls.setdefault(control_id, _Control())

        session = MagicMock()
        session.findById.side_effect = _find
        base_bp._clear_range_rows(session, 5)
        self.assertEqual(len(controls), 6)
        self.assertEqual(base_bp._detect_editable_interval_rows(session, 10), 3)

    def test_detect_editable_rows_stops_on_readonly(self):
        """Linha existente mas nao editavel interrompe a contagem."""
        session = MagicMock()
        session.findById.return_value = _Control(broken=True)
        self.assertEqual(base_bp._detect_editable_interval_rows(session, 5), 0)

    def test_fill_ranges_and_run(self):
        """Preenche LOW/HIGH por linha e executa; excesso de ranges e falha de preenchimento levantam erro."""
        session = MagicMock()
        with patch.object(base_bp, "_clear_range_rows"), patch.object(base_bp, "_try_set_field_text", return_value=True) as set_mock:
            base_bp._fill_ranges_and_run(session, [("1", "5"), ("10", "12")], 3)
        self.assertEqual([c.args[2] for c in set_mock.call_args_list], ["1", "5", "10", "12"])
        session.findById.assert_any_call("wnd[2]/tbar[0]/btn[8]")
        with self.assertRaises(ValueError):
            base_bp._fill_ranges_and_run(session, [("1", "1")] * 4, 3)
        with patch.object(base_bp, "_clear_range_rows"), patch.object(base_bp, "_try_set_field_text", side_effect=[True, False]):
            with self.assertRaisesRegex(RuntimeError, "HIGH"):
                base_bp._fill_ranges_and_run(session, [("1", "5")], 3)
        with patch.object(base_bp, "_clear_range_rows"), patch.object(base_bp, "_try_set_field_text", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "LOW"):
                base_bp._fill_ranges_and_run(session, [("1", "5")], 3)

    def test_set_sap_txt_codepage(self):
        """Retorna True no primeiro campo aceito; False se nenhum candidato existir."""
        with patch.object(base_bp, "_try_set_field_text", side_effect=[False, True]) as set_mock:
            self.assertTrue(base_bp._set_sap_txt_codepage(MagicMock()))
        self.assertEqual(set_mock.call_args.args[2], base_bp.SAP_TXT_CPCODEPAGE)
        with patch.object(base_bp, "_try_set_field_text", return_value=False):
            self.assertFalse(base_bp._set_sap_txt_codepage(MagicMock()))

    def test_export_result_to_txt(self):
        """Exporta TXT (avisando codepage padrao); SCODE 617 = resultado vazio; outros erros COM propagam."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "sub" / "b.txt"
            session = MagicMock()
            with patch.object(base_bp, "_set_sap_txt_codepage", return_value=False), patch("builtins.print") as print_mock:
                self.assertTrue(base_bp._export_result_to_txt(session, out))
            self.assertTrue(out.parent.is_dir())
            self.assertIn("CPCODEPAGE", print_mock.call_args.args[0])

            empty = MagicMock()
            empty.findById.return_value.sendVKey.side_effect = COM_ERROR(-1, "x", (617, "virtual key is not enabled"), None)
            with patch("builtins.print"):
                self.assertFalse(base_bp._export_result_to_txt(empty, out))

            broken = MagicMock()
            broken.findById.return_value.sendVKey.side_effect = COM_ERROR(-1, "x", (1, "outro"), None)
            with self.assertRaises(COM_ERROR):
                base_bp._export_result_to_txt(broken, out)


class TestReadSapBpTxt(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_reads_last_six_columns_and_dedups(self):
        """Descarta cabecalho residual, usa as 6 ultimas colunas, normaliza destino e deduplica."""
        path = self.tmp / "bp.txt"
        path.write_text(
            _sap_txt(
                [
                    ["ACME", "LTDA", "T1", "123", "5", "5001.0"],
                    ["ACME 2", "", "T1", "456", "x", "5001"],
                    ["SEM DESTINO", "", "", "", "", ""],
                    ["BETA", "SA", "T2", "789", "7", "5002"],
                ]
            ),
            encoding="utf-8",
        )
        df = base_bp._read_sap_bp_txt(path)
        self.assertEqual(df["destino"].astype(str).tolist(), ["5001", "5002"])
        self.assertEqual(df["nome"].tolist(), ["ACME", "BETA"])
        self.assertEqual(str(df["ctpn"].dtype), "Int32")
        self.assertEqual(str(df["termo"].dtype), "category")

    def test_invalid_layout_raises(self):
        """Menos de 6 colunas uteis levanta RuntimeError."""
        path = self.tmp / "bp.txt"
        path.write_text("a\nb\nc\nx\ty\n1\t2\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Layout invalido"):
            base_bp._read_sap_bp_txt(path)

    def test_unreadable_encodings_raise(self):
        """Se nenhum encoding decodificar o arquivo levanta RuntimeError."""
        path = self.tmp / "bp.txt"
        path.write_text("x", encoding="utf-8")
        with patch.object(base_bp.pd, "read_csv", side_effect=UnicodeDecodeError("utf-8", b"x", 0, 1, "ruim")):
            with self.assertRaisesRegex(RuntimeError, "encodings"):
                base_bp._read_sap_bp_txt(path)

    def test_docstrings_without_mojibake(self):
        """Docstrings do modulo nao contem mojibake de UTF-8 lido como cp1252/latin-1 (ex.: 'LÃª')."""
        self.assertTrue(str(base_bp._read_sap_bp_txt.__doc__).startswith("Lê TXT"))
        docs = [str(getattr(obj, "__doc__", "") or "") for obj in vars(base_bp).values() if callable(obj)]
        for doc in docs:
            self.assertNotRegex(doc, "Ã|Â|â€")


class TestBaseBpFiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bp_path = self.tmp / "processed" / "base_bp.parquet"
        self.raw_path = self.tmp / "base_pagamentos_raw.parquet"
        for name, value in (
            ("BASE_BP_PATH", self.bp_path),
            ("RAW_PAYMENTS_PATH", self.raw_path),
            ("PROCESSED_DIR", self.tmp / "processed"),
            ("INPUT_DIR", self.tmp),
        ):
            p = patch.object(base_bp, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(base_bp.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_raw(self, destinos: list[object]) -> None:
        pq.write_table(pa.table({"destino": pa.array(destinos, type=pa.string()), "id": [str(i) for i in range(len(destinos))]}), self.raw_path)

    def test_resolve_source_path(self):
        """Exige a base consolidada de pagamentos."""
        with self.assertRaises(FileNotFoundError):
            base_bp._resolve_source_path()
        self._write_raw(["1"])
        self.assertEqual(base_bp._resolve_source_path(), self.raw_path)

    def test_build_base_bp_incremental(self):
        """Gera destinos unicos e, na segunda rodada, adiciona so novos sem apagar cadastros existentes."""
        self._write_raw(["5001", "5001.0", None, " ", "5002"])
        with patch("builtins.print"):
            out_path, rows = base_bp.build_base_bp_from_parquet()
        self.assertEqual((out_path, rows), (self.bp_path, 2))

        existing = pq.read_table(self.bp_path).to_pandas()
        existing["nome"] = ["ACME", ""]
        base_bp._save_base_bp(base_bp._ensure_bp_columns(existing), self.bp_path)
        self._write_raw(["5002", "5003"])
        with patch("builtins.print"):
            _out, rows = base_bp.build_base_bp_from_parquet()
        df = pq.read_table(self.bp_path).to_pandas()
        self.assertEqual(rows, 3)
        self.assertEqual(df["destino"].astype(str).tolist(), ["5001", "5002", "5003"])
        self.assertEqual(df["nome"].tolist(), ["ACME", "", ""])

    def test_build_base_bp_rejects_base_without_destino(self):
        """base_bp.parquet sem coluna destino levanta KeyError."""
        self._write_raw(["1"])
        self.bp_path.parent.mkdir(parents=True)
        pq.write_table(pa.table({"nome": ["x"]}), self.bp_path)
        with self.assertRaises(KeyError):
            base_bp.build_base_bp_from_parquet(self.raw_path)

    def test_update_bp_from_sap_validations(self):
        """Sem base, sem coluna destino ou sem pendencias: erro ou retorno (0, 0) sem abrir o SAP."""
        logger = MagicMock()
        with patch.object(base_bp, "log_execution_event"):
            with self.assertRaises(FileNotFoundError):
                base_bp.update_bp_from_sap(logger=logger)
            self.bp_path.parent.mkdir(parents=True)
            pq.write_table(pa.table({"nome": ["x"]}), self.bp_path)
            with self.assertRaises(KeyError):
                base_bp.update_bp_from_sap(logger=logger)
            full = pd.DataFrame({"destino": ["1"], "nome": ["A"], "termo": ["T"], "cpf_cnpj": ["1"]})
            base_bp._save_base_bp(base_bp._ensure_bp_columns(full), self.bp_path)
            with patch.object(base_bp, "_connect_sap_session") as connect_mock, patch("builtins.print"):
                self.assertEqual(base_bp.update_bp_from_sap(logger=logger), (0, 0))
        connect_mock.assert_not_called()

    def _pending_base(self) -> None:
        pending = pd.DataFrame({"destino": ["10", "5000", "9000"], "nome": ["", "", "X"], "termo": ["", "", "T"], "cpf_cnpj": ["", "", "1"]})
        base_bp._save_base_bp(base_bp._ensure_bp_columns(pending), self.bp_path)

    def test_update_bp_from_sap_batches_merges_and_cleans_txt(self):
        """Fluxo completo: batches (um vazio), merge dos campos pendentes, gravacao e remocao dos TXT."""
        self._pending_base()
        written: list[Path] = []

        def _export(_session, txt_out: Path) -> bool:
            if "002" in txt_out.name:
                return False
            txt_out.write_text(_sap_txt([["ACME", "LTDA", "T1", "123", "5", "10"]]), encoding="utf-8")
            written.append(txt_out)
            return True

        with (
            patch.object(base_bp, "_connect_sap_session", return_value=MagicMock()),
            patch.object(base_bp, "_open_bp_selection") as open_mock,
            patch.object(base_bp, "_detect_editable_interval_rows", return_value=15),
            patch.object(base_bp, "_fill_ranges_and_run"),
            patch.object(base_bp, "_export_result_to_txt", side_effect=_export),
            patch.object(base_bp, "log_execution_event") as log_mock,
            patch.object(base_bp, "SAP_MISSING_BATCH_TRIGGER", 1),
            patch("builtins.print"),
        ):
            pending, updated = base_bp.update_bp_from_sap(max_distance=100, batch_size=1, logger=MagicMock())
        self.assertEqual((pending, updated), (2, 1))
        self.assertEqual(open_mock.call_count, 2)
        self.assertTrue(written and not any(p.exists() for p in written))
        df = pq.read_table(self.bp_path).to_pandas().set_index("destino")
        self.assertEqual(df.loc["10", "nome"], "ACME")
        self.assertEqual(df.loc["5000", "nome"], "")
        self.assertTrue(log_mock.call_args.kwargs["process_step"].startswith("4/4"))

    def test_update_bp_from_sap_without_sap_rows(self):
        """Todos os batches vazios: retorna (pendentes, 0) sem regravar a base."""
        self._pending_base()
        mtime = self.bp_path.stat().st_mtime_ns
        with (
            patch.object(base_bp, "_connect_sap_session", return_value=MagicMock()),
            patch.object(base_bp, "_open_bp_selection"),
            patch.object(base_bp, "_detect_editable_interval_rows", return_value=15),
            patch.object(base_bp, "_fill_ranges_and_run"),
            patch.object(base_bp, "_export_result_to_txt", return_value=False),
            patch.object(base_bp, "log_execution_event"),
            patch("builtins.print"),
        ):
            self.assertEqual(base_bp.update_bp_from_sap(logger=MagicMock()), (2, 0))
        self.assertEqual(self.bp_path.stat().st_mtime_ns, mtime)

    def test_update_bp_from_sap_without_editable_rows(self):
        """Grade SAP sem linhas editaveis levanta RuntimeError."""
        self._pending_base()
        with (
            patch.object(base_bp, "_connect_sap_session", return_value=MagicMock()),
            patch.object(base_bp, "_open_bp_selection"),
            patch.object(base_bp, "_detect_editable_interval_rows", return_value=0),
            patch.object(base_bp, "log_execution_event"),
        ):
            with self.assertRaisesRegex(RuntimeError, "linhas editaveis"):
                base_bp.update_bp_from_sap(logger=MagicMock())


class TestMain(unittest.TestCase):
    def test_parse_args_defaults_and_ignores_unknown(self):
        """Defaults das constantes do modulo; argumentos desconhecidos (ex.: do pytest) sao ignorados."""
        with patch.object(sys, "argv", ["base_bp.py", "--xyz"]):
            args = base_bp._parse_args()
        self.assertFalse(args.updatesap)
        self.assertEqual((args.max_distance, args.batch_size), (base_bp.SAP_MAX_INTERVAL_DISTANCE, base_bp.SAP_BATCH_SIZE))

    @pytest.mark.smoke
    def test_main_builds_base_from_parquet(self):
        """Smoke: main() sem --updatesap prepara diretorios e gera a base a partir da base de pagamentos."""
        with (
            patch.object(sys, "argv", ["base_bp.py"]),
            patch.object(base_bp, "get_general_logger", return_value=MagicMock()),
            patch.object(base_bp, "ensure_project_dirs") as dirs_mock,
            patch.object(base_bp, "build_base_bp_from_parquet", return_value=(Path("base_bp.parquet"), 3)) as build_mock,
            patch.object(base_bp, "update_bp_from_sap") as update_mock,
            patch.object(base_bp, "log_execution_event") as log_mock,
        ):
            base_bp.main()
        dirs_mock.assert_called_once()
        build_mock.assert_called_once_with()
        update_mock.assert_not_called()
        self.assertIn("registros_gravados=3", log_mock.call_args.kwargs["result"])

    def test_main_updatesap(self):
        """--updatesap repassa max_distance/batch_size para update_bp_from_sap."""
        with (
            patch.object(sys, "argv", ["base_bp.py", "--updatesap", "--max-distance", "50", "--batch-size", "4"]),
            patch.object(base_bp, "get_general_logger", return_value=MagicMock()),
            patch.object(base_bp, "ensure_project_dirs"),
            patch.object(base_bp, "update_bp_from_sap", return_value=(7, 5)) as update_mock,
            patch.object(base_bp, "build_base_bp_from_parquet") as build_mock,
            patch.object(base_bp, "log_execution_event") as log_mock,
        ):
            base_bp.main()
        self.assertEqual(update_mock.call_args.kwargs["max_distance"], 50)
        self.assertEqual(update_mock.call_args.kwargs["batch_size"], 4)
        build_mock.assert_not_called()
        self.assertIn("destinos_atualizados=5", log_mock.call_args.kwargs["result"])


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
