import io
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_ia  # noqa: E402
import export_xlsx as ex  # noqa: E402


def _make_payments(path: Path) -> None:
    pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "emp": ["BNDE", "BNDE", "BNDE"],
            "no_doc": ["500", "500", "501"],
            "tipo_doc": pd.Categorical(["KR", "ZP", "KR"]),
            "data_lancto": pd.to_datetime(["2026-01-10", "2026-02-03", "2026-02-04"]),
            "mont_mi": [1234.5, 10.0, 5.0],
            "destino": pd.Categorical(["100200", "100300", "100400"]),
            "user1": ["p1", "p2", "p3"],
            "user2": pd.Categorical(["u1", "u2", "u3"]),
            "txt_hist_completo": ["Pagamento fornecedor", None, "Nao exportado"],
        }
    ).to_parquet(path, index=False)


def _make_report(path: Path, ids: list[str]) -> None:
    rows = {
        "1": ("BNDE", "500", "AA/BB", "100200", 1234.5, "Motivo doc 500", "iqr, lof"),
        "2": ("BNDE", "500", "AA/BB", "100300", -10.0, "Motivo doc 500", "ecod"),
        "99": ("BNDE", "900", "ZZ", "100999", 1.0, "Sem par na base", "knn"),
    }
    df = pd.DataFrame(
        [
            {"id": i, "emp": rows[i][0], "no_doc": rows[i][1], "unidade": rows[i][2], "destino": rows[i][3],
             "cpf_cnpj": "", "nome": "", "mont_mi": rows[i][4], "motivo_atipicidade": rows[i][5],
             "modelos_detectaram": rows[i][6], "data_lancto": "10/01/2026"}
            for i in ids
        ]
    )
    df.to_parquet(path, index=False)


def _make_base_bp(path: Path) -> None:
    pd.DataFrame(
        {
            "destino": ["100200", "100999"],
            "nome": ["FORNECEDOR A", "FORNECEDOR Z"],
            "termo": ["T1", "T9"],
            "cpf_cnpj": ["12345678000199", "999"],
        }
    ).to_parquet(path, index=False)


class TestExportXlsx(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.analyze = base / "output" / "analyze"
        self.analyze.mkdir(parents=True)
        self.output = base / "output"
        self.payments = base / "base_pagamentos_raw.parquet"
        self.base_bp = base / "base_bp.parquet"
        _make_payments(self.payments)
        _make_base_bp(self.base_bp)
        self.report = self.analyze / "analyze_ia_report_202601_202606.parquet"
        _make_report(self.report, ["1", "2", "99"])
        self.patches = [
            patch.object(ex, "ANALYZE_DIR", self.analyze),
            patch.object(ex, "OUTPUT_DIR", self.output),
            patch.object(analyze_ia, "BASE_BP_PATH", self.base_bp),
            patch.object(ex, "log_execution_event"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _run(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = ex.main(["--payments", str(self.payments), *extra])
        return rc, out.getvalue(), err.getvalue()

    def test_xlsx_has_requested_columns_and_values(self):
        rc, out, err = self._run()
        self.assertEqual(rc, 0)
        path = self.output / "relatorio_202601_202606.xlsx"
        self.assertTrue(path.exists())
        ws = load_workbook(path).active
        assert ws is not None
        rows = list(ws.iter_rows(values_only=True))
        self.assertEqual(list(rows[0]), ex.OUTPUT_COLUMNS)
        by_id = {r[0]: dict(zip(ex.OUTPUT_COLUMNS, r)) for r in rows[1:]}
        self.assertEqual(set(by_id), {"1", "2", "99"})
        r1 = by_id["1"]
        self.assertEqual(r1["data_lancto"], datetime(2026, 1, 10))
        self.assertEqual((r1["tipo_doc"], r1["user"]), ("KR", "u1"))
        self.assertEqual(r1["mont_mi"], 1234.5)
        self.assertEqual(r1["destino"], "100200")
        self.assertEqual((r1["nome_destino"], r1["cpf_cnpj"]), ("FORNECEDOR A", "12345678000199"))
        self.assertEqual(r1["txt_hist_completo"], "Pagamento fornecedor")
        self.assertEqual(r1["motivo_atipicidade_LLM"], "Motivo doc 500")
        self.assertEqual(r1["unidade"], "AA/BB")
        self.assertEqual(r1["modelos_detectaram"], "iqr, lof")
        # mont_mi vem do relatorio (valor com sinal), nao da base bruta (|mont_mi|)
        self.assertEqual(by_id["2"]["mont_mi"], -10.0)
        # destino sem cadastro na base_bp: nome/cpf_cnpj vazios
        self.assertIsNone(by_id["2"]["nome_destino"])
        self.assertIsNone(by_id["2"]["txt_hist_completo"])
        self.assertIn("1 linha(s) sem nome_destino", err)
        # formatos
        self.assertEqual(ws.cell(row=2, column=ex.OUTPUT_COLUMNS.index("data_lancto") + 1).number_format, "DD/MM/YYYY")
        self.assertEqual(ws.cell(row=2, column=ex.OUTPUT_COLUMNS.index("mont_mi") + 1).number_format, "#,##0.00")
        self.assertEqual(ws.freeze_panes, "A2")
        # id sem par na base de pagamentos: linha mantida, destino do relatorio, aviso
        self.assertIn("1 id(s) do relatorio sem correspondencia", err)
        self.assertIsNone(by_id["99"]["user"])
        self.assertIsNone(by_id["99"]["data_lancto"])
        self.assertEqual((by_id["99"]["destino"], by_id["99"]["nome_destino"]), ("100999", "FORNECEDOR Z"))
        # pagamento fora do relatorio nao entra
        self.assertNotIn("3", by_id)

    def test_missing_payment_column_fails_clearly(self):
        pd.DataFrame({"id": ["1"], "emp": ["BNDE"]}).to_parquet(self.payments, index=False)
        with self.assertRaisesRegex(ValueError, "sem as colunas"):
            self._run()

    def test_missing_payments_file_fails_clearly(self):
        self.payments.unlink()
        with self.assertRaises(FileNotFoundError):
            self._run()

    def test_missing_report_column_fails_clearly(self):
        pd.read_parquet(self.report).drop(columns=["destino"]).to_parquet(self.report, index=False)
        with self.assertRaisesRegex(ValueError, "destino"):
            self._run()

    def test_skip_if_stale_when_input_csv_is_newer(self):
        csv = self.output / "analyze_ia_202601_202606.csv"
        csv.write_text("x", encoding="utf-8")
        later = time.time() + 10
        os.utime(csv, (later, later))
        rc, out, _ = self._run("--skip-if-stale")
        self.assertEqual(rc, 0)
        self.assertIn("export_xlsx pulado", out)
        self.assertFalse((self.output / "relatorio_202601_202606.xlsx").exists())

    def test_no_report_fails_without_skip_flag(self):
        self.report.unlink()
        rc, _, err = self._run()
        self.assertEqual(rc, 1)
        self.assertIn("nenhum relatorio", err)

    def test_splits_sheets_over_excel_limit(self):
        with patch.object(ex, "EXCEL_MAX_ROWS", 2):
            rc, _out, _ = self._run()
        self.assertEqual(rc, 0)
        wb = load_workbook(self.output / "relatorio_202601_202606.xlsx")
        self.assertEqual(wb.sheetnames, ["lancamentos_1", "lancamentos_2"])
        self.assertEqual(sum(ws.max_row - 1 for ws in wb.worksheets), 3)

    def test_explicit_input_and_output(self):
        target = self.output / "custom.xlsx"
        rc, out, _ = self._run("--input", str(self.report), "--output", str(target))
        self.assertEqual(rc, 0)
        self.assertTrue(target.exists())
        self.assertIn("custom.xlsx", out)

    def test_period_from_report_other_name(self):
        self.assertEqual(ex._period_from_report(Path("qualquer.parquet")), "qualquer")


if __name__ == "__main__":
    unittest.main()
