"""Testes unitarios de src/base_users.py (vigencia userid -> area_depto) com I/O so em diretorios temporarios."""
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import base_users  # noqa: E402


def _users_frame(valid_until: str, rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Base de usuarios ja transformada (colunas finais) com um unico valid_until."""
    df = pd.DataFrame(rows, columns=pd.Index(["userid", "area_depto", "segmento", "funcao"]))
    df["valid_until"] = pd.Timestamp(valid_until)
    return df


def _excel_frame() -> pd.DataFrame:
    """Planilha da ARH com as colunas obrigatorias (e uma linha totalmente vazia)."""
    return pd.DataFrame(
        {
            "User ID": [" u1 ", "u2", None],
            "Lotação Completa": ["AA/BB/CC/DD", "XX/YY", None],
            "Segmento": ["S1", "S2", None],
            "Função Operacional": ["F1", "F2", None],
            "Outra": ["x", "y", "z"],
        },
        dtype=str,
    )


class TestPureHelpers(unittest.TestCase):
    def test_truncate_area_depto(self):
        """Corta antes da segunda '/', preserva texto com ate uma barra e normaliza vazios para None."""
        self.assertEqual(base_users._truncate_area_depto("AA/BB/CC/DD"), "AA/BB")
        self.assertEqual(base_users._truncate_area_depto(" XX/YY "), "XX/YY")
        self.assertIsNone(base_users._truncate_area_depto(None))
        self.assertIsNone(base_users._truncate_area_depto("  "))
        self.assertIsNone(base_users._truncate_area_depto(pd.NA))

    def test_parse_index_or_range(self):
        """Aceita indice unico ou intervalo dentro de [1, max]; demais entradas retornam None."""
        self.assertEqual(base_users._parse_index_or_range("3", 5), (3, 3))
        self.assertEqual(base_users._parse_index_or_range(" 1 - 4 ", 5), (1, 4))
        for raw in ("0", "6", "4-2", "0-2", "1-9", "a", "1,2"):
            with self.subTest(raw=raw):
                self.assertIsNone(base_users._parse_index_or_range(raw, 5))

    def test_extract_valid_until_from_filename(self):
        """Extrai dd.mm.aaaa do nome; sem data levanta ValueError."""
        self.assertEqual(
            base_users._extract_valid_until_from_filename("ativos_31.05.2026.xlsx"), datetime(2026, 5, 31)
        )
        with self.assertRaises(ValueError):
            base_users._extract_valid_until_from_filename("ativos.xlsx")

    def test_apply_squash_latest_valid_until(self):
        """Mantem so o valid_until mais recente por (userid, area_depto, segmento, funcao)."""
        df = pd.concat(
            [
                _users_frame("2026-01-31", [("u1", "A", "S", "F"), ("u2", "B", "S", "F")]),
                _users_frame("2026-02-28", [("u1", "A", "S", "F")]),
            ],
            ignore_index=True,
        )
        out = base_users._apply_squash_latest_valid_until(df)
        self.assertEqual(len(out), 2)
        self.assertEqual(out.loc[out["userid"] == "u1", "valid_until"].iloc[0], pd.Timestamp("2026-02-28"))

    def test_squash_existing_base_counts_full_and_historical_duplicates(self):
        """Remove duplicados integrais e historicos, devolvendo as contagens e categorias ordenadas."""
        jan = _users_frame("2026-01-31", [("u1", "A", "S", "F"), ("u2", "B", "S", "F")])
        df = pd.concat([jan, jan.iloc[[0]], _users_frame("2026-02-28", [("u1", "A", "S", "F")])], ignore_index=True)
        out, removed_full, removed_hist = base_users._squash_existing_base(df)
        self.assertEqual((removed_full, removed_hist), (1, 1))
        self.assertEqual(len(out), 2)
        self.assertEqual(out["valid_until"].tolist(), sorted(out["valid_until"].tolist()))
        self.assertEqual(str(out["userid"].dtype), "category")


class TestFilesystemHelpers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_ensure_runtime_dirs(self):
        """Cria input/users e input/processed."""
        users, processed = self.tmp / "input" / "users", self.tmp / "input" / "processed"
        base_users._ensure_runtime_dirs(users, processed)
        self.assertTrue(users.is_dir() and processed.is_dir())

    def test_migrate_legacy_parquet(self):
        """Move o parquet legado para o destino atual; nao faz nada se o destino ja existe ou nao ha legado."""
        legacy = self.tmp / "users" / "base_users.parquet"
        current = self.tmp / "processed" / "base_users.parquet"
        self.assertFalse(base_users._migrate_legacy_parquet_if_needed(legacy, current))
        legacy.parent.mkdir()
        legacy.write_bytes(b"x")
        self.assertTrue(base_users._migrate_legacy_parquet_if_needed(legacy, current))
        self.assertTrue(current.exists())
        self.assertFalse(legacy.exists())
        legacy.write_bytes(b"y")
        self.assertFalse(base_users._migrate_legacy_parquet_if_needed(legacy, current))

    def test_migrate_legacy_directory(self):
        """Diretorio legado vazio e removido; nao vazio levanta IsADirectoryError."""
        legacy = self.tmp / "base_users.parquet"
        current = self.tmp / "processed" / "base_users.parquet"
        legacy.mkdir()
        self.assertFalse(base_users._migrate_legacy_parquet_if_needed(legacy, current))
        self.assertFalse(legacy.exists())
        legacy.mkdir()
        (legacy / "part.parquet").write_bytes(b"x")
        with self.assertRaises(IsADirectoryError):
            base_users._migrate_legacy_parquet_if_needed(legacy, current)

    def test_list_candidate_files_filters_excel(self):
        """So .xls/.xlsx (qualquer caixa) entram na lista; diretorios e outras extensoes nao."""
        for name in ("a.xlsx", "b.XLS", "c.csv"):
            (self.tmp / name).write_bytes(b"x")
        (self.tmp / "d.xlsx").mkdir()
        names = sorted(p.name for p in base_users._list_candidate_files(self.tmp))
        self.assertEqual(names, ["a.xlsx", "b.XLS"])

    def test_select_files_by_index_retries_until_valid(self):
        """Entrada invalida e repetida; intervalo retorna a fatia correspondente."""
        files = []
        for name in ("a.xlsx", "b.xlsx", "c.xlsx"):
            p = self.tmp / name
            p.write_bytes(b"x")
            files.append(p)
        with patch("builtins.input", side_effect=["zz", "2 - 3"]), patch("builtins.print"):
            self.assertEqual(base_users._select_files_by_index(files), files[1:3])

    def test_prepare_parquet_output_path(self):
        """Diretorio vazio no destino e removido; diretorio nao vazio levanta IsADirectoryError."""
        target = self.tmp / "out" / "base.parquet"
        base_users._prepare_parquet_output_path(target)
        self.assertTrue(target.parent.is_dir())
        target.mkdir()
        base_users._prepare_parquet_output_path(target)
        self.assertFalse(target.exists())
        target.mkdir()
        (target / "x").write_bytes(b"x")
        with self.assertRaises(IsADirectoryError):
            base_users._prepare_parquet_output_path(target)

    def test_load_and_transform_excel(self):
        """Mapeia colunas da ARH, trunca area_depto, descarta linha vazia e aplica valid_until."""
        with patch.object(base_users.pd, "read_excel", return_value=_excel_frame()):
            out = base_users._load_and_transform_excel(Path("ativos_31.05.2026.xlsx"), datetime(2026, 5, 31))
        self.assertEqual(out.columns.tolist(), ["userid", "area_depto", "segmento", "funcao", "valid_until"])
        self.assertEqual(len(out), 2)
        self.assertEqual(out["userid"].astype(str).tolist(), ["u1", "u2"])
        self.assertEqual(out["area_depto"].astype(str).tolist(), ["AA/BB", "XX/YY"])
        self.assertTrue((out["valid_until"] == pd.Timestamp("2026-05-31")).all())

    def test_load_and_transform_excel_missing_columns(self):
        """Planilha sem coluna obrigatoria levanta ValueError."""
        with patch.object(base_users.pd, "read_excel", return_value=_excel_frame().drop(columns=["Segmento"])):
            with self.assertRaisesRegex(ValueError, "Segmento"):
                base_users._load_and_transform_excel(Path("x.xlsx"), datetime(2026, 5, 31))

    def test_merge_deduplicate_and_sort_in_memory(self):
        """Sem base gravada: deduplica o incoming, conta inseridos e aplica squash opcional."""
        path = self.tmp / "processed" / "base_users.parquet"
        jan = _users_frame("2026-01-31", [("u1", "A", "S", "F"), ("u2", "B", "S", "F")])
        feb = _users_frame("2026-02-28", [("u1", "A", "S", "F")])
        combined, inserted, squashed = base_users._merge_deduplicate_and_sort(path, pd.concat([jan, jan, feb]))
        self.assertEqual((inserted, squashed, len(combined)), (3, 0, 3))
        self.assertEqual(combined["valid_until"].tolist(), sorted(combined["valid_until"].tolist()))
        combined, inserted, squashed = base_users._merge_deduplicate_and_sort(path, pd.concat([jan, feb]), squash=True)
        self.assertEqual((inserted, squashed, len(combined)), (3, 1, 2))

    def test_write_parquet_snappy_schema(self):
        """Grava com schema explicito (dicionarios + date64 lido como date) e compressao snappy."""
        path = self.tmp / "processed" / "base_users.parquet"
        jan = _users_frame("2026-01-31", [("u1", "A", "S", "F")])
        combined, _inserted, _squashed = base_users._merge_deduplicate_and_sort(path, jan)
        base_users._write_parquet_snappy(path, combined)
        meta = pq.ParquetFile(path).metadata
        self.assertEqual(meta.num_rows, 1)
        self.assertEqual(meta.row_group(0).column(0).compression, "SNAPPY")
        self.assertEqual(pq.read_table(path).schema.names, ["userid", "area_depto", "segmento", "funcao", "valid_until"])

    def test_merge_deduplicates_against_reloaded_base(self):
        """Reimportar a mesma planilha nao duplica linhas.

        A base relida do parquet traz valid_until como datetime.date (date64) e categorias; o
        incoming traz Timestamp. As chaves sao uniformizadas antes do drop_duplicates.
        """
        path = self.tmp / "processed" / "base_users.parquet"
        jan = _users_frame("2026-01-31", [("u1", "A", "S", "F"), ("u2", "B", "S", "F")])
        combined, _inserted, _squashed = base_users._merge_deduplicate_and_sort(path, jan)
        base_users._write_parquet_snappy(path, combined)
        combined, inserted, _squashed = base_users._merge_deduplicate_and_sort(path, jan)
        self.assertEqual((inserted, len(combined)), (0, 2))

    def test_normalize_dedup_keys_unifies_date_and_timestamp(self):
        """datetime.date (relido do parquet) e Timestamp com hora viram o mesmo datetime64 normalizado."""
        mixed = pd.DataFrame(
            {
                "userid": pd.Series(["u1", "u1"], dtype="category"),
                "area_depto": ["A", "A"],
                "segmento": ["S", "S"],
                "funcao": ["F", "F"],
                "valid_until": [datetime(2026, 1, 31).date(), pd.Timestamp("2026-01-31 10:30")],
            }
        )
        out = base_users._normalize_dedup_keys(mixed)
        self.assertEqual(str(out["valid_until"].dtype), "datetime64[ns]")
        self.assertEqual(str(out["userid"].dtype), "string")
        self.assertEqual(len(out.drop_duplicates()), 1)

    def test_squash_existing_base_removes_mixed_type_duplicates(self):
        """Modo --squash reconhece duplicado integral mesmo com valid_until em tipos distintos."""
        base = pd.DataFrame(
            {
                "userid": ["u1", "u1"],
                "area_depto": ["A", "A"],
                "segmento": ["S", "S"],
                "funcao": ["F", "F"],
                "valid_until": [datetime(2026, 1, 31).date(), pd.Timestamp("2026-01-31")],
            }
        )
        clean, removed_full, removed_squash = base_users._squash_existing_base(base)
        self.assertEqual((removed_full, removed_squash, len(clean)), (1, 0, 1))


class TestMain(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.parquet = self.tmp / "processed" / "base_users.parquet"
        for name, value in (("INPUT_DIR", self.tmp), ("PROCESSED_DIR", self.tmp / "processed"), ("BASE_USERS", self.parquet)):
            p = patch.object(base_users, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.logger = MagicMock()
        p = patch.object(base_users, "get_general_logger", return_value=self.logger)
        p.start()
        self.addCleanup(p.stop)
        self.log_patch = patch.object(base_users, "log_execution_event")
        self.log_mock = self.log_patch.start()
        self.addCleanup(self.log_patch.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def _steps(self) -> list[str]:
        return [c.kwargs["process_step"] for c in self.log_mock.call_args_list]

    @pytest.mark.smoke
    def test_main_appends_selected_excel(self):
        """Smoke: main() lista, seleciona, transforma e grava a base com as 6 etapas registradas."""
        users_dir = self.tmp / "users"
        users_dir.mkdir()
        (users_dir / "ativos_31.05.2026.xlsx").write_bytes(b"x")
        with (
            patch.object(sys, "argv", ["base_users.py"]),
            patch("builtins.input", return_value="1"),
            patch("builtins.print"),
            patch.object(base_users.pd, "read_excel", return_value=_excel_frame()),
        ):
            base_users.main()
        self.assertEqual(pq.read_table(self.parquet).num_rows, 2)
        self.assertEqual([s.split(" - ")[0] for s in self._steps()], [f"{i}/6" for i in range(1, 7)])

    def test_main_without_excel_files_returns_early(self):
        """Sem planilhas em input/users registra etapas 1 e 2 e nao grava base."""
        with patch.object(sys, "argv", ["base_users.py"]), patch("builtins.print"):
            base_users.main()
        self.assertEqual(len(self._steps()), 2)
        self.assertFalse(self.parquet.exists())

    def test_main_squash_mode_without_base(self):
        """--squash sem base existente registra base_inexistente e retorna."""
        with patch.object(sys, "argv", ["base_users.py", "--squash"]), patch("builtins.print"):
            base_users.main()
        self.assertEqual(self.log_mock.call_args.kwargs["result"], "base_inexistente")

    def test_main_squash_mode_cleans_existing_base(self):
        """--squash remove duplicados historicos da base gravada e regrava o parquet."""
        df = pd.concat(
            [
                _users_frame("2026-01-31", [("u1", "A", "S", "F")]),
                _users_frame("2026-02-28", [("u1", "A", "S", "F")]),
            ],
            ignore_index=True,
        )
        base_users._write_parquet_snappy(self.parquet, df)
        with patch.object(sys, "argv", ["base_users.py", "--squash"]), patch("builtins.print"):
            base_users.main()
        self.assertEqual(pq.read_table(self.parquet).num_rows, 1)
        self.assertTrue(self._steps()[-1].startswith("3/3"))


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)
