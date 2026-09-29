import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, mock_open, patch

import numpy as np
import pandas as pd
from numpy.testing import assert_array_almost_equal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import features
from models import _benford
def _as_float(value: Any) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def _as_int(value: Any) -> int:
    return int(_as_float(value))


class TestFeatures(unittest.TestCase):
    def test_normalize_category(self):
        """Verifica normalizacao de area_depto com nulos e espacos para AUTO no pipeline de features."""
        df = pd.DataFrame({"area_depto": [None, "", "   ", "DPT/FIN"]})
        out = features._fill_area_depto(df)
        self.assertEqual(out.loc[0, "area_depto"], "AUTO")
        self.assertEqual(out.loc[1, "area_depto"], "AUTO")
        self.assertEqual(out.loc[2, "area_depto"], "AUTO")
        self.assertEqual(out.loc[3, "area_depto"], "DPT/FIN")

    def test_add_cyclical_date(self):
        """Verifica que codificacao ciclica aproxima 1/jan e 31/dez no espaco senoidal."""
        df = pd.DataFrame({"data_lancto": ["2024-01-01", "2024-12-31"]})
        out = features._add_cyclical_date(df.copy())
        self.assertIn("sin_data", out.columns)
        self.assertIn("cos_data", out.columns)
        sin0 = _as_float(out.loc[0, "sin_data"])
        sin1 = _as_float(out.loc[1, "sin_data"])
        cos0 = _as_float(out.loc[0, "cos_data"])
        cos1 = _as_float(out.loc[1, "cos_data"])
        d = math.sqrt(((sin0 - sin1) ** 2) + ((cos0 - cos1) ** 2))
        self.assertLess(d, 0.03)

    def test_add_cyclical_date_distinct_year_boundary_and_leap_year(self):
        """31/12/2024 (dia 366 de ano bissexto) difere de 01/01/2025; 01/jan tem angulo 0."""
        df = pd.DataFrame({"data_lancto": pd.to_datetime(["2024-12-31", "2025-01-01", "2024-01-01", "2025-12-31"])})
        out = features._add_cyclical_date(df.copy())
        pts = out[["sin_data", "cos_data"]].to_numpy(dtype=np.float64)
        self.assertFalse(np.allclose(pts[0], pts[1]))
        np.testing.assert_allclose(pts[1], [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(pts[2], [0.0, 1.0], atol=1e-12)
        # ultimo dia do ano fica a um passo diario (2*pi/dias_no_ano) antes de 01/jan
        np.testing.assert_allclose(pts[0], [math.sin(2 * math.pi * 365 / 366), math.cos(2 * math.pi * 365 / 366)])
        np.testing.assert_allclose(pts[3], [math.sin(2 * math.pi * 364 / 365), math.cos(2 * math.pi * 364 / 365)])

    def test_fill_area_depto(self):
        """Verifica que area_depto ausente vira AUTO, valores validos sao preservados e aparados (strip)."""
        df = pd.DataFrame({"area_depto": [None, "", "  ", "FIN/CONT", " FIN/CONT "]})
        out = features._fill_area_depto(df.copy())
        self.assertEqual(out.loc[0, "area_depto"], "AUTO")
        self.assertEqual(out.loc[1, "area_depto"], "AUTO")
        self.assertEqual(out.loc[2, "area_depto"], "AUTO")
        self.assertEqual(out.loc[3, "area_depto"], "FIN/CONT")
        self.assertEqual(out.loc[4, "area_depto"], "FIN/CONT")

    def test_add_tipo_doc_hot(self):
        """Verifica que tipos em DOC_AUTO recebem hot=1 e demais recebem hot=0."""
        first_auto = next(iter(features.DOC_AUTO))
        df = pd.DataFrame({"tipo_doc": [first_auto, "ZZZ"]})
        out = features._add_tipo_doc_hot(df.copy())
        self.assertEqual(_as_int(out.loc[0, "tipo_doc_hot"]), 1)
        self.assertEqual(_as_int(out.loc[1, "tipo_doc_hot"]), 0)

    def test_add_tipo_doc_hot_null_stays_null(self):
        """tipo_doc nulo continua nulo (nao vira "NAN"/"NONE") e recebe hot=0; strip/upper nos demais."""
        first_auto = next(iter(features.DOC_AUTO))
        df = pd.DataFrame({"tipo_doc": pd.Categorical([None, f" {first_auto.lower()} ", np.nan])})
        out = features._add_tipo_doc_hot(df.copy())
        self.assertTrue(pd.isna(out.loc[0, "tipo_doc"]))
        self.assertTrue(pd.isna(out.loc[2, "tipo_doc"]))
        self.assertEqual(out.loc[1, "tipo_doc"], first_auto.upper())
        self.assertEqual(out["tipo_doc_hot"].tolist(), [0, 1, 0])
        self.assertNotIn("NAN", out["tipo_doc"].dropna().tolist())

    def test_winsor_cuts_by_tipo_doc_and_apply(self):
        """Verifica que extremos sao clipados por grupo de tipo_doc."""
        df = pd.DataFrame(
            {
                "tipo_doc": ["AB", "AB", "AB", "AB", "RP", "RP", "RP", "RP"],
                "mont_mi": [1.0, 2.0, 3.0, 1000.0, 10.0, 11.0, 12.0, 13.0],
            }
        )
        cuts = features._winsor_cuts_by_tipo_doc(df, lower_quantile=0.25, upper_quantile=0.75)
        out, n_fallback = features._apply_winsor_cuts(df, cuts)
        self.assertEqual(n_fallback, 0)
        self.assertLess(_as_float(out.loc[3]), _as_float(df.loc[3, "mont_mi"]))
        self.assertAlmostEqual(_as_float(out.loc[4]), 10.75, places=4)
        self.assertEqual(sorted(cuts["by_tipo_doc"]), ["AB", "RP"])

    def test_winsor_auto_tipo_doc_is_own_group_and_unknown_uses_global(self):
        """tipo_doc 'AUTO' (nulo/vazio normalizado por _tipo_doc_key) forma grupo proprio; tipo_doc novo usa o corte global."""
        train = pd.DataFrame(
            {
                "tipo_doc": features._tipo_doc_key(pd.Series(["RP"] * 4 + [None, "", " ", None])),
                "mont_mi": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
            }
        )
        cuts = features._winsor_cuts_by_tipo_doc(train, lower_quantile=0.0, upper_quantile=1.0)
        self.assertEqual(set(cuts["by_tipo_doc"]), {"RP", "AUTO"})
        self.assertEqual(cuts["by_tipo_doc"]["AUTO"][:2], (10.0, 40.0))
        test = pd.DataFrame({"tipo_doc": ["AUTO", "ZZ", "RP"], "mont_mi": [100.0, 100.0, 100.0]})
        out, n_fallback = features._apply_winsor_cuts(test, cuts)
        self.assertEqual(out.tolist(), [40.0, 40.0, 4.0])  # AUTO -> grupo proprio; 'ZZ' -> global [1, 40]
        self.assertEqual(n_fallback, 1)

    def test_build_days_since_last_lookup(self):
        """Verifica calculo de dias_ultimo e marcador e_primeiro por grupo de conta e area."""
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "area_depto": ["A", "A", "A"],
                "destino": ["12345", "12345", "12345"],
                "data_lancto": ["2024-01-01", "2024-01-03", "2024-01-04"],
                "no_doc": ["d1", "d2", "d3"],
            }
        )
        out = features._build_days_since_last_lookup(df)
        out = out.sort_values("id").reset_index(drop=True)
        self.assertEqual(_as_int(out.loc[0, "e_primeiro"]), 1)
        self.assertTrue(pd.isna(out.loc[0, "dias_ultimo"]))
        self.assertEqual(_as_int(out.loc[1, "dias_ultimo"]), 2)
        self.assertEqual(_as_int(out.loc[2, "dias_ultimo"]), 1)

    def test_build_log1p_var_median_3m_lookup(self):
        """Variacao relativa a mediana SO do passado: 1a linha sem historico -> NaN; 20 vs mediana 10 -> log1p(1)."""
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "area_depto": ["A", "A"],
                "destino": ["12345", "12345"],
                "data_lancto": ["2024-01-01", "2024-01-02"],
                "no_doc": ["d1", "d2"],
                "mont_mi": [10.0, 20.0],
            }
        )
        out = features._build_log1p_var_median_3m_lookup(df).sort_values("id").reset_index(drop=True)
        self.assertTrue(np.isnan(_as_float(out.loc[0, "log1p_var_median_3m"])))
        self.assertAlmostEqual(_as_float(out.loc[1, "log1p_var_median_3m"]), math.log1p(1.0), places=12)

    def test_log1p_var_median_3m_excludes_own_row_and_same_day(self):
        """A propria linha e as da mesma data nao entram na mediana; valor igual a mediana -> 0; janela de 92 dias."""
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "area_depto": "A",
                "destino": "11111",
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-01", "2024-02-02", "2024-06-01"]),
                "no_doc": [1, 2, 3, 4, 5],
                "mont_mi": [100.0, 5.0, 1000.0, 100.0, 100.0],
            }
        )
        out = features._build_log1p_var_median_3m_lookup(df).set_index("id")["log1p_var_median_3m"]
        self.assertTrue(np.isnan(out[1]))  # sem historico
        self.assertAlmostEqual(out[2], -math.log1p(0.95), places=12)  # (5-100)/100
        self.assertAlmostEqual(out[3], math.log1p(9.0), places=12)  # (1000-100)/100: nao ve a linha 2 (mesma data)
        self.assertAlmostEqual(out[4], math.log1p((100.0 - 100.0) / 100.0), places=12)  # mediana(100, 5, 1000) = 100 -> 0
        self.assertTrue(np.isnan(out[5]))  # 01/06 fora da janela de 92 dias de todas as anteriores

    def test_evaluate_mad(self):
        """Verifica classificacao de MAD em OK, Aceitavel, Atencao e Atipico."""
        self.assertEqual(_benford._evaluate_mad(0.005, 1), "OK")
        self.assertEqual(_benford._evaluate_mad(0.010, 1), "Aceit\u00e1vel")
        self.assertEqual(_benford._evaluate_mad(0.014, 1), "Aten\u00e7\u00e3o")
        self.assertEqual(_benford._evaluate_mad(0.030, 1), "At\u00edpico")

    def test_save_standardization_ruler(self):
        """Verifica persistencia da regua com payload JSON esperado sem IO real."""
        m = mock_open()
        with patch("features.open", m), patch("features.json.dump") as dump_mock:
            features._save_standardization_ruler(Path("dummy.json"), 10.0, 2.0)
        payload = dump_mock.call_args[0][0]
        self.assertEqual(payload["feature"], "mont_mi_w")
        self.assertEqual(payload["mean"], 10.0)
        self.assertEqual(payload["std"], 2.0)

    def test_load_standardization_ruler(self):
        """Verifica leitura da regua retornando media e desvio padrao corretos."""
        content = json.dumps({"mean": 3.5, "std": 1.2})
        with patch("features.open", mock_open(read_data=content)):
            mean, std = features._load_standardization_ruler(Path("dummy.json"))
        self.assertAlmostEqual(mean, 3.5, places=4)
        self.assertAlmostEqual(std, 1.2, places=4)

    def test_save_iqr_dictionary(self):
        """Verifica que o dicionario IQR gera payload com linhas por conta e fallback global."""
        df = pd.DataFrame(
            {
                "destino": ["12345", "12346", "22345", "22346"],
                "tipo_doc": ["AB", "AB", "RP", "RP"],
                "area_depto": ["A", "A", "B", "B"],
                "mont_mi": [10.0, 20.0, -10.0, -20.0],
            }
        )
        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        self.assertEqual(payload["feature"], "mont_mi")
        self.assertIn("rows", payload)
        self.assertIn("rows_tipo_doc", payload)
        self.assertGreaterEqual(len(payload["rows"]), 2)
        self.assertGreaterEqual(len(payload["rows_tipo_doc"]), 2)

    def test_save_iqr_dictionary_raises_on_missing_columns(self):
        """Verifica que KeyError e lancado quando colunas obrigatorias estao ausentes."""
        df = pd.DataFrame({"irrelevant": [1, 2]})
        with self.assertRaises(KeyError):
            features._save_iqr_dictionary(Path("dummy.json"), df, 1.5)

    def test_load_data_with_mock_parquet(self):
        """Verifica que load_data lê um parquet e retorna DataFrame correto."""
        from unittest.mock import MagicMock
        fake_df = pd.DataFrame({"id": [1, 2], "emp": ["E1", "E2"]})
        fake_table = MagicMock()
        fake_table.to_pandas.return_value = fake_df
        fake_schema = MagicMock()
        fake_schema.names = ["id", "emp", "coluna_nao_usada"]
        with (
            patch("features.pq.read_schema", return_value=fake_schema),
            patch("features.pq.read_table", return_value=fake_table) as read_mock,
        ):
            result = features.load_data(Path("dummy.parquet"))
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["id", "emp"])
        # So as colunas de LOAD_COLUMNS presentes no arquivo sao pedidas ao pyarrow.
        self.assertEqual(read_mock.call_args.kwargs["columns"], ["id", "emp"])

    def test_load_data_real_parquet_selects_only_load_columns(self):
        """Verifica que load_data le apenas LOAD_COLUMNS de um parquet real."""
        import tempfile

        df = pd.DataFrame({c: [1, 2] for c in features.LOAD_COLUMNS})
        df["nome"] = ["x", "y"]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "raw.parquet"
            df.to_parquet(p)
            out = features.load_data(p)
        self.assertEqual(list(out.columns), features.LOAD_COLUMNS)

    def test_count_parquet_rows(self):
        """Verifica contagem de linhas pelo metadata e 0 para arquivo ausente."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "x.parquet"
            pd.DataFrame({"a": range(7)}).to_parquet(p)
            self.assertEqual(features._count_parquet_rows(p), 7)
            self.assertEqual(features._count_parquet_rows(Path(tmpdir) / "nao_existe.parquet"), 0)

    def test_fill_area_depto_keeps_category(self):
        """Verifica que area_depto category continua category, com vazio/nulo mapeado para AUTO."""
        df = pd.DataFrame({"area_depto": pd.Categorical(["FIN", "", "  ", None, "AUTO"])})
        out = features._fill_area_depto(df)
        self.assertIsInstance(out["area_depto"].dtype, pd.CategoricalDtype)
        self.assertEqual(out["area_depto"].astype(str).tolist(), ["FIN", "AUTO", "AUTO", "AUTO", "AUTO"])
        self.assertNotIn("", list(out["area_depto"].cat.categories))

    # ------------------------------------------------------------------
    # Testes de equivalencia contra as implementacoes anteriores (copiadas).
    # ------------------------------------------------------------------

    def _make_synthetic_ledger(self, seed: int = 3, n: int = 400) -> pd.DataFrame:
        """Base sintetica com datas duplicadas, grupos pequenos, NaN em mont_mi e ids unicos."""
        rng = np.random.default_rng(seed)
        dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
        df = pd.DataFrame(
            {
                "id": np.arange(1000, 1000 + n),
                "emp": ["E"] * n,
                "data_lancto": dates,
                "no_doc": rng.integers(1, 60, n),
                "destino": pd.Categorical(rng.choice(["11111", "12222", "23333", "24444", "31111", "45555", "49999"], n)),
                "mont_mi": np.round(rng.normal(0, 1000, n), 2),
                "tipo_doc": rng.choice(["AB", "RP", "D0"], n),
                "area_depto": pd.Categorical(rng.choice(["FIN", "OPS", "ADM"], n)),
            }
        )
        # grupo pequeno (1 linha), datas repetidas no mesmo grupo, NaN em mont_mi
        df.loc[0, "destino"] = "49999"
        df.loc[[5, 6, 7], "data_lancto"] = pd.Timestamp("2024-03-01")
        df.loc[[5, 6, 7], "destino"] = "11111"
        df.loc[[5, 6, 7], "area_depto"] = "FIN"
        df.loc[[6, 7], "no_doc"] = 9
        df.loc[[10, 11], "mont_mi"] = np.nan
        df.loc[[20, 21], "mont_mi"] = 0.0
        df = features._fill_area_depto(df)
        return df

    @staticmethod
    def _reference_log1p_var_median_3m(df: pd.DataFrame) -> pd.Series:
        """Referencia por forca bruta: mediana de |mont_mi| das linhas do grupo e do MESMO SINAL com data em (t - 92 dias, t)."""
        dates = pd.to_datetime(df["data_lancto"])
        mont = pd.to_numeric(df["mont_mi"], errors="coerce").astype("float64")
        negative = (mont < 0.0).to_numpy()
        keys = df["area_depto"].astype(str) + "|" + df["destino"].astype(str)
        out = {}
        for pos in range(len(df)):
            same = (keys == keys.iloc[pos]).to_numpy() & (negative == negative[pos])
            delta = (dates.iloc[pos] - dates).dt.days.to_numpy()
            past = same & (delta > 0) & (delta < 92)
            hist = mont[past].dropna().abs()
            med = float(np.median(hist.to_numpy())) if len(hist) else float("nan")
            value = abs(float(mont.iloc[pos]))
            if not np.isfinite(med) or med == 0.0:
                out[df["id"].iloc[pos]] = float("nan")
                continue
            r = (value - med) / med
            out[df["id"].iloc[pos]] = float(np.sign(r) * np.log1p(abs(r)))
        return pd.Series(out)

    @staticmethod
    def _rolling_reference_log1p_var_median_3m(df: pd.DataFrame) -> pd.Series:
        """Implementacao direta com groupby(grupo, sinal).rolling("92D", closed="neither").median() sobre |mont_mi|."""
        ref = df[["id", "area_depto", "destino", "data_lancto", "no_doc", "mont_mi"]].copy()
        ref["data_lancto"] = features._parse_dates(ref["data_lancto"])
        ref["mont_mi"] = pd.to_numeric(ref["mont_mi"], errors="coerce").astype("float64")
        ref["neg"] = (ref["mont_mi"] < 0.0).astype("int8")
        ref["abs_mont"] = ref["mont_mi"].abs()
        ref = ref.sort_values(features.LOOKUP_KEYS + ["neg", "data_lancto", "no_doc", "id"], kind="mergesort")
        rolled = (
            ref.groupby(features.LOOKUP_KEYS + ["neg"], dropna=False, sort=False, observed=True)[["data_lancto", "abs_mont"]]
            .rolling(window="92D", on="data_lancto", closed="neither", min_periods=1)
            .median()
        )
        med = rolled["abs_mont"].droplevel(list(range(len(features.LOOKUP_KEYS) + 1))).reindex(ref.index).to_numpy()
        denom = np.where(med == 0.0, np.nan, med)
        r = (ref["abs_mont"].to_numpy() - med) / denom
        return pd.Series(np.sign(r) * np.log1p(np.abs(r)), index=ref["id"].to_numpy())

    def test_log1p_var_median_3m_lookup_matches_bruteforce_reference(self):
        """Mediana por sinal/|mont_mi| com janela vetorizada reproduz a forca bruta (datas duplicadas, NaN, zeros e sinais mistos)."""
        df = self._make_synthetic_ledger()
        self.assertTrue((df["mont_mi"] < 0).any() and (df["mont_mi"] > 0).any())
        new = features._build_log1p_var_median_3m_lookup(df).set_index("id")["log1p_var_median_3m"].sort_index()
        ref = self._reference_log1p_var_median_3m(df).sort_index()
        self.assertEqual(new.index.tolist(), ref.index.tolist())
        np.testing.assert_allclose(new.to_numpy(), ref.to_numpy(), rtol=1e-12, atol=0, equal_nan=True)
        # NaN de mont_mi permanece NaN na feature
        self.assertTrue(np.isnan(new.loc[[1010, 1011]]).all())

    def test_log1p_var_median_3m_bitwise_equal_to_groupby_rolling(self):
        """Item 32: limites por searchsorted + Series.rolling(BaseIndexer).median == groupby.rolling por (grupo, sinal), bit a bit."""
        df = self._make_synthetic_ledger(n=3000, seed=11)
        new = features._build_log1p_var_median_3m_lookup(df).set_index("id")["log1p_var_median_3m"].sort_index()
        ref = self._rolling_reference_log1p_var_median_3m(df).sort_index()
        self.assertEqual(new.index.tolist(), ref.index.tolist())
        a, b = new.to_numpy(dtype=np.float64), ref.to_numpy(dtype=np.float64)
        self.assertTrue(np.array_equal(np.isnan(a), np.isnan(b)))
        self.assertTrue(np.array_equal(a[~np.isnan(a)].view(np.int64), b[~np.isnan(b)].view(np.int64)))

    def test_shared_sort_gives_same_lookups(self):
        """main() ordena uma vez e compartilha: resultado identico ao de cada lookup ordenando sozinho."""
        df = self._make_synthetic_ledger()
        ref = features._sorted_lookup_frame(df)
        pd.testing.assert_frame_equal(
            features._build_days_since_last_lookup(df, ref=ref), features._build_days_since_last_lookup(df)
        )
        pd.testing.assert_frame_equal(
            features._build_log1p_var_median_3m_lookup(df, ref=ref), features._build_log1p_var_median_3m_lookup(df)
        )

    def test_log1p_var_median_3m_mixed_signs_no_blowup(self):
        """Item 11 (t05): debito/credito nao se misturam; M ~ 0 com sinal nao explode e M = 0 nao vira NaN."""

        def case(hist, x):
            d = pd.DataFrame(
                {
                    "id": range(1, len(hist) + 2),
                    "area_depto": "A/B",
                    "destino": "21111",
                    "data_lancto": pd.to_datetime(["2024-03-01"] * len(hist) + ["2024-03-10"]),
                    "no_doc": range(len(hist) + 1),
                    "mont_mi": list(hist) + [x],
                }
            )
            return float(features._build_log1p_var_median_3m_lookup(d).set_index("id")["log1p_var_median_3m"].loc[len(hist) + 1])

        # antes: M = mediana com sinal = 0 -> NaN; 0.01 -> 11.5; 1 -> 6.9; -1000 -> 1.10
        self.assertEqual(case([-1000.0, 1000.0], 1000.0), 0.0)
        self.assertAlmostEqual(case([-1000.0, 1000.02], 1000.0), -math.log1p(0.02 / 1000.02), places=12)
        self.assertAlmostEqual(case([-1000.0, 1002.0], 1000.0), -math.log1p(2.0 / 1002.0), places=12)
        self.assertEqual(case([-1000.0, 1000.0, 1000.0], 1000.0), 0.0)
        self.assertEqual(case([-1000.0, -1000.0, 1000.0], 1000.0), 0.0)
        # credito comparado com creditos pelo modulo: -2000 vs mediana |credito| 1000 -> log1p(1)
        self.assertAlmostEqual(case([-1000.0, 1.0, 1.0, 1.0], -2000.0), math.log1p(1.0), places=12)
        # sem historico do mesmo sinal -> NaN; historico do mesmo sinal todo zero (M = 0) -> NaN
        self.assertTrue(math.isnan(case([1000.0, 2000.0], -5.0)))
        self.assertTrue(math.isnan(case([0.0, 0.0], 5.0)))
        # zero conta como debito (regra do dict_iqr: >= 0): 0 vs mediana 100 -> -log1p(1)
        self.assertAlmostEqual(case([100.0, -7.0], 0.0), -math.log1p(1.0), places=12)

    def test_lookups_independent_of_read_order(self):
        """Mesmo documento com 3 linhas na mesma conta/data: resultados identicos para qualquer ordem de leitura."""
        base = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "area_depto": "A",
                "destino": "11111",
                "data_lancto": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-01", "2024-02-01"]),
                "no_doc": [10, 20, 20, 20],
                "mont_mi": [100.0, 5.0, 1000.0, 50.0],
            }
        )
        results = []
        for order in ([0, 1, 2, 3], [0, 3, 2, 1], [3, 2, 1, 0]):
            df = base.iloc[order].reset_index(drop=True)
            d = features._build_days_since_last_lookup(df)
            v = features._build_log1p_var_median_3m_lookup(df)
            r = df[["id"]].join(d[["dias_ultimo", "e_primeiro"]]).join(v[["log1p_var_median_3m"]]).sort_values("id")
            results.append(r.reset_index(drop=True))
        for other in results[1:]:
            pd.testing.assert_frame_equal(results[0], other)
        # desempate por id: id 2 recebe o intervalo; ids 3 e 4 (mesma data) recebem 0
        self.assertEqual(results[0]["dias_ultimo"].tolist(), [pd.NA, 31, 0, 0])

    def test_lookup_alignment_matches_merge_by_id(self):
        """Verifica que anexar lookups por indice equivale ao merge left por id."""
        df = self._make_synthetic_ledger()
        dias_lookup = features._build_days_since_last_lookup(df)
        var_lookup = features._build_log1p_var_median_3m_lookup(df)
        mask = df["data_lancto"] >= pd.Timestamp("2024-06-01")

        old = df.loc[mask].reset_index(drop=True)
        old = old.merge(dias_lookup, on="id", how="left")
        old = old.merge(var_lookup, on="id", how="left")

        new = df.loc[mask]
        new = features._attach_lookup(new, dias_lookup, ["dias_ultimo", "e_primeiro"])
        new = features._attach_lookup(new, var_lookup, ["log1p_var_median_3m"])
        new = new.reset_index(drop=True)

        self.assertEqual(list(new.columns), list(old.columns))
        self.assertEqual(new["id"].tolist(), old["id"].tolist())
        pd.testing.assert_series_equal(new["dias_ultimo"].astype("Int64"), old["dias_ultimo"].astype("Int64"))
        pd.testing.assert_series_equal(new["e_primeiro"].astype("Int64"), old["e_primeiro"].astype("Int64"))
        np.testing.assert_array_equal(
            new["log1p_var_median_3m"].to_numpy(dtype=np.float64),
            old["log1p_var_median_3m"].to_numpy(dtype=np.float64),
        )

    def test_temporal_holdout_cutoff(self):
        """Verifica cutoff = END_TRAIN - N meses (alinhado a fim de mes quando END_TRAIN e fim de mes) e erro para N < 1."""
        self.assertEqual(features._temporal_holdout_cutoff("2025-12-31", 3), pd.Timestamp("2025-09-30"))
        self.assertEqual(features._temporal_holdout_cutoff("2025-06-30", 1), pd.Timestamp("2025-05-31"))
        self.assertEqual(features._temporal_holdout_cutoff("2024-03-31", 1), pd.Timestamp("2024-02-29"))
        self.assertEqual(features._temporal_holdout_cutoff("2025-06-15", 1), pd.Timestamp("2025-05-15"))
        with self.assertRaises(ValueError):
            features._temporal_holdout_cutoff("2025-12-31", 0)

    def test_temporal_split_mask_boundary(self):
        """Verifica fronteira: data == cutoff vai para treino; data > cutoff vai para teste."""
        cutoff = pd.Timestamp("2025-09-30")
        dates = pd.Series(pd.to_datetime(["2025-01-15", "2025-09-29", "2025-09-30", "2025-10-01", "2025-12-31"]))
        mask = features._temporal_split_mask(dates, cutoff)
        self.assertEqual(mask.tolist(), [False, False, False, True, True])

    def test_temporal_split_mask_accepts_strings(self):
        """Verifica que datas em texto sao convertidas antes da comparacao."""
        mask = features._temporal_split_mask(pd.Series(["2025-09-30", "2025-10-01"]), pd.Timestamp("2025-09-30"))
        self.assertEqual(mask.tolist(), [False, True])

    def test_temporal_split_mask_empty_test_raises(self):
        """Verifica ValueError claro quando nao ha linhas depois do cutoff."""
        dates = pd.Series(pd.to_datetime(["2025-01-01", "2025-09-30"]))
        with self.assertRaisesRegex(ValueError, "painel_test=0"):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_temporal_split_mask_empty_train_raises(self):
        """Verifica ValueError claro quando todas as linhas estao depois do cutoff."""
        dates = pd.Series(pd.to_datetime(["2025-10-01", "2025-12-31"]))
        with self.assertRaisesRegex(ValueError, "painel_train=0"):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_temporal_split_mask_null_date_raises(self):
        """Verifica ValueError quando data_lancto tem nulo."""
        dates = pd.Series(pd.to_datetime(["2025-01-01", None, "2025-12-31"]))
        with self.assertRaises(ValueError):
            features._temporal_split_mask(dates, pd.Timestamp("2025-09-30"))

    def test_build_train_temporal_split_and_ruler_on_train_only(self):
        """Verifica painel_test = ultimos meses, painel_train = anteriores e regua so no painel_train."""
        df = self._make_train_df()  # 20 fins de mes: 2020-01-31 .. 2021-08-31
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame({"id": ids, "dias_ultimo": [1] * len(ids), "e_primeiro": [0] * len(ids)})
        var_3m_lookup = pd.DataFrame({"id": ids, "log1p_var_median_3m": [0.0] * len(ids)})
        written: dict[str, pd.DataFrame] = {}

        def _capture(subset, out_path, label):
            written[label] = subset.copy()

        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2021-08-31"),
            patch("features.TEST_HOLDOUT_MONTHS", 3),
            patch("features._save_iqr_dictionary") as iqr_mock,
            patch("features._save_standardization_ruler") as ruler_mock,
            patch("features._write_panel", side_effect=_capture),
            patch("features.PROCESSED_DIR"),
        ):
            features.build_train(df, dias_lookup, var_3m_lookup)
        train_out = written["painel_train.parquet"]
        test_out = written["painel_test.parquet"]
        cutoff = pd.Timestamp("2021-05-31")
        self.assertEqual(len(train_out) + len(test_out), len(df))
        self.assertTrue((pd.to_datetime(train_out["data_lancto"]) <= cutoff).all())
        self.assertTrue((pd.to_datetime(test_out["data_lancto"]) > cutoff).all())
        self.assertEqual(len(test_out), 3)  # 2021-06, 2021-07, 2021-08
        # dict_iqr no periodo de treino inteiro (train + test).
        self.assertEqual(len(iqr_mock.call_args[0][1]), len(df))
        # cortes de winsorizacao e regua so no painel_train.
        _path, mean, std, _cuts = ruler_mock.call_args[0]
        train_rows = df.loc[pd.to_datetime(df["data_lancto"]) <= cutoff]
        cuts = features._winsor_cuts_by_tipo_doc(train_rows)
        expected, _ = features._apply_winsor_cuts(train_rows, cuts)
        self.assertAlmostEqual(mean, float(expected.mean()), places=10)
        self.assertAlmostEqual(std, float(expected.std(ddof=0)), places=10)
        # contrato de montante: mesma coluna mont_mi_z (bruta, regua do painel_train) no treino e no teste
        for panel in (train_out, test_out):
            self.assertEqual(list(panel.columns), features.TRAIN_COLS)
            np.testing.assert_allclose(panel["mont_mi_z"], (panel["mont_mi"] - mean) / std)
            np.testing.assert_allclose(panel["mont_mi_wz"], (panel["mont_mi_w"] - mean) / std)

    def test_build_train_empty_test_panel_raises(self):
        """Verifica erro claro quando o periodo de teste nao tem linhas."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame({"id": ids, "dias_ultimo": [1] * len(ids), "e_primeiro": [0] * len(ids)})
        var_3m_lookup = pd.DataFrame({"id": ids, "log1p_var_median_3m": [0.0] * len(ids)})
        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2020-06-30"),
            patch("features.TEST_HOLDOUT_MONTHS", 12),
            patch("features._save_iqr_dictionary"),
            patch("features._save_standardization_ruler"),
            patch("features._write_panel"),
            patch("features.PROCESSED_DIR"),
        ):
            with self.assertRaisesRegex(ValueError, "painel_train=0"):
                features.build_train(df, dias_lookup, var_3m_lookup)

    @staticmethod
    def _old_iqr_rows(df: pd.DataFrame, multiplier: float) -> tuple[list[dict], list[dict]]:
        """Implementacao anterior de _save_iqr_dictionary (lambda quantile + iterrows) copiada; coluna mont_mi_w."""
        ref = df[["tipo_doc", "destino", "area_depto", "mont_mi_w"]].copy()
        ref["destino"] = ref["destino"].astype(str)
        ref["tipo_doc"] = ref["tipo_doc"].astype(str)
        ref["area_depto"] = ref["area_depto"].astype(str)
        ref["mont_mi_w"] = pd.to_numeric(ref["mont_mi_w"], errors="coerce")
        ref = ref.dropna(subset=["mont_mi_w"])
        ref["sign"] = ref["mont_mi_w"].apply(lambda x: "positive" if x >= 0 else "negative")

        grouped = ref.groupby(["destino", "area_depto", "sign"], dropna=False, observed=False)["mont_mi_w"]
        stats_df = grouped.agg(
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            avg="mean",
            median="median",
        ).reset_index()
        stats_df["iqr"] = stats_df["q3"] - stats_df["q1"]
        stats_df["lower_bound"] = stats_df["q1"] - (float(multiplier) * stats_df["iqr"])
        stats_df["upper_bound"] = stats_df["q3"] + (float(multiplier) * stats_df["iqr"])

        grouped_1d = ref.groupby(["tipo_doc", "sign"], dropna=False, observed=False)["mont_mi_w"]
        stats_1d_df = grouped_1d.agg(
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            avg="mean",
            median="median",
        ).reset_index()
        stats_1d_df["iqr"] = stats_1d_df["q3"] - stats_1d_df["q1"]
        stats_1d_df["lower_bound"] = stats_1d_df["q1"] - (float(multiplier) * stats_1d_df["iqr"])
        stats_1d_df["upper_bound"] = stats_1d_df["q3"] + (float(multiplier) * stats_1d_df["iqr"])

        rows = [
            {
                "destino": row["destino"],
                "area_depto": row["area_depto"],
                "sign": row["sign"],
                "iqr": float(row["iqr"]),
                "lower_bound": float(row["lower_bound"]),
                "upper_bound": float(row["upper_bound"]),
                "avg": float(row["avg"]),
                "median": float(row["median"]),
            }
            for _, row in stats_df.iterrows()
        ]
        rows_1d = [
            {
                "tipo_doc": row["tipo_doc"],
                "sign": row["sign"],
                "iqr": float(row["iqr"]),
                "lower_bound": float(row["lower_bound"]),
                "upper_bound": float(row["upper_bound"]),
                "avg": float(row["avg"]),
                "median": float(row["median"]),
            }
            for _, row in stats_1d_df.iterrows()
        ]
        return rows, rows_1d

    def test_save_iqr_dictionary_matches_old_implementation(self):
        """Verifica linhas e valores identicos ao dict_iqr anterior (aplicado ao mont_mi bruto); chaves n, q1, q3."""
        df = self._make_synthetic_ledger()
        df = df.dropna(subset=["mont_mi"]).reset_index(drop=True)
        old_rows, old_rows_1d = self._old_iqr_rows(df.assign(mont_mi_w=df["mont_mi"]), 3.0)

        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        self.assertFalse(dump_mock.call_args.kwargs["allow_nan"])

        def _key(row: dict, cols: list[str]) -> tuple:
            return tuple(row[c] for c in cols)

        for new_rows, old, cols in (
            (payload["rows"], old_rows, ["destino", "area_depto", "sign"]),
            (payload["rows_tipo_doc"], old_rows_1d, ["tipo_doc", "sign"]),
        ):
            self.assertEqual(len(new_rows), len(old))
            old_by_key = {_key(r, cols): r for r in old}
            self.assertEqual(sorted(_key(r, cols) for r in new_rows), sorted(old_by_key))
            for row in new_rows:
                ref = old_by_key[_key(row, cols)]
                for field in ("iqr", "lower_bound", "upper_bound", "avg", "median"):
                    self.assertEqual(row[field], ref[field], msg=f"{cols} {field}")
                    self.assertIsInstance(row[field], float)
                self.assertIsInstance(row["n"], int)
                self.assertGreaterEqual(row["n"], 1)
                self.assertEqual(row["iqr"], row["q3"] - row["q1"])
        # n por linha soma o total de linhas validas
        self.assertEqual(sum(r["n"] for r in payload["rows"]), len(df))
        self.assertEqual(sum(r["n"] for r in payload["rows_tipo_doc"]), len(df))

    def test_save_iqr_dictionary_na_key_is_json_null(self):
        """Verifica que destino ausente gera chave null (nao 'nan'); tipo_doc chega normalizado (AUTO)."""
        df = pd.DataFrame(
            {
                "destino": pd.array(["12345", "12345", None, None], dtype="string"),
                "tipo_doc": features._tipo_doc_key(pd.Series(["ab", "AB", None, ""])),
                "area_depto": ["A", "A", "B", "B"],
                "mont_mi": [10.0, 20.0, -10.0, -20.0],
            }
        )
        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        payload = dump_mock.call_args[0][0]
        keys_5d = {r["destino"] for r in payload["rows"]}
        keys_1d = {r["tipo_doc"] for r in payload["rows_tipo_doc"]}
        self.assertEqual(keys_5d, {"12345", None})
        self.assertEqual(keys_1d, {"AB", "AUTO"})
        json.dumps(payload, allow_nan=False)

    def test_main_score_only_runs_only_build_score(self):
        """Verifica que main(score_only=True) nao chama build_train e nao recalcula ruler/dict_iqr."""
        from unittest.mock import MagicMock as MM
        fake_df, users_df = self._as_raw_payments(self._make_train_df())
        fake_dias = pd.DataFrame({"id": fake_df["id"], "dias_ultimo": [None] * len(fake_df), "e_primeiro": [1] * len(fake_df)})
        fake_var = pd.DataFrame({"id": fake_df["id"], "log1p_var_median_3m": [0.0] * len(fake_df)})
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.log_execution_event") as log_mock,
            patch("features.load_data", return_value=fake_df),
            patch("features._load_base_users", return_value=users_df),
            patch("features._file_sha256", return_value="sha_teste"),
            patch("features._build_days_since_last_lookup", return_value=fake_dias),
            patch("features._build_log1p_var_median_3m_lookup", return_value=fake_var),
            patch("features.build_train") as build_train_mock,
            patch("features.build_score", return_value=Path("score.parquet")) as build_score_mock,
            patch("features._save_iqr_dictionary") as iqr_mock,
            patch("features._save_standardization_ruler") as ruler_mock,
            patch("features._count_parquet_rows", return_value=1),
            patch("features.RULER_PATH") as ruler_path,
        ):
            ruler_path.exists.return_value = True
            features.main(score_only=True)
        build_train_mock.assert_not_called()
        build_score_mock.assert_called_once()
        iqr_mock.assert_not_called()
        ruler_mock.assert_not_called()
        # So as etapas numeradas do pipeline (os eventos auxiliares de _log_event, como o de base_users, ficam fora).
        steps = [c.kwargs["process_step"] for c in log_mock.call_args_list if "/4 - " in c.kwargs["process_step"]]
        self.assertEqual(len(steps), 4)
        self.assertTrue(steps[-1].startswith("4/4 - gerar score (score-only)"))

    def test_main_score_only_raises_when_ruler_missing(self):
        """Verifica erro claro no modo score-only sem ruler.json."""
        from unittest.mock import MagicMock as MM
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.load_data") as load_mock,
            patch("features.RULER_PATH") as ruler_path,
            patch("features.log_execution_event"),
        ):
            ruler_path.exists.return_value = False
            with self.assertRaises(FileNotFoundError):
                features.main(score_only=True)
        load_mock.assert_not_called()

    @staticmethod
    def _as_raw_payments(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Converte um painel sintetico no formato de base_pagamentos_raw e na base_users correspondente.

        mont_mi vai em valor absoluto com o sinal em natureza (1 = negativo) e area_depto sai do
        parquet: cada area vira o usuario "U_<area>" com vigencia unica cobrindo todas as datas,
        de modo que main() reconstrua exatamente o mesmo mont_mi e a mesma area_depto.
        """
        raw_df = df.drop(columns=["area_depto"]).copy()
        mont = pd.to_numeric(df["mont_mi"], errors="coerce")
        raw_df["natureza"] = (mont < 0).astype("int64").to_numpy()
        raw_df["mont_mi"] = mont.abs().to_numpy()
        raw_df["user2"] = ("U_" + df["area_depto"].astype(str)).to_numpy()
        areas = sorted(df["area_depto"].astype(str).unique().tolist())
        users_df = pd.DataFrame(
            {
                "userid": pd.Series([f"U_{a}" for a in areas], dtype="string"),
                "area_depto": pd.Series(areas, dtype="string"),
                "valid_until": pd.to_datetime(["2099-12-31"] * len(areas)),
            }
        )
        return raw_df, users_df

    def _make_train_df(self):
        """Cria um DataFrame de treino minimo compativel com build_train."""
        n = 20
        return pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "emp": ["E"] * n,
                "data_lancto": pd.date_range("2020-01-01", periods=n, freq="ME"),
                "no_doc": [str(i) for i in range(n)],
                "destino": (["10001"] * 10) + (["20001"] * 10),
                "mont_mi": [float(10 + i) for i in range(n)],
                "tipo_doc": ["AB"] * n,
                "area_depto": ["A"] * n,
            }
        )

    def test_build_train_runs_without_io(self):
        """Verifica que build_train retorna Path sem gravar arquivos reais."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame(
            {"id": ids, "dias_ultimo": [None] + [1] * (len(ids) - 1), "e_primeiro": [1] + [0] * (len(ids) - 1)}
        )
        var_3m_lookup = pd.DataFrame(
            {"id": ids, "log1p_var_median_3m": [0.0] * len(ids)}
        )
        with (
            patch("features.START_TRAIN", "2020-01-01"),
            patch("features.END_TRAIN", "2021-08-31"),
            patch("features._save_iqr_dictionary"),
            patch("features._save_standardization_ruler"),
            patch("features.pq.write_table"),
            patch("features.PROCESSED_DIR"),
            patch("features.PANEL_TRAIN_PATH", Path("train.parquet")),
            patch("features.PANEL_TEST_PATH", Path("test.parquet")),
        ):
            result = features.build_train(df, dias_lookup, var_3m_lookup)
        self.assertIsInstance(result, Path)

    def test_build_score_runs_without_io(self):
        """Verifica que build_score retorna Path sem gravar arquivos reais."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias_lookup = pd.DataFrame(
            {"id": ids, "dias_ultimo": [None] + [1] * (len(ids) - 1), "e_primeiro": [1] + [0] * (len(ids) - 1)}
        )
        var_3m_lookup = pd.DataFrame(
            {"id": ids, "log1p_var_median_3m": [0.0] * len(ids)}
        )
        with (
            patch("features.START_SCORE", "2020-01-01"),
            patch("features.END_SCORE", "2025-12-31"),
            patch("features._load_standardization_ruler", return_value=(10.0, 2.0)),
            patch("features.pq.write_table"),
            patch("features.PROCESSED_DIR"),
            patch("features.PANEL_SCORE_PATH", Path("score.parquet")),
        ):
            result = features.build_score(df, dias_lookup, var_3m_lookup)
        self.assertIsInstance(result, Path)

    def test_main_function(self):
        """Verifica execucao do pipeline main() com todas as dependencias mockadas."""
        from unittest.mock import MagicMock as MM
        fake_df, users_df = self._as_raw_payments(self._make_train_df())
        fake_dias = pd.DataFrame({"id": fake_df["id"], "dias_ultimo": [None] * len(fake_df), "e_primeiro": [1] * len(fake_df)})
        fake_var = pd.DataFrame({"id": fake_df["id"], "log1p_var_median_3m": [0.0] * len(fake_df)})
        with (
            patch("features.get_general_logger", return_value=MM()),
            patch("features.log_execution_event"),
            patch("features.load_data", return_value=fake_df),
            patch("features._load_base_users", return_value=users_df),
            patch("features._file_sha256", return_value="sha_teste"),
            patch("features._build_days_since_last_lookup", return_value=fake_dias),
            patch("features._build_log1p_var_median_3m_lookup", return_value=fake_var),
            patch("features.build_train", return_value=Path("train.parquet")),
            patch("features.build_score", return_value=Path("score.parquet")),
            patch("features._count_parquet_rows", return_value=1),
        ):
            features.main()


    # ------------------------------------------------------------------
    # Rodada 4: contrato de montante, vazamento, censura, datas e NaN.
    # ------------------------------------------------------------------

    @staticmethod
    def _make_ledger_with_history(n: int = 3000, seed: int = 1) -> pd.DataFrame:
        """Base de 2023-01-01 a 2026-04-30 (historico antes de START_TRAIN=2024-01-01 e periodo de score)."""
        rng = np.random.default_rng(seed)
        dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1216, n), unit="D")
        df = pd.DataFrame(
            {
                "id": np.arange(n),
                "emp": "E",
                "data_lancto": dates,
                "no_doc": rng.integers(0, n // 3, n),
                "destino": pd.Categorical(rng.choice(["11111", "12222", "21111", "31111"], n)),
                "mont_mi": np.exp(rng.normal(6, 1.5, n)) * rng.choice([-1.0, 1.0], n, p=[0.2, 0.8]),
                "tipo_doc": rng.choice(["AB", "RP"], n),
                "area_depto": pd.Categorical(rng.choice(["A", "B"], n)),
            }
        )
        return df

    def _run_build(self, df: pd.DataFrame, ruler_path: Path, score: bool = True) -> tuple[dict, MagicMock, MagicMock]:
        """Roda build_train (+ build_score) com IO capturado; devolve paineis, mock do dict_iqr e mock do log."""
        written: dict[str, pd.DataFrame] = {}
        dias = features._build_days_since_last_lookup(df)
        var = features._build_log1p_var_median_3m_lookup(df)
        with (
            patch("features.START_TRAIN", "2024-01-01"),
            patch("features.END_TRAIN", "2025-12-31"),
            patch("features.START_SCORE", "2026-04-01"),
            patch("features.END_SCORE", "2026-04-30"),
            patch("features.TEST_HOLDOUT_MONTHS", 3),
            patch("features.RULER_PATH", ruler_path),
            patch("features.PROCESSED_DIR"),
            patch("features._save_iqr_dictionary") as iqr_mock,
            patch("features.log_execution_event") as log_mock,
            patch("features._write_panel", side_effect=lambda sub, _p, label: written.__setitem__(label, sub.copy())),
        ):
            features.build_train(df, dias, var)
            if score:
                features.build_score(df, dias, var)
        return written, iqr_mock, log_mock

    # ------------------------------------------------------------------
    # Rodada 6: contexto do TCN no score (contrato C2) e ordenacao unica dos lookups.
    # ------------------------------------------------------------------

    def test_score_context_last_rows_before_start_score_per_tcn_group(self):
        """C2: ultimas TCN_CONTEXT_ROWS linhas (< START_SCORE, mont_mi nao nulo) de cada grupo do score, na ordem do TCN."""
        import tempfile

        df = self._make_ledger_with_history(n=6000, seed=4)
        df["emp"] = pd.Categorical(np.where(np.arange(len(df)) % 3 == 0, "E2", "E"))
        # empate na ultima data antes do score: desempate por id como str ("1000001" < "900001")
        last = pd.Timestamp("2026-03-31")
        tie = df.index[(df["destino"] == "11111") & (df["area_depto"] == "A") & (df["emp"] == "E")][:2]
        df.loc[tie, "data_lancto"] = last
        df.loc[tie, "id"] = [900001, 1000001]
        df.loc[tie, "mont_mi"] = 100.0
        df.loc[df.index.difference(tie)[5], "mont_mi"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            written, _, _ = self._run_build(df, Path(tmp) / "ruler.json")
        ctx, score = written["painel_score_context.parquet"], written["painel_score.parquet"]
        self.assertEqual(list(ctx.columns), features.SCORE_COLS)
        self.assertTrue((pd.to_datetime(ctx["data_lancto"]) < pd.Timestamp("2026-04-01")).all())
        self.assertFalse(ctx["mont_mi"].isna().any())
        keys = features.TCN_GROUP_KEYS
        str_keys = lambda f: f[keys].astype(str).apply(tuple, axis=1)
        self.assertTrue(set(str_keys(ctx)) <= set(str_keys(score)))
        # referencia direta: por grupo do score, ordena (data, id str) e pega as ultimas 23
        pre = df[(df["data_lancto"] < pd.Timestamp("2026-04-01")) & df["mont_mi"].notna()].copy()
        pre["_k"] = str_keys(pre)
        pre["_id"] = pre["id"].astype(str)
        pre = pre[pre["_k"].isin(set(str_keys(score)))]
        pre = pre.sort_values(["_k", "data_lancto", "_id"], kind="mergesort")
        expected = pre.groupby("_k", sort=False).tail(features.TCN_CONTEXT_ROWS)
        self.assertEqual(ctx["id"].tolist(), expected["id"].tolist())
        self.assertEqual(int(ctx.groupby(keys, observed=True).size().max()), features.TCN_CONTEXT_ROWS)
        tail = ctx[(ctx["destino"].astype(str) == "11111") & (ctx["area_depto"] == "A") & (ctx["emp"].astype(str) == "E")]
        tail_ids = tail["id"].tolist()
        self.assertLess(tail_ids.index(1000001), tail_ids.index(900001))

    def test_score_context_same_calculations_as_painel_score(self):
        """C2: as linhas de contexto sao identicas as que o painel_score teria (lookups, mont_mi_z, datas, tipo_doc_hot)."""
        import tempfile

        df = self._make_ledger_with_history(n=4000, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            ruler = Path(tmp) / "ruler.json"
            written, _, _ = self._run_build(df, ruler)
            dias = features._build_days_since_last_lookup(df)
            var = features._build_log1p_var_median_3m_lookup(df)
            wide: dict[str, pd.DataFrame] = {}
            with (
                patch("features.START_SCORE", "2022-01-01"),
                patch("features.END_SCORE", "2026-03-31"),
                patch("features.RULER_PATH", ruler),
                patch("features.PROCESSED_DIR"),
                patch("features.log_execution_event"),
                patch("features._write_panel", side_effect=lambda sub, _p, label: wide.__setitem__(label, sub.copy())),
            ):
                features.build_score(df, dias, var)
        ctx = written["painel_score_context.parquet"].reset_index(drop=True)
        ref = wide["painel_score.parquet"].set_index("id").loc[ctx["id"]].reset_index()
        self.assertGreater(len(ctx), 0)
        pd.testing.assert_frame_equal(ctx, ref[features.SCORE_COLS], check_dtype=False, check_categorical=False)

    def test_score_context_empty_when_no_history(self):
        """Sem linhas antes de START_SCORE: contexto vazio com as colunas do painel_score."""
        df = self._make_train_df()
        ids = df["id"].tolist()
        dias = pd.DataFrame({"id": ids, "dias_ultimo": [None] + [1] * (len(ids) - 1), "e_primeiro": [1] + [0] * (len(ids) - 1)})
        var = pd.DataFrame({"id": ids, "log1p_var_median_3m": [0.0] * len(ids)})
        written: dict[str, pd.DataFrame] = {}
        with (
            patch("features.START_SCORE", "2020-01-01"),
            patch("features.END_SCORE", "2025-12-31"),
            patch("features._load_standardization_ruler", return_value=(10.0, 2.0)),
            patch("features.PROCESSED_DIR"),
            patch("features.log_execution_event"),
            patch("features._write_panel", side_effect=lambda sub, _p, label: written.__setitem__(label, sub.copy())),
        ):
            features.build_score(df, dias, var)
        ctx = written["painel_score_context.parquet"]
        self.assertEqual(len(ctx), 0)
        self.assertEqual(list(ctx.columns), features.SCORE_COLS)

    def test_main_writes_score_context_in_both_modes(self):
        """C2: main() normal e --score-only gravam painel_score_context.parquet; a ordenacao dos lookups e feita uma vez."""
        import tempfile

        df, users_df = self._as_raw_payments(self._make_ledger_with_history(n=2000, seed=6))
        for score_only in (False, True):
            written: dict[str, pd.DataFrame] = {}
            with tempfile.TemporaryDirectory() as tmp:
                ruler = Path(tmp) / "ruler.json"
                features._save_standardization_ruler(ruler, 0.0, 1.0)
                with (
                    patch("features.START_TRAIN", "2024-01-01"),
                    patch("features.END_TRAIN", "2025-12-31"),
                    patch("features.START_SCORE", "2026-04-01"),
                    patch("features.END_SCORE", "2026-04-30"),
                    patch("features.TEST_HOLDOUT_MONTHS", 3),
                    patch("features.RULER_PATH", ruler),
                    patch("features.PROCESSED_DIR"),
                    patch("features.load_data", return_value=df.copy()),
                    patch("features._load_base_users", return_value=users_df),
                    patch("features._file_sha256", return_value="sha_teste"),
                    patch("features._save_iqr_dictionary"),
                    patch("features.log_execution_event"),
                    patch("features._count_parquet_rows", return_value=0),
                    patch("features._sorted_lookup_frame", wraps=features._sorted_lookup_frame) as sort_mock,
                    patch("features._write_panel", side_effect=lambda sub, _p, label: written.__setitem__(label, sub.copy())),
                ):
                    features.main(score_only=score_only)
            self.assertEqual(sort_mock.call_count, 1)
            self.assertIn("painel_score_context.parquet", written)
            self.assertGreater(len(written["painel_score_context.parquet"]), 0)
            self.assertEqual("painel_train.parquet" in written, not score_only)

    def test_winsorization_fit_only_on_painel_train(self):
        """Multiplicar os valores do periodo de teste por 50 nao altera mont_mi_w do painel_train nem a regua."""
        import tempfile

        outs = {}
        for scale in (1.0, 50.0):
            df = self._make_ledger_with_history()
            test_period = df["data_lancto"] > pd.Timestamp("2025-09-30")
            df.loc[test_period, "mont_mi"] *= scale
            with tempfile.TemporaryDirectory() as tmp:
                ruler = Path(tmp) / "ruler.json"
                written, _, _ = self._run_build(df, ruler, score=False)
                outs[scale] = (written["painel_train.parquet"], json.loads(ruler.read_text(encoding="utf-8")))
        (tr1, r1), (tr50, r50) = outs[1.0], outs[50.0]
        pd.testing.assert_series_equal(tr1["mont_mi_w"], tr50["mont_mi_w"])
        self.assertEqual((r1["mean"], r1["std"]), (r50["mean"], r50["std"]))
        self.assertEqual(r1["winsorization"], r50["winsorization"])
        self.assertEqual(r1["fit_panel"], "painel_train")

    def test_amount_contract_same_column_train_test_score(self):
        """mont_mi e mont_mi_z (bruto, mesma regua do painel_train) existem nos tres paineis com a mesma formula."""
        import tempfile

        df = self._make_ledger_with_history()
        with tempfile.TemporaryDirectory() as tmp:
            ruler_path = Path(tmp) / "ruler.json"
            written, _, _ = self._run_build(df, ruler_path)
            ruler = json.loads(ruler_path.read_text(encoding="utf-8"))
        train, test, score = written["painel_train.parquet"], written["painel_test.parquet"], written["painel_score.parquet"]
        self.assertEqual(list(train.columns), features.TRAIN_COLS)
        self.assertEqual(list(test.columns), features.TRAIN_COLS)
        self.assertEqual(list(score.columns), features.SCORE_COLS)
        self.assertEqual(set(score.columns) - set(train.columns), set())
        mean, std = ruler["mean"], ruler["std"]
        self.assertAlmostEqual(mean, float(train["mont_mi_w"].mean()), places=8)
        for panel in (train, test, score):
            np.testing.assert_allclose(panel["mont_mi_z"], (panel["mont_mi"] - mean) / std)
        # o treino ve as caudas naturais: mont_mi_z do treino passa do maximo winsorizado
        self.assertGreater(train["mont_mi_z"].max(), train["mont_mi_wz"].max())

    def test_history_before_start_train_feeds_lookups_but_not_panels(self):
        """Linhas anteriores a START_TRAIN ficam fora dos paineis, mas evitam e_primeiro=1 censurado em jan/2024."""
        import tempfile

        df = self._make_ledger_with_history()
        with tempfile.TemporaryDirectory() as tmp:
            written, iqr_mock, _ = self._run_build(df, Path(tmp) / "ruler.json")
        train = written["painel_train.parquet"]
        self.assertGreaterEqual(pd.to_datetime(train["data_lancto"]).min(), pd.Timestamp("2024-01-01"))
        self.assertGreaterEqual(pd.to_datetime(iqr_mock.call_args[0][1]["data_lancto"]).min(), pd.Timestamp("2024-01-01"))
        jan = train[pd.to_datetime(train["data_lancto"]) < pd.Timestamp("2024-02-01")]
        # com historico, ha no maximo 1 "primeiro" por grupo (area_depto, destino) em toda a base
        self.assertEqual(int(jan["e_primeiro"].sum()), 0)
        without_history = df[df["data_lancto"] >= pd.Timestamp("2024-01-01")].reset_index(drop=True)
        with tempfile.TemporaryDirectory() as tmp:
            censored, _, _ = self._run_build(without_history, Path(tmp) / "ruler.json", score=False)
        cjan = censored["painel_train.parquet"]
        cjan = cjan[pd.to_datetime(cjan["data_lancto"]) < pd.Timestamp("2024-02-01")]
        self.assertGreater(int(cjan["e_primeiro"].sum()), 0)

    def test_check_history_coverage_warns_without_history(self):
        """Base sem linhas anteriores a START_TRAIN gera aviso (print + evento JSON)."""
        df = pd.DataFrame({"data_lancto": pd.to_datetime(["2024-01-05", "2024-02-01"])})
        with patch("features.START_TRAIN", "2024-01-01"), patch("features.log_execution_event") as log_mock:
            n = features._check_history_coverage(df)
        self.assertEqual(n, 0)
        self.assertIn("aviso", log_mock.call_args.kwargs["result"])
        df2 = pd.DataFrame({"data_lancto": pd.to_datetime(["2023-06-05", "2024-02-01"])})
        with patch("features.START_TRAIN", "2024-01-01"), patch("features.log_execution_event") as log_mock:
            self.assertEqual(features._check_history_coverage(df2), 1)
        log_mock.assert_not_called()

    def test_missing_amount_dropped_and_logged_in_train_and_score(self):
        """mont_mi nulo: mesma politica no treino e no score (linha descartada e contagem logada nos dois)."""
        import tempfile

        df = self._make_ledger_with_history()
        train_nan = df.index[(df["data_lancto"] >= pd.Timestamp("2024-02-01")) & (df["data_lancto"] < pd.Timestamp("2024-03-01"))][:7]
        score_nan = df.index[df["data_lancto"] >= pd.Timestamp("2026-04-01")][:3]
        df.loc[train_nan.union(score_nan), "mont_mi"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            written, _, log_mock = self._run_build(df, Path(tmp) / "ruler.json")
        for label in ("painel_train.parquet", "painel_test.parquet", "painel_score.parquet"):
            self.assertFalse(written[label]["mont_mi"].isna().any(), label)
            self.assertFalse(written[label]["mont_mi_z"].isna().any(), label)
        self.assertFalse(written["painel_score.parquet"]["id"].isin(df.loc[score_nan, "id"]).any())
        warnings = [c.kwargs for c in log_mock.call_args_list if "mont_mi nulo" in c.kwargs["process_step"]]
        self.assertEqual(len(warnings), 2)
        self.assertIn("7 linha(s)", warnings[0]["result"]["aviso"])
        self.assertIn("3 linha(s)", warnings[1]["result"]["aviso"])

    def test_validate_dates_accepts_date_and_datetime_text(self):
        """data_lancto em "YYYY-MM-DD" e "YYYY-MM-DD HH:MM:SS" (misturados) vira data normalizada."""
        df = pd.DataFrame({"id": [1, 2, 3], "data_lancto": ["2024-01-01", "2024-01-02 13:45:00", "2024-01-03 00:00:00"]})
        out = features._validate_dates(df)
        self.assertEqual(out["data_lancto"].tolist(), list(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])))

    def test_validate_dates_raises_with_examples(self):
        """NaT remanescente gera ValueError citando ids/valores (stderr + evento JSON)."""
        df = pd.DataFrame({"id": [10, 11, 12], "data_lancto": ["2024-01-01", "31/12/2024", None]})
        with patch("features.log_execution_event") as log_mock, patch("sys.stderr"):
            with self.assertRaisesRegex(ValueError, r"2 linha\(s\).*id=11: '31/12/2024'.*id=12"):
                features._validate_dates(df)
        self.assertIn("erro", log_mock.call_args.kwargs["result"])

    def test_main_fails_on_invalid_date_before_lookups(self):
        """main() para na etapa 1 com data invalida, antes dos lookups (etapas 2 e 3)."""
        fake_df, _ = self._as_raw_payments(self._make_train_df())
        fake_df["data_lancto"] = fake_df["data_lancto"].astype(object)
        fake_df.loc[3, "data_lancto"] = pd.NaT
        with (
            patch("features.get_general_logger", return_value=MagicMock()),
            patch("features.log_execution_event"),
            patch("features.load_data", return_value=fake_df),
            patch("features._build_days_since_last_lookup") as dias_mock,
            patch("features._build_log1p_var_median_3m_lookup") as var_mock,
            patch("sys.stderr"),
        ):
            with self.assertRaisesRegex(ValueError, "id=3"):
                features.main()
        dias_mock.assert_not_called()
        var_mock.assert_not_called()

    def test_build_train_logs_only_json_events(self):
        """build_train/build_score nao escrevem texto puro no logger (so via log_execution_event)."""
        import tempfile

        logger = MagicMock()
        df = self._make_ledger_with_history(n=600)
        with tempfile.TemporaryDirectory() as tmp, patch("features.get_general_logger", return_value=logger):
            _, _, log_mock = self._run_build(df, Path(tmp) / "ruler.json")
        logger.info.assert_not_called()
        self.assertTrue(log_mock.called)
        for call in log_mock.call_args_list:
            json.dumps(call.kwargs["result"], default=str)

    def test_save_iqr_dictionary_uses_raw_amount(self):
        """dict_iqr usa mont_mi bruto: sinal e quartis do valor real, sem winsorizacao."""
        df = pd.DataFrame(
            {
                "destino": ["11111"] * 5,
                "tipo_doc": ["AB"] * 5,
                "area_depto": ["A"] * 5,
                "mont_mi": [1.0, 2.0, 3.0, 4.0, 1_000_000.0],
                "mont_mi_w": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        with patch("features.open", mock_open()), patch("features.json.dump") as dump_mock:
            features._save_iqr_dictionary(Path("dummy.json"), df, 3.0)
        row = dump_mock.call_args[0][0]["rows"][0]
        self.assertEqual((row["n"], row["q1"], row["q3"]), (5, 2.0, 4.0))
        self.assertEqual(row["avg"], float(np.mean(df["mont_mi"])))



class TestFeaturesPaymentsAdaptation(unittest.TestCase):
    """Funcoes proprias da base de pagamentos: sinal por natureza, base_users -> area_depto e chave tipo_doc."""

    def test_apply_natureza_sign_negates_only_natureza_one(self):
        """natureza=1 vira -|mont_mi|, natureza=0 vira |mont_mi| (inclusive quando a entrada vem negativa)."""
        df = pd.DataFrame({"id": [1, 2, 3, 4], "mont_mi": [10.0, 5.5, -3.0, 0.0], "natureza": [1, 0, 0, 1]})
        out = features._apply_natureza_sign(df)
        self.assertEqual(out["mont_mi"].tolist(), [-10.0, 5.5, 3.0, -0.0])
        self.assertNotIn("natureza", out.columns)

    def test_apply_natureza_sign_accepts_text_codes(self):
        """natureza em texto ('0'/'1') e convertida numericamente antes de aplicar o sinal."""
        df = pd.DataFrame({"id": [1, 2], "mont_mi": [7.0, 7.0], "natureza": ["1", "0"]})
        out = features._apply_natureza_sign(df)
        self.assertEqual(out["mont_mi"].tolist(), [-7.0, 7.0])

    def test_apply_natureza_sign_raises_on_invalid_or_null(self):
        """natureza fora de {0, 1} ou nula gera ValueError citando os ids problematicos."""
        df = pd.DataFrame({"id": [11, 12, 13], "mont_mi": [1.0, 2.0, 3.0], "natureza": [1, 2, None]})
        with patch("features._log_event"), self.assertRaises(ValueError) as ctx:
            features._apply_natureza_sign(df)
        message = str(ctx.exception)
        self.assertIn("2 linha(s)", message)
        self.assertIn("id=12", message)
        self.assertIn("id=13", message)
        self.assertNotIn("id=11", message)

    def test_load_base_users_raises_key_error_on_missing_columns(self):
        """base_users sem valid_until/area_depto gera KeyError listando as colunas ausentes."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            pd.DataFrame({"userid": ["U1"]}).to_parquet(path, index=False)
            with self.assertRaises(KeyError) as ctx:
                features._load_base_users(path)
        self.assertIn("area_depto", str(ctx.exception))
        self.assertIn("valid_until", str(ctx.exception))

    def test_load_base_users_drops_invalid_rows_and_sorts(self):
        """Linhas sem userid ou com valid_until invalido saem; resultado ordenado por (userid, valid_until)."""
        import tempfile

        users = pd.DataFrame(
            {
                "userid": ["U2", "U1", None, "U1", "U3"],
                "area_depto": ["B", "A2", "X", "A1", "C"],
                "valid_until": ["2025-06-30", "2025-12-31", "2025-01-01", "2025-03-31", "nao_e_data"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            users.to_parquet(path, index=False)
            out = features._load_base_users(path)
        self.assertEqual(out["userid"].tolist(), ["U1", "U1", "U2"])
        self.assertEqual(out["area_depto"].tolist(), ["A1", "A2", "B"])
        self.assertEqual(out["valid_until"].tolist(), pd.to_datetime(["2025-03-31", "2025-12-31", "2025-06-30"]).tolist())

    def test_resolve_area_depto_forward_then_backward(self):
        """Usa a primeira vigencia com valid_until >= data_lancto; sem vigencia posterior, a ultima anterior."""
        users = pd.DataFrame(
            {
                "userid": ["U1", "U1", "U2"],
                "area_depto": ["A_ATE_MAR", "A_ATE_JUN", "B_ATE_JAN"],
                "valid_until": pd.to_datetime(["2025-03-31", "2025-06-30", "2025-01-31"]),
            }
        )
        base = pd.DataFrame(
            {
                "user2": ["U1", "U1", "U1", "U2", "U9", None, "U1"],
                "data_lancto": pd.to_datetime(
                    ["2025-02-10", "2025-03-31", "2025-05-01", "2025-08-01", "2025-02-01", "2025-02-01", None]
                ),
            },
            index=[10, 11, 12, 13, 14, 15, 16],
        )
        area = features._resolve_area_depto_for_user_dates(base, users)
        self.assertEqual(area.index.tolist(), base.index.tolist())
        self.assertEqual(area.loc[10], "A_ATE_MAR")  # forward
        self.assertEqual(area.loc[11], "A_ATE_MAR")  # igualdade exata permitida
        self.assertEqual(area.loc[12], "A_ATE_JUN")  # forward para a vigencia seguinte
        self.assertEqual(area.loc[13], "B_ATE_JAN")  # sem vigencia posterior -> backward
        self.assertTrue(pd.isna(area.loc[14]))  # usuario fora da base_users
        self.assertTrue(pd.isna(area.loc[15]))  # user2 nulo
        self.assertTrue(pd.isna(area.loc[16]))  # data_lancto nula

    def test_resolve_area_depto_all_null_returns_na_series(self):
        """Sem nenhum par (user2, data_lancto) valido o resultado e todo NA, com o indice da base."""
        users = pd.DataFrame({"userid": ["U1"], "area_depto": ["A"], "valid_until": pd.to_datetime(["2025-01-31"])})
        base = pd.DataFrame({"user2": [None, "U1"], "data_lancto": pd.to_datetime(["2025-01-01", None])}, index=[5, 6])
        area = features._resolve_area_depto_for_user_dates(base, users)
        self.assertEqual(area.index.tolist(), [5, 6])
        self.assertTrue(area.isna().all())

    def test_attach_area_depto_from_users_fills_auto_and_drops_user2(self):
        """user2 vazio/desconhecido recebe area AUTO; user2 com espacos e aparado; user2 e removida."""
        users = pd.DataFrame(
            {
                "userid": pd.Series(["U1", "U2"], dtype="string"),
                "area_depto": pd.Series([" FIN ", ""], dtype="string"),
                "valid_until": pd.to_datetime(["2025-12-31", "2025-12-31"]),
            }
        )
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "user2": [" U1 ", "", None, "U404", "U2"],
                "data_lancto": pd.to_datetime(["2025-01-10"] * 5),
            }
        )
        out = features._attach_area_depto_from_users(df, users)
        self.assertNotIn("user2", out.columns)
        self.assertEqual(out["area_depto"].tolist(), ["FIN", "AUTO", "AUTO", "AUTO", "AUTO"])

    def test_load_base_users_dedup_keeps_last_row_of_file_and_warns(self):
        """(userid, valid_until) repetido: fica a ULTIMA linha do arquivo e o descarte e registrado via _warn."""
        import tempfile

        users = pd.DataFrame(
            {
                "userid": ["U1", "u1 ", "U2", "U1", "U2"],
                "area_depto": ["PRIMEIRA", "SEGUNDA", "B", "ULTIMA", "B"],
                "valid_until": ["2025-06-30", "2025-06-30", "2025-03-31", "2025-06-30", "2025-03-31"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            users.to_parquet(path, index=False)
            with patch("features._warn") as warn_mock, patch("features._log_event"):
                out = features._load_base_users(path)
        self.assertEqual(out["userid"].tolist(), ["U1", "U2"])
        self.assertEqual(out["area_depto"].tolist(), ["ULTIMA", "B"])
        warn_mock.assert_called_once()
        message = warn_mock.call_args[0][1]
        self.assertIn("3 linha(s)", message)
        self.assertIn("2 par(es)", message)
        self.assertIn("1 com area_depto divergente", message)

    def test_load_base_users_without_duplicates_logs_zero(self):
        """Sem duplicatas nao ha _warn; o evento de dedup registra zero linhas descartadas."""
        import tempfile

        users = pd.DataFrame({"userid": ["U1", "U1"], "area_depto": ["A", "B"], "valid_until": ["2025-01-31", "2025-02-28"]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            users.to_parquet(path, index=False)
            with patch("features._warn") as warn_mock, patch("features._log_event") as log_mock:
                out = features._load_base_users(path)
        self.assertEqual(len(out), 2)
        warn_mock.assert_not_called()
        self.assertEqual(log_mock.call_args[0][1]["linhas_descartadas"], 0)

    def test_resolve_area_depto_deterministic_after_dedup(self):
        """Apos o dedup, forward e backward veem a mesma linha para o valid_until duplicado."""
        import tempfile

        users = pd.DataFrame(
            {"userid": ["U1", "U1"], "area_depto": ["ANTIGA", "NOVA"], "valid_until": ["2025-06-30", "2025-06-30"]}
        )
        base = pd.DataFrame({"user2": ["U1", "U1"], "data_lancto": pd.to_datetime(["2025-01-01", "2025-12-01"])})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            users.to_parquet(path, index=False)
            with patch("features._warn"), patch("features._log_event"):
                loaded = features._load_base_users(path)
        area = features._resolve_area_depto_for_user_dates(base, loaded)
        self.assertEqual(area.tolist(), ["NOVA", "NOVA"])  # forward (jan) e backward (dez)

    def test_attach_area_depto_matches_case_insensitive_and_logs_unmatched_rate(self):
        """user2 e userid sao comparados apos strip + upper; a taxa sem vigencia (AUTO) vai para o log."""
        import tempfile

        users = pd.DataFrame({"userid": [" jsilva "], "area_depto": ["FIN"], "valid_until": ["2025-12-31"]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            users.to_parquet(path, index=False)
            with patch("features._log_event"):
                loaded = features._load_base_users(path)
        self.assertEqual(loaded["userid"].tolist(), ["JSILVA"])
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "user2": ["JSilva", " jsilva", "OUTRO", None],
                "data_lancto": pd.to_datetime(["2025-01-10"] * 4),
            }
        )
        with patch("features._log_event") as log_mock:
            out = features._attach_area_depto_from_users(df, loaded)
        self.assertEqual(out["area_depto"].tolist(), ["FIN", "FIN", "AUTO", "AUTO"])
        result = log_mock.call_args[0][1]
        self.assertEqual(result["linhas_user2_preenchido"], 3)
        self.assertEqual(result["linhas_sem_vigencia_auto"], 1)
        self.assertAlmostEqual(result["taxa_sem_vigencia"], 1 / 3)

    def test_main_fails_with_key_error_listing_missing_columns(self):
        """Base sem natureza/user2: main() para com KeyError listando as ausentes e pedindo nova ingestao."""
        fake_df = pd.DataFrame({c: [1] for c in features.LOAD_COLUMNS if c not in ("natureza", "user2")})
        with (
            patch("features.get_general_logger", return_value=MagicMock()),
            patch("features.log_execution_event"),
            patch("features.load_data", return_value=fake_df),
            patch("features._load_base_users") as users_mock,
            patch("sys.stderr"),
        ):
            with self.assertRaises(KeyError) as ctx:
                features.main()
        message = str(ctx.exception)
        self.assertIn("natureza", message)
        self.assertIn("user2", message)
        self.assertIn("src/ingestion.py", message)
        users_mock.assert_not_called()

    def test_file_sha256_matches_hashlib(self):
        """_file_sha256 le os bytes do arquivo e devolve o mesmo digest de hashlib.sha256."""
        import hashlib
        import tempfile

        payload = b"base_users" * 1000
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base_users.parquet"
            path.write_bytes(payload)
            self.assertEqual(features._file_sha256(path), hashlib.sha256(payload).hexdigest())

    def test_build_train_writes_base_users_sha256_in_ruler(self):
        """build_train grava base_users_sha256 no ruler.json; o load da regua continua devolvendo (mean, std)."""
        import tempfile

        df = TestFeatures._make_ledger_with_history(n=1500, seed=3)
        dias = features._build_days_since_last_lookup(df)
        var = features._build_log1p_var_median_3m_lookup(df)
        with tempfile.TemporaryDirectory() as tmp:
            ruler = Path(tmp) / "ruler.json"
            with (
                patch("features.START_TRAIN", "2024-01-01"),
                patch("features.END_TRAIN", "2025-12-31"),
                patch("features.TEST_HOLDOUT_MONTHS", 3),
                patch("features.RULER_PATH", ruler),
                patch("features.PROCESSED_DIR"),
                patch("features._save_iqr_dictionary"),
                patch("features.log_execution_event"),
                patch("features._write_panel"),
            ):
                features.build_train(df, dias, var, base_users_sha256="abc123")
            payload = json.loads(ruler.read_text(encoding="utf-8"))
            mean, std = features._load_standardization_ruler(ruler)
            self.assertEqual(features._load_ruler_base_users_sha256(ruler), "abc123")
        self.assertEqual(payload["base_users_sha256"], "abc123")
        self.assertAlmostEqual(mean, payload["mean"])
        self.assertAlmostEqual(std, payload["std"])

    def _run_score_with_ruler(self, ruler_sha: str | None, score_sha: str, train_areas: list[str] | None) -> tuple[MagicMock, MagicMock]:
        """Roda build_score com ruler.json (hash opcional) e painel_train opcional em tmp; devolve mocks de _warn/_log_event."""
        import tempfile

        df = TestFeatures._make_ledger_with_history(n=800, seed=4)
        dias = features._build_days_since_last_lookup(df)
        var = features._build_log1p_var_median_3m_lookup(df)
        with tempfile.TemporaryDirectory() as tmp:
            ruler = Path(tmp) / "ruler.json"
            features._save_standardization_ruler(ruler, 0.0, 1.0, base_users_sha256=ruler_sha)
            train_path = Path(tmp) / "painel_train.parquet"
            if train_areas is not None:
                pd.DataFrame({"area_depto": train_areas, "outra": range(len(train_areas))}).to_parquet(train_path)
            with (
                patch("features.START_SCORE", "2026-04-01"),
                patch("features.END_SCORE", "2026-04-30"),
                patch("features.RULER_PATH", ruler),
                patch("features.PANEL_TRAIN_PATH", train_path),
                patch("features.PROCESSED_DIR"),
                patch("features._write_panel"),
                patch("features._warn") as warn_mock,
                patch("features._log_event") as log_mock,
            ):
                features.build_score(df, dias, var, base_users_sha256=score_sha)
        return warn_mock, log_mock

    def test_build_score_warns_when_base_users_sha256_differs(self):
        """Hash do score diferente do ruler.json: _warn (sem excecao) citando os dois hashes."""
        warn_mock, _ = self._run_score_with_ruler("sha_treino", "sha_score", None)
        drift = [c for c in warn_mock.call_args_list if c[0][0] == "aviso - base_users diferente do treino"]
        self.assertEqual(len(drift), 1)
        self.assertIn("sha_treino", drift[0][0][1])
        self.assertIn("sha_score", drift[0][0][1])

    def test_build_score_no_warn_when_sha256_equal_or_absent(self):
        """Hash igual ou ruler.json sem a chave: nenhum _warn de drift."""
        for ruler_sha in ("sha_igual", None):
            warn_mock, log_mock = self._run_score_with_ruler(ruler_sha, "sha_igual", None)
            steps = [c[0][0] for c in warn_mock.call_args_list]
            self.assertNotIn("aviso - base_users diferente do treino", steps)
            drift_logs = [c[0][1] for c in log_mock.call_args_list if c[0][0] == "base_users - drift treino x score"]
            self.assertEqual(drift_logs[0]["divergente"], False)

    def test_build_score_logs_pct_area_depto_absent_from_train(self):
        """% de linhas do painel_score com area_depto fora do painel_train e logado; sem painel_train, nao."""
        _, log_mock = self._run_score_with_ruler(None, "sha", ["A"])
        rates = [c[0][1] for c in log_mock.call_args_list if c[0][0] == "area_depto - score fora do painel_train"]
        self.assertEqual(len(rates), 1)
        self.assertGreater(rates[0]["linhas_area_nova"], 0)  # area B nao esta no painel_train
        self.assertLess(rates[0]["linhas_area_nova"], rates[0]["linhas_score"])
        self.assertAlmostEqual(rates[0]["pct_area_nova"], 100.0 * rates[0]["linhas_area_nova"] / rates[0]["linhas_score"])

        _, log_mock = self._run_score_with_ruler(None, "sha", None)
        steps = [c[0][0] for c in log_mock.call_args_list]
        self.assertNotIn("area_depto - score fora do painel_train", steps)

    def test_tipo_doc_key_normalizes_and_maps_empty_to_auto(self):
        """strip/upper nos valores; nulo, NaN e vazio viram 'AUTO' e o resultado e object (str)."""
        tipo_doc = pd.Series([" rp ", "AB", None, "", "   ", np.nan, "d0"])
        out = features._tipo_doc_key(tipo_doc)
        self.assertEqual(out.tolist(), ["RP", "AB", "AUTO", "AUTO", "AUTO", "AUTO", "D0"])
        self.assertEqual(out.dtype, object)


if __name__ == "__main__":
    __import__("helpers").run_logged_unittest_main(module_name=__name__, module_file=__file__)



