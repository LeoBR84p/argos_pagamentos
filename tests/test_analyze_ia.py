import sys
import tempfile
import tracemalloc
import unittest
import os
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from botocore.exceptions import ProxyConnectionError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
	sys.path.insert(0, str(SRC))

import analyze_ia  # noqa: E402


class TestAnalyzeIA(unittest.TestCase):
	def test_main_dry_run_with_empty_matched_branch(self):
		class _DummyTqdm:
			def __init__(self, iterable=None, *args, **kwargs):
				self.iterable = iterable
				_ = args, kwargs

			def __enter__(self):
				return self

			def __exit__(self, exc_type, exc, tb):
				_ = exc_type, exc, tb
				return False

			def update(self, n):
				_ = n

			def __iter__(self):
				if self.iterable is None:
					return iter(())
				return iter(self.iterable)

		input_df = pd.DataFrame(
			[
				{"csv_row": 1, "emp_key": "E1", "no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"), "score_r_pct": 95.0}
			]
		)
		analysis_df = pd.DataFrame(
			[
				{"emp_key": "E2", "no_doc_key": "D2", "data_lancto_key": pd.Timestamp("2026-01-02")}
			]
		)

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			csv_path = tmp / "analyze_ia_202601-202601.csv"
			pq_path = tmp / "analise_202601-202601.parquet"
			csv_path.write_text("x", encoding="utf-8")
			pq_path.write_text("x", encoding="utf-8")
			with (
				patch.object(analyze_ia, "tqdm", _DummyTqdm),
				patch.object(analyze_ia, "log_execution_event"),
				patch.object(analyze_ia, "parse_args", return_value=type("Args", (), {"csv": str(csv_path), "parquet": str(pq_path), "output_stem": "out", "model_id": "m", "inference_profile_id": None, "region": "sa-east-1", "limit": None, "dry_run": True, "non_interactive": False, "skip_proxy_setup": False})()),
				patch.object(analyze_ia, "_resolve_input_csv_path", return_value=csv_path),
				patch.object(analyze_ia, "_make_input_parquet_path", return_value=pq_path),
				patch.object(analyze_ia, "_resolve_output_paths", return_value=(tmp / "r.html", tmp / "r.csv", tmp / "r.parquet")),
				patch.object(analyze_ia, "_load_input_csv", return_value=input_df),
				patch.object(analyze_ia, "_load_analysis_parquet", return_value=analysis_df),
				patch.object(analyze_ia, "_render_html", return_value="<html/>"),
				patch.object(analyze_ia, "_save_outputs") as save_mock,
			):
				analyze_ia.main()
			save_mock.assert_called_once()

	def test_main_dry_run_with_matched_groups(self):
		class _DummyTqdm:
			def __init__(self, iterable=None, *args, **kwargs):
				self.iterable = iterable
				_ = args, kwargs

			def __enter__(self):
				return self

			def __exit__(self, exc_type, exc, tb):
				_ = exc_type, exc, tb
				return False

			def update(self, n):
				_ = n

			def __iter__(self):
				if self.iterable is None:
					return iter(())
				return iter(self.iterable)

		input_df = pd.DataFrame(
			[
				{"csv_row": 1, "emp_key": "E1", "no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"), "score_r_pct": 95.0}
			]
		)
		analysis_df = pd.DataFrame(
			[
				{
					"emp": "E1",
					"no_doc": "D1",
					"data_lancto": pd.Timestamp("2026-01-01"),
					"emp_key": "E1",
					"no_doc_key": "D1",
					"data_lancto_key": pd.Timestamp("2026-01-01"),
					"id": "10",
					"area_depto": "ADM",
					"destino": "10000",
					"mont_mi": 123.4,
					"avg": 100.0,
					"median": 110.0,
					"lower_bound": 50.0,
					"upper_bound": 200.0,
					"atipico_isoforest": 1,
				}
			]
		)
		payments_df = pd.DataFrame([{"id": "10", "txt_hist_completo": "HIST", "txt_hist_padrao": "", "txt_referencia": "REF1", "txt_cabecalho": "CAB"}])
		bp_df = pd.DataFrame([{"destino": "10000", "cpf_cnpj": "123", "termo": "T1", "nome": "FORNECEDOR X"}])

		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			csv_path = tmp / "analyze_ia_202601-202601.csv"
			pq_path = tmp / "analise_202601-202601.parquet"
			csv_path.write_text("x", encoding="utf-8")
			pq_path.write_text("x", encoding="utf-8")
			with (
				patch.object(analyze_ia, "tqdm", _DummyTqdm),
				patch.object(analyze_ia, "log_execution_event"),
				patch.object(analyze_ia, "parse_args", return_value=type("Args", (), {"csv": str(csv_path), "parquet": str(pq_path), "output_stem": "out", "model_id": "m", "inference_profile_id": None, "region": "sa-east-1", "limit": None, "dry_run": True, "non_interactive": False, "skip_proxy_setup": False})()),
				patch.object(analyze_ia, "_resolve_input_csv_path", return_value=csv_path),
				patch.object(analyze_ia, "_make_input_parquet_path", return_value=pq_path),
				patch.object(analyze_ia, "_resolve_output_paths", return_value=(tmp / "r2.html", tmp / "r2.csv", tmp / "r2.parquet")),
				patch.object(analyze_ia, "_load_input_csv", return_value=input_df),
				patch.object(analyze_ia, "_load_analysis_parquet", return_value=analysis_df),
				patch.object(analyze_ia, "_build_id_lookup_from_analysis", return_value=analysis_df[["emp_key", "no_doc_key", "data_lancto_key", "id", "destino", "area_depto", "mont_mi"]]),
				patch.object(analyze_ia, "_load_payments_by_ids", return_value=payments_df),
				patch.object(analyze_ia, "_load_base_bp_by_destino", return_value=bp_df) as bp_mock,
				patch.object(analyze_ia, "_render_html", return_value="<html/>"),
				patch.object(analyze_ia, "_save_outputs") as save_mock,
			):
				analyze_ia.main()
			save_mock.assert_called_once()
			self.assertEqual(list(bp_mock.call_args.args[0]), ["10000"])
			rows = save_mock.call_args.kwargs["rows"]
			self.assertEqual(len(rows), 1)
			row = rows[0]
			self.assertEqual((row["destino"], row["cpf_cnpj"], row["termo"], row["nome"]), ("10000", "123", "T1", "FORNECEDOR X"))
			self.assertEqual((row["txt_hist_completo"], row["txt_hist_padrao"], row["txt_referencia"], row["txt_cabecalho"]), ("HIST", "", "REF1", "CAB"))
			self.assertEqual(row["mont_mi_original"], 123.4)
			self.assertEqual(row["modelos_detectaram"], ["isoforest"])
			for key in ("destino", "nome", "txt_hist_completo", "txt_referencia"):
				self.assertNotIn(key, row["features_context"])

	def test_resolve_output_paths_without_timestamp(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			old_out = analyze_ia.ANALYZE_OUTPUT_DIR
			try:
				analyze_ia.ANALYZE_OUTPUT_DIR = tmp
				html, csv, parquet = analyze_ia._resolve_output_paths(Path("analyze_ia_202510-202512.csv"), None)
			finally:
				analyze_ia.ANALYZE_OUTPUT_DIR = old_out

		self.assertEqual(html.name, "analyze_ia_report_202510-202512.html")
		self.assertEqual(csv.name, "analyze_ia_report_202510-202512.csv")
		self.assertEqual(parquet.name, "analyze_ia_report_202510-202512.parquet")

	def test_resolve_input_csv_path_defaults_to_output_latest(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			older = tmp / "analyze_ia_202401-202403.csv"
			newer = tmp / "analyze_ia_202510-202512.csv"
			older.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
			newer.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
			os.utime(older, (1, 1))
			os.utime(newer, (2, 2))

			old_output_dir = analyze_ia.OUTPUT_DIR
			try:
				analyze_ia.OUTPUT_DIR = tmp
				got = analyze_ia._resolve_input_csv_path(None)
			finally:
				analyze_ia.OUTPUT_DIR = old_output_dir

		self.assertEqual(got, newer)

	def test_make_input_parquet_path_uses_output_dir(self):
		old_output_dir = analyze_ia.OUTPUT_DIR
		try:
			analyze_ia.OUTPUT_DIR = Path("custom_output")
			got = analyze_ia._make_input_parquet_path(Path("analyze_ia_202510-202512.csv"), None)
		finally:
			analyze_ia.OUTPUT_DIR = old_output_dir

		self.assertEqual(got, Path("custom_output") / "analise_202510-202512.parquet")

	def test_call_llm_reason_returns_fallback_on_exception(self):
		class BrokenClient:
			def converse(self, **kwargs):
				raise RuntimeError("proxy down")

		out = analyze_ia._call_llm_reason(
			BrokenClient(),
			model_id="dummy",
			record_payload={"emp": "E1", "no_doc": "D1"},
		)
		self.assertIn("LLM indisponivel", out.motivo)
		self.assertIsNone(out.confianca)
		self.assertTrue(out.bruto.startswith("LLM_ERROR:"))

	def test_call_llm_reason_parses_success_response(self):
		class OkClient:
			def converse(self, **kwargs):
				return {
					"output": {
						"message": {
							"content": [
								{
									"text": '{"motivo_atipicidade":"Teste","confianca_ia":91}'
								}
							]
						}
					}
				}

		out = analyze_ia._call_llm_reason(
			OkClient(),
			model_id="dummy",
			record_payload={"emp": "E1", "no_doc": "D1"},
		)
		self.assertEqual(out.motivo, "Teste")
		self.assertEqual(out.confianca, 91.0)
		self.assertFalse(out.bruto.startswith("LLM_ERROR:"))

	def test_call_llm_reason_raises_on_proxy_connection_error(self):
		class ProxyBrokenClient:
			def converse(self, **kwargs):
				raise ProxyConnectionError(proxy_url="http://proxy.example.com:8080", error="auth")

		with self.assertRaises(RuntimeError):
			analyze_ia._call_llm_reason(
				ProxyBrokenClient(),
				model_id="dummy",
				record_payload={"emp": "E1", "no_doc": "D1"},
			)

	def test_call_llm_reason_guides_when_inference_profile_is_required(self):
		class ValidationClient:
			def converse(self, **kwargs):
				raise RuntimeError(
					"ValidationException: Invocation of model ID anthropic.claude-sonnet-4-6 "
					"with on-demand throughput isn't supported. Retry with inference profile."
				)

		out = analyze_ia._call_llm_reason(
			ValidationClient(),
			model_id="anthropic.claude-sonnet-4-6",
			record_payload={"emp": "E1", "no_doc": "D1"},
		)
		self.assertIn("Inference Profile", out.motivo)
		self.assertIn("--inference-profile-id", out.bruto)
		self.assertIsNone(out.confianca)

	def test_ensure_proxy_configured_accepts_external_proxy(self):
		with patch.dict(
			os.environ,
			{
				"HTTP_PROXY": "http://proxy.example.com:8080",
				"HTTPS_PROXY": "http://proxy.example.com:8080",
			},
			clear=False,
		):
			with patch("analyze_ia.proxy_helper.configure_proxy_interactive") as mocked_interactive:
				analyze_ia._ensure_proxy_configured_for_bedrock()
				self.assertFalse(mocked_interactive.called)

	def test_prompts_include_compact_model_context(self):
		prompt_system, prompt_user = analyze_ia.prompts_aws({"emp": "E1", "no_doc": "D1"})
		self.assertIn("responda em JSON estrito", prompt_system)
		self.assertIn("Modelos detectores", prompt_user)
		self.assertIn("isoforest/eif", prompt_user)
		self.assertIn("autoencoder/tcnautoencoder", prompt_user)

	def test_prompts_include_semantics_and_heuristics(self):
		_, prompt_user = analyze_ia.prompts_aws({"emp": "E1", "no_doc": "D1"})
		self.assertIn("area_depto=AUTO: lancamentos automatizados por sistemas", prompt_user)
		self.assertIn("tipo_doc_hot: 0=manual, 1=automatico", prompt_user)
		self.assertIn("Inconsistencia manual x automatico", prompt_user)
		self.assertIn("Recencia incomum", prompt_user)
		self.assertIn("Valor fora do padrao historico", prompt_user)
		self.assertIn("Novo padrao", prompt_user)

	def test_extract_feature_context_keeps_zero_for_categorical_flags(self):
		row = pd.Series(
			{
				"e_primeiro": 0,
				"tipo_doc_hot": 0,
				"dias_ultimo": 0,
				"mont_mi": 123.45,
			}
		)

		features = analyze_ia._extract_feature_context(row)

		self.assertIn("e_primeiro", features)
		self.assertIn("tipo_doc_hot", features)
		self.assertEqual(features["e_primeiro"], 0)
		self.assertEqual(features["tipo_doc_hot"], 0)
		self.assertNotIn("dias_ultimo", features)

	def test_extract_feature_context_defaults_missing_categorical_flags_to_zero(self):
		row = pd.Series(
			{
				"e_primeiro": pd.NA,
				"tipo_doc_hot": pd.NA,
				"dias_ultimo": 5,
			}
		)

		features = analyze_ia._extract_feature_context(row)

		self.assertEqual(features.get("e_primeiro"), 0)
		self.assertEqual(features.get("tipo_doc_hot"), 0)

	# ------------------------------------------------------------------
	# NEW: covering parse_args, _infer_period_from_csv_name,
	#      _parse_brl_number, _canonical_doc_number, _round_2,
	#      _normalize_prompt_value, _prune_empty_dict, _format_brl,
	#      _norm_emp, _norm_no_doc, _load_input_csv, _load_analysis_parquet,
	#      _build_id_lookup_from_analysis, _attach_ids, _extract_signaled_models,
	#      _load_payments_by_ids, _parse_llm_json, _extract_text_from_bedrock_response,
	#      _prepare_token, _render_html, _save_outputs.
	# ------------------------------------------------------------------

	def test_parse_args_defaults(self):
		with __import__("unittest.mock", fromlist=["patch"]).patch("sys.argv", ["prog"]):
			args = analyze_ia.parse_args()
		self.assertIsNone(args.csv)
		self.assertIsNone(args.parquet)
		self.assertIsNone(args.output_stem)
		self.assertFalse(args.dry_run)
		self.assertIsNone(args.limit)

	def test_parse_args_all_options(self):
		argv = [
			"prog",
			"--csv", "my.csv",
			"--parquet", "my.parquet",
			"--output-stem", "out_stem",
			"--model-id", "my-model",
			"--region", "us-east-1",
			"--limit", "5",
			"--dry-run",
		]
		with __import__("unittest.mock", fromlist=["patch"]).patch("sys.argv", argv):
			args = analyze_ia.parse_args()
		self.assertEqual(args.csv, "my.csv")
		self.assertEqual(args.parquet, "my.parquet")
		self.assertEqual(args.output_stem, "out_stem")
		self.assertEqual(args.model_id, "my-model")
		self.assertEqual(args.region, "us-east-1")
		self.assertEqual(args.limit, 5)
		self.assertTrue(args.dry_run)

	def test_infer_period_from_csv_name_valid(self):
		path = __import__("pathlib").Path("analyze_ia_202510-202512.csv")
		result = analyze_ia._infer_period_from_csv_name(path)
		self.assertEqual(result, "202510-202512")

	def test_infer_period_from_csv_name_invalid_raises(self):
		path = __import__("pathlib").Path("unexpected_name.csv")
		with self.assertRaises(ValueError):
			analyze_ia._infer_period_from_csv_name(path)

	def test_parse_brl_number_various(self):
		self.assertIsNone(analyze_ia._parse_brl_number(None))
		self.assertIsNone(analyze_ia._parse_brl_number(""))
		r1 = analyze_ia._parse_brl_number("1.234,56")
		assert r1 is not None
		self.assertAlmostEqual(r1, 1234.56, places=2)
		r2 = analyze_ia._parse_brl_number(42.5)
		assert r2 is not None
		self.assertAlmostEqual(r2, 42.5, places=2)
		r3 = analyze_ia._parse_brl_number(7)
		assert r3 is not None
		self.assertAlmostEqual(r3, 7.0, places=2)
		self.assertIsNone(analyze_ia._parse_brl_number("not_a_number"))

	def test_canonical_doc_number_various(self):
		self.assertEqual(analyze_ia._canonical_doc_number(None), "")
		self.assertEqual(analyze_ia._canonical_doc_number(""), "")
		self.assertEqual(analyze_ia._canonical_doc_number("  123.0  "), "123")
		self.assertEqual(analyze_ia._canonical_doc_number("  ABC  "), "ABC")
		self.assertEqual(analyze_ia._canonical_doc_number(456.0), "456")

	def test_round_2_various(self):
		self.assertIsNone(analyze_ia._round_2(None))
		self.assertIsNone(analyze_ia._round_2(0.000001))
		self.assertEqual(analyze_ia._round_2(3.00), 3)
		r = analyze_ia._round_2(1.2345)
		assert r is not None
		self.assertAlmostEqual(r, 1.23, places=2)

	def test_normalize_prompt_value_various(self):
		self.assertIsNone(analyze_ia._normalize_prompt_value(None))
		self.assertIsNone(analyze_ia._normalize_prompt_value("   "))
		self.assertEqual(analyze_ia._normalize_prompt_value("hello"), "hello")
		self.assertAlmostEqual(float(analyze_ia._normalize_prompt_value(12.567)), 12.57, places=2)
		# BRL string "1.234,56" → numeric 1234.56 → _round_2
		self.assertAlmostEqual(float(analyze_ia._normalize_prompt_value("1.234,56")), 1234.56, places=2)

	def test_prune_empty_dict_removes_empties(self):
		payload = {
			"a": None,
			"b": "",
			"c": [],
			"d": {},
			"e": "value",
			"f": {"nested": None, "real": 42},
			"g": 0,
		}
		result = analyze_ia._prune_empty_dict(payload)
		self.assertNotIn("a", result)
		self.assertNotIn("b", result)
		self.assertNotIn("c", result)
		self.assertNotIn("d", result)
		self.assertIn("e", result)
		self.assertIn("f", result)
		self.assertNotIn("nested", result["f"])
		self.assertEqual(result["f"]["real"], 42)
		self.assertIn("g", result)

	def test_format_brl_various(self):
		self.assertEqual(analyze_ia._format_brl(None), "")
		self.assertEqual(analyze_ia._format_brl(1234.56), "1.234,56")
		self.assertEqual(analyze_ia._format_brl(1000), "1.000,00")
		self.assertEqual(analyze_ia._format_brl(0.5, decimals=1), "0,5")

	def test_norm_emp_upper_strips(self):
		series = pd.Series(["  abc  ", "XYZ"])
		result = analyze_ia._norm_emp(series)
		self.assertEqual(result[0], "ABC")
		self.assertEqual(result[1], "XYZ")

	def test_norm_no_doc_strips_decimal_suffix(self):
		series = pd.Series(["123.0", "456.00", "abc"])
		result = analyze_ia._norm_no_doc(series)
		self.assertEqual(result[0], "123")
		self.assertEqual(result[1], "456")
		self.assertEqual(result[2], "abc")

	def test_load_input_csv_reads_and_adds_csv_row(self):
		import tempfile as _tempfile
		content = "emp;no_doc;data_lancto\nE1;D1;01/01/2026\nE2;D2;02/01/2026\n"
		with _tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
			f.write(content)
			fname = f.name
		try:
			df = analyze_ia._load_input_csv(__import__("pathlib").Path(fname))
		finally:
			__import__("os").unlink(fname)
		self.assertIn("csv_row", df.columns)
		self.assertIn("emp_key", df.columns)
		self.assertIn("no_doc_key", df.columns)
		self.assertIn("data_lancto_key", df.columns)
		self.assertEqual(len(df), 2)
		self.assertEqual(df.iloc[0]["csv_row"], 1)

	def test_load_input_csv_raises_on_missing_columns(self):
		import tempfile as _tempfile
		content = "col1;col2\nA;B\n"
		with _tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
			f.write(content)
			fname = f.name
		try:
			with self.assertRaises(ValueError):
				analyze_ia._load_input_csv(__import__("pathlib").Path(fname))
		finally:
			__import__("os").unlink(fname)

	def test_extract_signaled_models_returns_atipico_columns(self):
		row = pd.Series({
			"atipico_isoforest": 1,
			"atipico_knn": 0,
			"atipico_lof": 1,
			"atipico_degree_isoforest": 3,
			"atipico": 1,
			"other_col": "x",
		})
		result = analyze_ia._extract_signaled_models(row)
		self.assertIn("isoforest", result)
		self.assertIn("lof", result)
		self.assertNotIn("knn", result)
		self.assertTrue(all(not m.startswith("degree_") for m in result))

	def test_load_payments_by_ids_empty_returns_empty_df(self):
		result = analyze_ia._load_payments_by_ids(pd.Series([], dtype=str))
		self.assertEqual(list(result.columns), ["id", *analyze_ia.PAYMENT_TEXT_COLUMNS])
		self.assertTrue(result.empty)

	def test_load_payments_by_ids_all_empty_strings_returns_empty_df(self):
		result = analyze_ia._load_payments_by_ids(pd.Series(["", "  ", None]))
		self.assertTrue(result.empty)

	def test_parse_llm_json_empty_string(self):
		out = analyze_ia._parse_llm_json("")
		self.assertIn("Sem resposta", out.motivo)
		self.assertIsNone(out.confianca)

	def test_parse_llm_json_text_with_preamble(self):
		raw = 'Here is the answer:\n{"motivo_atipicidade": "Teste", "confianca_ia": 75}'
		out = analyze_ia._parse_llm_json(raw)
		self.assertEqual(out.motivo, "Teste")
		confianca = out.confianca
		assert confianca is not None
		self.assertAlmostEqual(confianca, 75.0, places=1)

	def test_parse_llm_json_malformed_returns_raw_text(self):
		raw = "this is not json at all"
		with patch.object(analyze_ia, "_log_note") as note_mock:
			out = analyze_ia._parse_llm_json(raw)
		note_mock.assert_called_once()
		self.assertEqual(out.motivo, raw)
		self.assertIsNone(out.confianca)

	def test_parse_llm_json_valid_clamps_confidence(self):
		raw = '{"motivo_atipicidade": "ok", "confianca_ia": 150}'
		out = analyze_ia._parse_llm_json(raw)
		self.assertEqual(out.confianca, 100.0)

	def test_extract_text_from_bedrock_response_text_key(self):
		response = {
			"output": {
				"message": {
					"content": [{"text": "hello world"}]
				}
			}
		}
		result = analyze_ia._extract_text_from_bedrock_response(response)
		self.assertEqual(result, "hello world")

	def test_extract_text_from_bedrock_response_empty_content(self):
		result = analyze_ia._extract_text_from_bedrock_response({"output": {"message": {"content": []}}})
		self.assertEqual(result, "")

	def test_prepare_token_uses_env_var_bedroc(self):
		with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROC": "mytoken"}, clear=False):
			os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
			analyze_ia._prepare_token()
			self.assertEqual(os.environ.get("AWS_BEARER_TOKEN_BEDROCK"), "mytoken")

	def test_score_r_pct_roundtrip_outcome_reader_to_analyze_ia(self):
		"""outcome_reader grava 18.75 / 0.25 (ponto decimal, em %); antes o parse BRL lia 1875->100 e 25."""
		import outcome_reader

		score_df = pd.DataFrame(
			{
				"id": ["1", "2", "3", "4"],
				"emp": ["E1"] * 4,
				"no_doc": ["D1", "D2", "D3", "D4"],
				"data_lancto": pd.to_datetime(["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04"]),
			}
		)
		idx = pd.MultiIndex.from_tuples([("E1", d) for d in ["D1", "D2", "D3", "D4"]], names=["emp", "no_doc"])
		coverage = pd.Series(15, index=idx, dtype="int16")
		score_r = {("E1", "D1"): 0.1875, ("E1", "D2"): 0.0025, ("E1", "D3"): 0.24999, ("E1", "D4"): 0.05}
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(outcome_reader, "OUTPUT_DIR", Path(tmpdir)):
				path, _n = outcome_reader._export_analyze_ia_csv(score_df, coverage, score_r, min_models=14)
			loaded = analyze_ia._load_input_csv(path)
		got = dict(zip(loaded["no_doc"], loaded["score_r_pct"]))
		self.assertEqual(got, {"D1": 18.75, "D2": 0.25, "D3": 25.0, "D4": 5.0})

	def test_parse_score_r_pct_formats(self):
		self.assertEqual(analyze_ia._parse_score_r_pct("0.25"), 0.25)
		self.assertEqual(analyze_ia._parse_score_r_pct("18,75"), 18.75)
		self.assertEqual(analyze_ia._parse_score_r_pct(" 5 "), 5.0)
		self.assertIsNone(analyze_ia._parse_score_r_pct(""))
		self.assertIsNone(analyze_ia._parse_score_r_pct("abc"))
		self.assertEqual(analyze_ia._normalize_score_r_pct("0.5"), 0.5)
		self.assertEqual(analyze_ia._normalize_score_r_pct("150"), 100.0)

	def test_prepare_token_loads_from_env_local(self):
		import tempfile as _tempfile
		with _tempfile.TemporaryDirectory() as tmpdir:
			tmp_path = Path(tmpdir)
			env_file = tmp_path / ".env.local"
			env_file.write_text("AWS_BEARER_TOKEN_BEDROC=filetoken\n", encoding="utf-8")

			with patch.dict(os.environ, {}, clear=True):
				analyze_ia._load_env_local(env_file)
				with patch.object(analyze_ia, "_load_env_local", return_value=None):
					analyze_ia._prepare_token()
				self.assertEqual(os.environ.get("AWS_BEARER_TOKEN_BEDROC"), "filetoken")
				self.assertEqual(os.environ.get("AWS_BEARER_TOKEN_BEDROCK"), "filetoken")

	def test_prepare_token_raises_when_missing(self):
		with patch.dict(os.environ, {}, clear=True):
			with patch.object(analyze_ia, "_load_env_local", return_value=None):
				with self.assertRaises((FileNotFoundError, ValueError)):
					analyze_ia._prepare_token()

	def test_render_html_groups_rows_by_emp_no_doc_data(self):
		rows = [
			{
				"emp": "E1",
				"no_doc": "D1",
				"data_lancto_fmt": "01/01/2026",
				"area_depto": "ADM",
				"id": "123",
				"destino": "10000",
				"cpf_cnpj": "12345678000199",
				"termo": "T1",
				"nome": "FORNECEDOR X",
				"txt_hist_completo": "HIST",
				"txt_hist_padrao": "",
				"txt_referencia": "REF1",
				"txt_cabecalho": "CAB",
				"mont_mi_original": 500.0,
				"mont_mi_original_fmt": "500,00",
				"score_r_pct": 99.5,
				"n_modelos_sinalizado": 3,
				"modelos_detectaram": ["isoforest", "knn"],
				"avg": 300.0,
				"median": 310.0,
				"lower_bound": 100.0,
				"upper_bound": 700.0,
				"avg_fmt": "300,00",
				"median_fmt": "310,00",
				"lower_bound_fmt": "100,00",
				"upper_bound_fmt": "700,00",
				"features_context": {"e_primeiro": 1},
				"motivo_atipicidade": "Valor fora do padrao",
				"confianca_ia": 85.0,
				"llm_bruto": '{"motivo_atipicidade":"Valor fora do padrao","confianca_ia":85}',
			}
		]
		html = analyze_ia._render_html(rows, "analyze_ia_test.csv", "analise_test.parquet")
		self.assertIn("E1", html)
		self.assertIn("D1", html)
		self.assertIn("Valor fora do padrao", html)
		self.assertIn("isoforest", html)

	def test_render_html_empty_rows_returns_valid_html(self):
		html = analyze_ia._render_html([], "some.csv", "some.parquet")
		self.assertIn("<!DOCTYPE html>", html)
		self.assertIn("Registros: 0", html)

	def test_save_outputs_writes_html_csv_and_parquet(self):
		import tempfile as _tempfile
		from pathlib import Path as _Path

		rows = [
			{
				"csv_row": 1,
				"emp": "E1",
				"no_doc": "D1",
				"data_lancto_fmt": "01/01/2026",
				"area_depto": "ADM",
				"id": "100",
				"destino": "10000",
				"cpf_cnpj": "12345678000199",
				"termo": "T1",
				"nome": "FORNECEDOR X",
				"txt_hist_completo": "HIST",
				"txt_hist_padrao": "",
				"txt_referencia": "REF1",
				"txt_cabecalho": "CAB",
				"mont_mi_original": 500.0,
				"mont_mi_original_fmt": "500,00",
				"score_r_pct": 99.5,
				"n_modelos_sinalizado": 1,
				"modelos_detectaram": ["isoforest"],
				"avg": 300.0,
				"median": 310.0,
				"lower_bound": 100.0,
				"upper_bound": 700.0,
				"avg_fmt": "300,00",
				"median_fmt": "310,00",
				"lower_bound_fmt": "100,00",
				"upper_bound_fmt": "700,00",
				"features_context": {},
				"motivo_atipicidade": "Teste",
				"confianca_ia": 80.0,
				"llm_bruto": "{}",
			}
		]
		with _tempfile.TemporaryDirectory() as tmpdir:
			tmp = _Path(tmpdir)
			html_path = tmp / "out.html"
			csv_path = tmp / "out.csv"
			parquet_path = tmp / "out.parquet"
			analyze_ia._save_outputs(
				html="<html>test</html>",
				rows=rows,
				html_path=html_path,
				csv_path=csv_path,
				parquet_path=parquet_path,
			)
			self.assertTrue(html_path.exists())
			self.assertTrue(csv_path.exists())
			self.assertTrue(parquet_path.exists())
			self.assertIn("<html>test</html>", html_path.read_text(encoding="utf-8"))

	def test_build_id_lookup_from_analysis_inner_join(self):
		analysis_df = pd.DataFrame({
			"id": ["100", "200"],
			"emp_key": ["E1", "E2"],
			"no_doc_key": ["D1", "D2"],
			"data_lancto_key": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")],
			"destino": ["10000", "20000"],
			"area_depto": ["ADM", "FIN"],
			"mont_mi": [500.0, 600.0],
		})
		target_keys = pd.DataFrame({
			"emp_key": ["E1"],
			"no_doc_key": ["D1"],
			"data_lancto_key": [pd.Timestamp("2026-01-01")],
		})
		result = analyze_ia._build_id_lookup_from_analysis(analysis_df, target_keys)
		self.assertEqual(len(result), 1)
		self.assertEqual(result.iloc[0]["id"], "100")

	def test_build_id_lookup_missing_columns_raises(self):
		bad_df = pd.DataFrame({"id": ["1"], "emp_key": ["E1"]})
		target = pd.DataFrame({"emp_key": ["E1"], "no_doc_key": ["D1"], "data_lancto_key": [pd.Timestamp("2026-01-01")]})
		with self.assertRaises(ValueError):
			analyze_ia._build_id_lookup_from_analysis(bad_df, target)

	def test_attach_ids_single_candidate(self):
		analysis_df = pd.DataFrame({
			"emp_key": ["E1"],
			"no_doc_key": ["D1"],
			"data_lancto_key": [pd.Timestamp("2026-01-01")],
			"destino": ["10000"],
			"area_depto": ["ADM"],
			"mont_mi": [500.0],
		})
		painel_df = pd.DataFrame({
			"id": ["100"],
			"emp_key": ["E1"],
			"no_doc_key": ["D1"],
			"data_lancto_key": [pd.Timestamp("2026-01-01")],
			"destino": ["10000"],
			"area_depto": ["ADM"],
			"mont_mi": [500.0],
		})
		result = analyze_ia._attach_ids(analysis_df, painel_df)
		self.assertEqual(result.iloc[0]["id"], "100")

	def test_resolve_input_csv_path_uses_output_fallback_for_nonexistent_explicit(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			fallback = tmp / "analyze_ia_202601-202601.csv"
			fallback.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
			old_output = analyze_ia.OUTPUT_DIR
			try:
				analyze_ia.OUTPUT_DIR = tmp
				got = analyze_ia._resolve_input_csv_path("analyze_ia_202601-202601.csv")
			finally:
				analyze_ia.OUTPUT_DIR = old_output
		self.assertEqual(got, fallback)

	def test_resolve_input_csv_path_interactive_invalid_then_valid(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			f1 = tmp / "analyze_ia_202401-202401.csv"
			f2 = tmp / "analyze_ia_202402-202402.csv"
			f1.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
			f2.write_text("emp;no_doc;data_lancto\n", encoding="utf-8")
			os.utime(f1, (1, 1))
			os.utime(f2, (2, 2))

			old_output = analyze_ia.OUTPUT_DIR
			try:
				analyze_ia.OUTPUT_DIR = tmp
				with (
					patch("sys.stdin.isatty", return_value=True),
					patch("builtins.input", side_effect=["x", "2"]),
				):
					got = analyze_ia._resolve_input_csv_path(None)
			finally:
				analyze_ia.OUTPUT_DIR = old_output
		self.assertEqual(got.name, "analyze_ia_202401-202401.csv")

	def test_extract_text_from_bedrock_response_reasoning_content(self):
		response = {
			"output": {
				"message": {
					"content": [{"reasoningContent": {"reasoningText": {"text": "rationale"}}}]
				}
			}
		}
		self.assertEqual(analyze_ia._extract_text_from_bedrock_response(response), "rationale")

	def test_ensure_proxy_configured_uses_env_credentials(self):
		with patch.dict(
			os.environ,
			{
				"PROXY_USER": "u",
				"PROXY_PASSWORD": "p",
				"HTTP_PROXY": "",
				"HTTPS_PROXY": "",
				"ALL_PROXY": "",
				"http_proxy": "",
				"https_proxy": "",
				"all_proxy": "",
			},
			clear=False,
		):
			with (
				patch("analyze_ia.proxy_helper.configure_proxy", return_value="http://proxy:8080") as cfg,
				patch("analyze_ia.proxy_helper._mask_proxy_url", return_value="masked"),
				patch.object(analyze_ia, "_log_note"),
			):
				analyze_ia._ensure_proxy_configured_for_bedrock()
		cfg.assert_called_once_with(user_id="u", password="p")

	def test_ensure_proxy_configured_non_interactive_raises(self):
		with patch.dict(
			os.environ,
			{
				"HTTP_PROXY": "http://127.0.0.1:8080",
				"HTTPS_PROXY": "",
				"ALL_PROXY": "",
				"http_proxy": "",
				"https_proxy": "",
				"all_proxy": "",
				"PROXY_USER": "",
				"PROXY_PASSWORD": "",
			},
			clear=False,
		):
			with patch("sys.stdin.isatty", return_value=False):
				with self.assertRaises(RuntimeError):
					analyze_ia._ensure_proxy_configured_for_bedrock()

	def test_to_export_dataframe_handles_missing_score_r_col(self):
		records = [
			{
				"csv_row": 1,
				"emp": "E1",
				"no_doc": "D1",
				"data_lancto_fmt": "01/01/2026",
				"area_depto": "ADM",
				"id": "1",
				"destino": "10000",
				"cpf_cnpj": "12345678000199",
				"termo": "T1",
				"nome": "FORNECEDOR X",
				"txt_hist_completo": "HIST",
				"txt_hist_padrao": "",
				"txt_referencia": "REF1",
				"txt_cabecalho": "CAB",
				"mont_mi_original": 10.0,
				"n_modelos_sinalizado": 1,
				"avg": 10.0,
				"median": 10.0,
				"lower_bound": 5.0,
				"upper_bound": 15.0,
				"modelos_detectaram": ["isoforest"],
				"motivo_atipicidade": "x",
				"confianca_ia": 90.0,
				"llm_bruto": "{}",
				"features_context": {"e_primeiro": 1},
			}
		]
		df = analyze_ia._to_export_dataframe(records)
		self.assertIn("score_r_pct", df.columns)
		self.assertTrue(df["score_r_pct"].isna().all())


def _record_row(**overrides):
	row = {
		"csv_row": 1,
		"emp": "E1",
		"no_doc": "D1",
		"data_lancto_fmt": "01/01/2026",
		"area_depto": "ADM",
		"id": "100",
		"destino": "10000",
		"cpf_cnpj": "12345678000199",
		"termo": "T1",
		"nome": "FORNECEDOR X",
		"txt_hist_completo": "HIST",
		"txt_hist_padrao": "",
		"txt_referencia": "REF1",
		"txt_cabecalho": "CAB",
		"mont_mi_original": 1234.5,
		"mont_mi_original_fmt": "1.234,50",
		"score_r_pct": 18.75,
		"n_modelos_sinalizado": 1,
		"modelos_detectaram": ["isoforest"],
		"avg": 300.0,
		"median": 310.0,
		"lower_bound": 100.0,
		"upper_bound": 700.0,
		"features_context": {"e_primeiro": 1},
		"motivo_atipicidade": "Motivo",
		"confianca_ia": 80.0,
		"llm_bruto": "{}",
	}
	row.update(overrides)
	return row


class _DummyTqdmExtra:
	def __init__(self, iterable=None, *args, **kwargs):
		self.iterable = iterable
		_ = args, kwargs

	def __enter__(self):
		return self

	def __exit__(self, exc_type, exc, tb):
		_ = exc_type, exc, tb
		return False

	def update(self, n):
		_ = n

	def __iter__(self):
		return iter(self.iterable if self.iterable is not None else ())


class TestAnalyzeIAPagamentos(unittest.TestCase):
	"""Enriquecimento especifico de pagamentos: base_pagamentos_raw (textos) e base_bp (cadastro por destino)."""

	def test_load_payments_by_ids_reads_texts_filtered_by_id(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			raw_path = Path(tmpdir) / "base_pagamentos_raw.parquet"
			pd.DataFrame(
				{
					"id": ["1", "2", "3", "2"],
					"emp": ["E1"] * 4,
					"txt_hist_completo": [" H1 ", None, "H3", "DUP"],
					"txt_hist_padrao": ["P1", "P2", "P3", "DUP"],
					"txt_referencia": ["R1", "R2", None, "DUP"],
					"txt_cabecalho": ["C1", "C2", "C3", "DUP"],
				}
			).to_parquet(raw_path, index=False)
			with patch.object(analyze_ia, "RAW_PAYMENTS_PATH", raw_path):
				result = analyze_ia._load_payments_by_ids(pd.Series(["1.0", "2", None, "99"]))
		self.assertEqual(list(result.columns), ["id", *analyze_ia.PAYMENT_TEXT_COLUMNS])
		by_id = result.set_index("id")
		self.assertEqual(sorted(by_id.index), ["1", "2"])
		self.assertEqual(by_id.loc["1", "txt_hist_completo"], "H1")
		self.assertEqual(by_id.loc["2", "txt_hist_completo"], "")
		self.assertEqual(by_id.loc["2", "txt_hist_padrao"], "P2")

	def test_load_payments_by_ids_missing_file_raises(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(analyze_ia, "RAW_PAYMENTS_PATH", Path(tmpdir) / "nao_existe.parquet"):
				with self.assertRaises(FileNotFoundError):
					analyze_ia._load_payments_by_ids(pd.Series(["1"]))

	def test_load_base_bp_by_destino_prefers_most_complete_row(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			bp_path = Path(tmpdir) / "base_bp.parquet"
			pd.DataFrame(
				{
					"destino": ["100.0", "100", "200", "300"],
					"cpf_cnpj": ["", "123.0", "456", "789"],
					"termo": ["", " T1 ", "T2", "T3"],
					"nome": ["", "FORN A", "FORN B", "FORN C"],
				}
			).to_parquet(bp_path, index=False)
			with patch.object(analyze_ia, "BASE_BP_PATH", bp_path):
				result = analyze_ia._load_base_bp_by_destino(pd.Series(["100", "200", None, ""]))
		self.assertEqual(list(result.columns), analyze_ia.BASE_BP_COLUMNS)
		by_dest = result.set_index("destino")
		self.assertEqual(sorted(by_dest.index), ["100", "200"])
		self.assertEqual(
			(by_dest.loc["100", "cpf_cnpj"], by_dest.loc["100", "termo"], by_dest.loc["100", "nome"]),
			("123", "T1", "FORN A"),
		)
		self.assertEqual(by_dest.loc["200", "nome"], "FORN B")

	def test_load_base_bp_by_destino_without_valid_destino_returns_empty(self):
		result = analyze_ia._load_base_bp_by_destino(pd.Series([None, ""], dtype="string"))
		self.assertTrue(result.empty)
		self.assertEqual(list(result.columns), analyze_ia.BASE_BP_COLUMNS)

	def test_load_base_bp_by_destino_missing_file_warns_and_returns_empty(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			with patch.object(analyze_ia, "BASE_BP_PATH", Path(tmpdir) / "nao_existe.parquet"):
				with patch.object(analyze_ia, "_log_note") as note_mock:
					result = analyze_ia._load_base_bp_by_destino(pd.Series(["100"]))
		self.assertTrue(result.empty)
		self.assertIn("nao encontrado", note_mock.call_args.args[1])

	def test_load_base_bp_by_destino_missing_columns_raises(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			bp_path = Path(tmpdir) / "base_bp.parquet"
			pd.DataFrame({"destino": ["100"], "nome": ["X"]}).to_parquet(bp_path, index=False)
			with patch.object(analyze_ia, "BASE_BP_PATH", bp_path):
				with self.assertRaisesRegex(ValueError, "cpf_cnpj"):
					analyze_ia._load_base_bp_by_destino(pd.Series(["100"]))

	def test_load_analysis_from_score_panel_merges_model_outputs(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			panel = tmp / "painel_score.parquet"
			pd.DataFrame(
				{
					"id": ["1", "2", "3"],
					"emp": ["E1", "E1", "E2"],
					"data_lancto": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"]),
					"no_doc": ["D1", "D1", "D9"],
					"destino": ["100", "200", "300"],
					"mont_mi": [10.0, -20.0, 30.0],
					"tipo_doc": ["KR", "KR", "ZP"],
					"tipo_doc_hot": [0, 0, 1],
					"area_depto": ["ADM", "ADM", "AUTO"],
					"dias_ultimo": [1.0, 2.0, 3.0],
					"e_primeiro": [0, 1, 0],
				}
			).to_parquet(panel, index=False)
			pd.DataFrame(
				{"id": ["1", "2"], "atipico": [1, 0], "upper_bound": [5.0, 5.0], "lower_bound": [-5.0, -5.0],
				 "avg": [1.0, 1.0], "median": [2.0, 2.0]}
			).to_parquet(tmp / "iqr.parquet", index=False)
			pd.DataFrame({"id": ["1", "2", "3"], "atipico": [1, 0, 1], "atipico_degree": [2.0, -1.0, 4.0]}).to_parquet(
				tmp / "isoforest.parquet", index=False
			)
			pd.DataFrame({"id": ["2"], "atipico": [1], "atipico_degree": [0.5], "shap_mont_mi_z": [0.7]}).to_parquet(
				tmp / "tcnautoencoder.parquet", index=False
			)
			(tmp / "lof.parquet").write_text("nao e parquet", encoding="utf-8")
			input_df = pd.DataFrame(
				{"emp_key": ["E1"], "no_doc_key": ["D1"], "data_lancto_key": [pd.Timestamp("2026-01-01")]}
			)
			with patch.object(analyze_ia, "OUTPUT_DIR", tmp), patch.object(analyze_ia, "_log_note") as note_mock:
				out = analyze_ia._load_analysis_from_score_panel(panel, input_df)
		note_mock.assert_called_once()
		self.assertIn("lof.parquet", note_mock.call_args.args[1])
		self.assertEqual(note_mock.call_args.kwargs["level"], "erro")
		out = out.set_index("id")
		self.assertEqual(sorted(out.index), ["1", "2"])
		self.assertEqual(out.loc["1", "destino"], "100")
		self.assertEqual(int(out.loc["1", "atipico_iqr"]), 1)
		self.assertEqual(int(out.loc["1", "signal"]), 1)
		self.assertEqual(float(out.loc["1", "upper_bound"]), 5.0)
		self.assertEqual(int(out.loc["1", "atipico_isoforest"]), 1)
		# grau relativo: |grau| / maximo do arquivo inteiro (4.0, inclusive do id fora do alvo)
		self.assertAlmostEqual(float(out.loc["1", "atipico_degree_isoforest_pct"]), 0.5)
		self.assertEqual(int(out.loc["2", "atipico_tcnautoencoder"]), 1)
		self.assertAlmostEqual(float(out.loc["2", "shap_tcn_mont_mi_z"]), 0.7)
		# modelo ilegivel (lof) e modelo ausente (gmm) ficam zerados
		self.assertEqual(int(out.loc["1", "atipico_lof"]), 0)
		self.assertEqual(int(out.loc["2", "atipico_gmm"]), 0)
		self.assertEqual(float(out.loc["2", "atipico_degree_gmm_pct"]), 0.0)

	def test_load_analysis_from_score_panel_without_iqr_and_without_matches(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			panel = tmp / "painel_score.parquet"
			pd.DataFrame(
				{
					"id": ["1"], "emp": ["E1"], "data_lancto": pd.to_datetime(["2026-01-01"]), "no_doc": ["D1"],
					"destino": ["100"], "mont_mi": [10.0], "tipo_doc": ["KR"], "tipo_doc_hot": [0],
					"area_depto": ["ADM"], "dias_ultimo": [1.0], "e_primeiro": [0],
				}
			).to_parquet(panel, index=False)
			hit = pd.DataFrame({"emp_key": ["E1"], "no_doc_key": ["D1"], "data_lancto_key": [pd.Timestamp("2026-01-01")]})
			miss = pd.DataFrame({"emp_key": ["E1"], "no_doc_key": ["X"], "data_lancto_key": [pd.Timestamp("2026-01-01")]})
			with patch.object(analyze_ia, "OUTPUT_DIR", tmp):
				out = analyze_ia._load_analysis_from_score_panel(panel, hit)
				empty = analyze_ia._load_analysis_from_score_panel(panel, miss)
			with self.assertRaises(FileNotFoundError):
				analyze_ia._load_analysis_from_score_panel(tmp / "nao_existe.parquet", hit)
		self.assertTrue(empty.empty)
		self.assertEqual(int(out.iloc[0]["atipico_iqr"]), 0)
		self.assertTrue(pd.isna(out.iloc[0]["upper_bound"]))
		self.assertEqual(int(out.iloc[0]["atipico_isoforest"]), 0)

	def test_load_analysis_parquet_requires_destino(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			path = Path(tmpdir) / "analise.parquet"
			base = {"emp": ["e1"], "no_doc": ["5.0"], "data_lancto": ["2026-01-01"], "area_depto": ["ADM"], "mont_mi": [1.0]}
			pd.DataFrame(base).to_parquet(path, index=False)
			with self.assertRaisesRegex(ValueError, "destino"):
				analyze_ia._load_analysis_parquet(path)
			pd.DataFrame({**base, "destino": ["100"]}).to_parquet(path, index=False)
			out = analyze_ia._load_analysis_parquet(path)
		self.assertEqual((out.iloc[0]["emp_key"], out.iloc[0]["no_doc_key"]), ("E1", "5"))

	def test_attach_ids_multiple_candidates_picks_closest_mont_mi(self):
		keys = {"emp_key": "E1", "no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"),
				"destino": "100", "area_depto": "ADM"}
		analysis_df = pd.DataFrame([{**keys, "mont_mi": 49.0}])
		painel_df = pd.DataFrame([{**keys, "id": "1", "mont_mi": 10.0}, {**keys, "id": "2", "mont_mi": 50.0}])
		result = analyze_ia._attach_ids(analysis_df, painel_df)
		self.assertEqual(result.iloc[0]["id"], "2")

	def test_attach_ids_categorical_keys_use_only_observed_groups(self):
		"""Chaves category nao geram produto cartesiano das categorias (observed=True)."""
		cats = [f"C{i}" for i in range(150)]
		painel_df = pd.DataFrame({
			"id": ["1", "2"],
			"emp_key": pd.Categorical(["E1", "E1"]),
			"no_doc_key": pd.Categorical(["D1", "D2"], categories=cats + ["D1", "D2"]),
			"data_lancto_key": [pd.Timestamp("2026-01-01")] * 2,
			"destino": pd.Categorical(["100", "200"], categories=cats + ["100", "200"]),
			"area_depto": pd.Categorical(["ADM", "ADM"], categories=cats + ["ADM"]),
			"mont_mi": [10.0, 20.0],
		})
		analysis_df = painel_df.drop(columns=["id"]).iloc[[1]].reset_index(drop=True)
		# Com observed=False o groupby materializaria ~150^3 combinacoes (centenas de MB); no caso real, MemoryError.
		tracemalloc.start()
		try:
			result = analyze_ia._attach_ids(analysis_df, painel_df)
			_, peak_bytes = tracemalloc.get_traced_memory()
		finally:
			tracemalloc.stop()
		self.assertEqual(result.iloc[0]["id"], "2")
		self.assertLess(peak_bytes, 20 * 1024 * 1024)

	def test_attach_ids_without_candidate_returns_blank_id(self):
		analysis_df = pd.DataFrame([{"emp_key": "E1", "no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"),
									 "destino": "100", "area_depto": "ADM", "mont_mi": 1.0}])
		painel_df = pd.DataFrame(columns=["emp_key", "no_doc_key", "data_lancto_key", "destino", "area_depto", "id", "mont_mi"])
		result = analyze_ia._attach_ids(analysis_df, painel_df)
		self.assertEqual(result.iloc[0]["id"], "")

	def test_render_html_shows_base_bp_and_payment_texts(self):
		html = analyze_ia._render_html([_record_row()], "a.csv", "b.parquet")
		self.assertIn("FORNECEDOR X", html)
		self.assertIn("12345678000199", html)
		self.assertIn("HIST", html)
		self.assertIn("Texto Historico (padrao)</span>: encontra-se em branco na base", html)
		self.assertIn("ScoreR: 18.75%", html)
		self.assertIn("Grupos no_doc: 1", html)

	def test_to_export_dataframe_and_csv_include_payment_columns(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			analyze_ia._save_outputs(
				html="<html/>", rows=[_record_row()], html_path=tmp / "r.html",
				csv_path=tmp / "r.csv", parquet_path=tmp / "r.parquet",
			)
			parquet_df = pd.read_parquet(tmp / "r.parquet")
			csv_df = pd.read_csv(tmp / "r.csv", sep=";", dtype=str, keep_default_na=False)
		self.assertEqual(list(parquet_df.columns), analyze_ia.EXPORT_COLUMNS)
		row = parquet_df.iloc[0]
		self.assertEqual((row["destino"], row["cpf_cnpj"], row["termo"], row["nome"]), ("10000", "12345678000199", "T1", "FORNECEDOR X"))
		self.assertEqual((row["txt_hist_completo"], row["txt_referencia"], row["txt_cabecalho"]), ("HIST", "REF1", "CAB"))
		self.assertEqual(csv_df.iloc[0]["mont_mi"], "1.234,50")
		self.assertEqual(csv_df.iloc[0]["confianca_ia"], "80,0")

	def test_to_export_dataframe_empty_has_export_columns(self):
		self.assertEqual(list(analyze_ia._to_export_dataframe([]).columns), analyze_ia.EXPORT_COLUMNS)

	def test_parse_llm_json_non_object_returns_raw_text(self):
		with patch.object(analyze_ia, "_log_note") as note_mock:
			out = analyze_ia._parse_llm_json("[1, 2]")
		note_mock.assert_called_once()
		self.assertEqual(out.motivo, "[1, 2]")
		self.assertIsNone(out.confianca)

	def test_parse_llm_json_non_numeric_confidence_is_none(self):
		out = analyze_ia._parse_llm_json('{"motivo_atipicidade": "", "confianca_ia": "alta"}')
		self.assertEqual(out.motivo, "Motivo nao informado pela LLM.")
		self.assertIsNone(out.confianca)

	def test_main_llm_mode_with_score_panel_fallback_counts_errors(self):
		class BrokenClient:
			def converse(self, **kwargs):
				raise RuntimeError("rede fora")

		input_df = pd.DataFrame(
			[{"csv_row": 1, "emp_key": "E1", "no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"), "score_r_pct": 50.0}]
		)
		keys = {"emp": "E1", "no_doc": "D1", "data_lancto": pd.Timestamp("2026-01-01"), "emp_key": "E1",
				"no_doc_key": "D1", "data_lancto_key": pd.Timestamp("2026-01-01"), "area_depto": "ADM"}
		analysis_df = pd.DataFrame(
			[{**keys, "id": "1", "destino": "100", "mont_mi": 10.0, "atipico_isoforest": 1},
			 {**keys, "id": "2", "destino": "200", "mont_mi": -5.0, "atipico_lof": 1}]
		)
		payments_df = pd.DataFrame(columns=["id", *analyze_ia.PAYMENT_TEXT_COLUMNS])
		bp_df = pd.DataFrame(columns=analyze_ia.BASE_BP_COLUMNS)
		args = type("Args", (), {"csv": "x", "parquet": None, "output_stem": None, "model_id": "m",
								  "inference_profile_id": None, "region": "sa-east-1", "limit": None,
								  "dry_run": False, "non_interactive": True, "skip_proxy_setup": True})()
		with tempfile.TemporaryDirectory() as tmpdir:
			tmp = Path(tmpdir)
			csv_path = tmp / "analyze_ia_202601-202601.csv"
			csv_path.write_text("x", encoding="utf-8")
			with (
				patch.object(analyze_ia, "tqdm", _DummyTqdmExtra),
				patch.object(analyze_ia, "parse_args", return_value=args),
				patch.object(analyze_ia, "_resolve_input_csv_path", return_value=csv_path),
				patch.object(analyze_ia, "_make_input_parquet_path", return_value=tmp / "nao_existe.parquet"),
				patch.object(analyze_ia, "_resolve_output_paths", return_value=(tmp / "r.html", tmp / "r.csv", tmp / "r.parquet")),
				patch.object(analyze_ia, "_load_input_csv", return_value=input_df),
				patch.object(analyze_ia, "_load_analysis_from_score_panel", return_value=analysis_df) as panel_mock,
				patch.object(analyze_ia, "_load_payments_by_ids", return_value=payments_df),
				patch.object(analyze_ia, "_load_base_bp_by_destino", return_value=bp_df),
				patch.object(analyze_ia, "_ensure_proxy_configured_for_bedrock") as proxy_mock,
				patch.object(analyze_ia, "_prepare_token") as token_mock,
				patch.object(analyze_ia, "_build_bedrock_client", return_value=BrokenClient()),
				patch.object(analyze_ia, "_log_note") as note_mock,
				patch.object(analyze_ia, "log_execution_event"),
				patch.object(analyze_ia, "_save_outputs") as save_mock,
			):
				analyze_ia.main()
		panel_mock.assert_called_once()
		proxy_mock.assert_called_once_with(non_interactive=True, skip_proxy_setup=True)
		token_mock.assert_called_once()
		note_mock.assert_called_once()
		rows = save_mock.call_args.kwargs["rows"]
		self.assertEqual([r["id"] for r in rows], ["1", "2"])
		self.assertEqual(rows[0]["modelos_detectaram"], ["isoforest", "lof"])
		self.assertEqual(rows[1]["n_modelos_sinalizado"], 2)
		self.assertTrue(rows[0]["llm_bruto"].startswith("LLM_ERROR:"))
		self.assertEqual((rows[0]["nome"], rows[0]["txt_hist_completo"]), ("", ""))
		self.assertEqual(rows[1]["mont_mi_original"], -5.0)

	def test_prepare_token_uses_bedrock_var_when_bedroc_missing(self):
		with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "tk"}, clear=True):
			with patch.object(analyze_ia, "_load_env_local", return_value=None):
				analyze_ia._prepare_token()
			self.assertEqual(os.environ.get("AWS_BEARER_TOKEN_BEDROC"), "tk")

	def test_load_env_local_parses_export_comments_and_quotes(self):
		with tempfile.TemporaryDirectory() as tmpdir:
			env_file = Path(tmpdir) / ".env.local"
			env_file.write_text("# comentario\n\nSEM_IGUAL\nexport CHAVE_A='a'\n=vazio\nCHAVE_B=\"b\"\n", encoding="utf-8")
			with patch.dict(os.environ, {}, clear=True):
				analyze_ia._load_env_local(env_file)
				self.assertEqual((os.environ.get("CHAVE_A"), os.environ.get("CHAVE_B")), ("a", "b"))
				self.assertNotIn("SEM_IGUAL", os.environ)
			analyze_ia._load_env_local(Path(tmpdir) / "nao_existe")

	def test_ensure_proxy_skip_and_interactive_paths(self):
		with patch.object(analyze_ia, "_log_note") as note_mock:
			analyze_ia._ensure_proxy_configured_for_bedrock(skip_proxy_setup=True)
		note_mock.assert_called_once()
		clean_env = {k: "" for k in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy",
									"PROXY_USER", "PROXY_PASSWORD", "ANALYZE_IA_SKIP_PROXY_SETUP"]}
		with (
			patch.dict(os.environ, clean_env, clear=False),
			patch("sys.stdin.isatty", return_value=True),
			patch.object(analyze_ia, "_log_note"),
			patch("analyze_ia.proxy_helper.configure_proxy_interactive") as interactive,
		):
			analyze_ia._ensure_proxy_configured_for_bedrock()
		interactive.assert_called_once()

	def test_make_input_parquet_path_explicit(self):
		self.assertEqual(analyze_ia._make_input_parquet_path(Path("x.csv"), "a/b.parquet"), Path("a/b.parquet"))

	def test_safe_helpers_handle_missing_values(self):
		self.assertEqual(analyze_ia._safe_strip(pd.NA), "")
		self.assertEqual(analyze_ia._safe_strip(float("nan")), "")
		self.assertEqual(analyze_ia._safe_strip(" a "), "a")
		self.assertEqual(analyze_ia._safe_int("x", default=7), 7)
		self.assertEqual(analyze_ia._safe_int(float("nan"), default=3), 3)
		self.assertEqual(analyze_ia._canonical_doc_number(pd.NA), "")
		self.assertFalse(analyze_ia._is_missing_scalar([None]))
		self.assertIsNone(analyze_ia._parse_score_r_pct(float("nan")))
		self.assertEqual(analyze_ia._parse_score_r_pct(12), 12.0)
		self.assertIsNone(analyze_ia._parse_brl_number(float("nan")))
