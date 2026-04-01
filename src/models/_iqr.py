from pathlib import Path
from typing import Any
from datetime import datetime
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event, _format_brl_series
from paths import DICT_IQR_PATH, IQR_OUTPUT_CSV_PATH, IQR_OUTPUT_PARQUET_PATH, OUTPUT_DIR, PANEL_SCORE_PATH


def main() -> None:
	"""Gera arquivo de atipicos por IQR com base no dicionario do treino."""
	logger = get_general_logger(__file__)
	total_steps = 6
	source_path = PANEL_SCORE_PATH
	dict_path = DICT_IQR_PATH
	if not source_path.exists():
		raise FileNotFoundError(f"Arquivo nao encontrado: {source_path}")
	if not dict_path.exists():
		raise FileNotFoundError(f"Dicionario IQR nao encontrado: {dict_path}")

	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	out_csv = IQR_OUTPUT_CSV_PATH
	out_parquet = IQR_OUTPUT_PARQUET_PATH

	with tqdm(total=total_steps, desc="Pipeline IQR", unit="etapa") as pbar:
		step_start = datetime.now()
		df = pd.read_parquet(source_path)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"1/{total_steps} - carregar painel_score",
			start_time=step_start,
			end_time=step_end,
			result=f"registros_lidos={len(df)}",
		)
		pbar.set_postfix_str(f"lidos={len(df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(df)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"2/{total_steps} - validar colunas obrigatorias",
			start_time=step_start,
			end_time=step_end,
			result="colunas_ok",
		)
		pbar.update(1)

		step_start = datetime.now()
		df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")
		df = _prepare_account_keys(df)
		df["area_depto"] = df["area_depto"].astype(str)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"3/{total_steps} - preparar chaves",
			start_time=step_start,
			end_time=step_end,
			result=f"registros_preparados={len(df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_df = _load_iqr_dictionary(dict_path)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"4/{total_steps} - carregar dicionario iqr",
			start_time=step_start,
			end_time=step_end,
			result=f"pares_destino_area={len(dict_df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		out_df = _build_output(df, dict_df)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"5/{total_steps} - detectar atipicos",
			start_time=step_start,
			end_time=step_end,
			result=f"atipicos={len(out_df)}",
		)
		pbar.set_postfix_str(f"atipicos={len(out_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_save_parquet(out_df, out_parquet)
		_save_csv_brl(out_df, out_csv)
		step_end = datetime.now()
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"6/{total_steps} - gravar parquet e csv",
			start_time=step_start,
			end_time=step_end,
			result=f"parquet_registros={len(out_df)}",
		)
		pbar.update(1)

	print(f"CSV salvo: {out_csv}")
	print(f"Parquet salvo: {out_parquet}")
	print(f"Total de registros atipicos: {len(out_df):,}")


def _validate_required_columns(df: pd.DataFrame) -> None:
	"""Valida a presenca das colunas obrigatorias no painel informado."""
	required_cols = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"destino",
		"area_depto",
		"data_lancto",
		"mont_mi",
	]
	missing = [c for c in required_cols if c not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes: {missing}")


def _prepare_account_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Prepara as chaves de conta e normaliza campos de referencia para o calculo IQR."""
	df = df.copy()
	df["destino"] = df["destino"].astype(str)

	df["mont_mi"] = pd.to_numeric(df["mont_mi"], errors="coerce")

	return df


def _format_brl_number(value: Any) -> str:
	"""Mantem compatibilidade com formatacao BRL escalar usando helper vetorizado."""
	return str(_format_brl_series(pd.Series([value], dtype="float64")).iloc[0])


def _load_iqr_dictionary(path: Path) -> pd.DataFrame:
	"""Carrega e valida o dicionario IQR usado para enriquecimento de referencia."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)

	rows = payload.get("rows", [])
	if not isinstance(rows, list):
		raise ValueError("Formato invalido de dict_iqr.json: campo 'rows' deve ser lista")

	dict_df = pd.DataFrame(rows)
	required_cols = ["destino", "area_depto", "iqr", "lower_bound", "upper_bound", "avg", "median"]
	missing = [c for c in required_cols if c not in dict_df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes no dicionario IQR: {missing}")

	dict_df["destino"] = dict_df["destino"].astype(str)
	dict_df["area_depto"] = dict_df["area_depto"].astype(str)
	for col in ["iqr", "lower_bound", "upper_bound", "avg", "median"]:
		dict_df[col] = pd.to_numeric(dict_df[col], errors="coerce")
	for col in ["n_obs", "n_unique_mont_mi"]:
		if col in dict_df.columns:
			dict_df[col] = pd.to_numeric(dict_df[col], errors="coerce")
		else:
			dict_df[col] = pd.Series([pd.NA] * len(dict_df), dtype="Float64")

	if dict_df["median"].isna().all():
		raise ValueError("Dicionario IQR invalido: coluna 'median' sem valores validos")

	return dict_df


def _build_output(df: pd.DataFrame, dict_df: pd.DataFrame) -> pd.DataFrame:
	"""Constroi o dataframe final de saida com registros classificados como atipicos."""
	dict_pair = dict_df.rename(columns={
		"iqr": "iqr_pair",
		"lower_bound": "lower_bound_pair",
		"upper_bound": "upper_bound_pair",
		"avg": "avg_pair",
		"median": "median_pair",
		"n_obs": "n_obs_pair",
		"n_unique_mont_mi": "n_unique_mont_mi_pair",
	})

	enriched = df.merge(
		dict_pair,
		on=["destino", "area_depto"],
		how="left",
		validate="many_to_one",
	)

	enriched["iqr"] = enriched["iqr_pair"]
	enriched["lower_bound"] = enriched["lower_bound_pair"]
	enriched["upper_bound"] = enriched["upper_bound_pair"]
	enriched["avg"] = enriched["avg_pair"]
	enriched["median"] = enriched["median_pair"]
	enriched["n_obs"] = enriched["n_obs_pair"]
	enriched["n_unique_mont_mi"] = enriched["n_unique_mont_mi_pair"]
	enriched["iqr_nivel"] = "no_match"
	enriched.loc[enriched["iqr_pair"].notna(), "iqr_nivel"] = "par_destino_area_depto"

	valid_iqr_mask = pd.to_numeric(enriched["iqr"], errors="coerce").fillna(0.0) > 0.0
	enriched["atipico"] = (
		valid_iqr_mask
		& (
			(enriched["mont_mi"] > enriched["upper_bound"])
			| (enriched["mont_mi"] < enriched["lower_bound"])
		)
	).astype("int8")
	enriched["atipico"] = enriched["atipico"].fillna(0).astype("int8")

	selected_cols = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"destino",
		"area_depto",
		"data_lancto",
		"mont_mi",
		"iqr",
		"upper_bound",
		"lower_bound",
		"atipico",
		"iqr_nivel",
		"avg",
		"median",
		"n_obs",
		"n_unique_mont_mi",
	]

	out_df = enriched.loc[enriched["atipico"] == 1, selected_cols].copy()
	out_df["data_lancto"] = pd.to_datetime(out_df["data_lancto"], errors="coerce")
	return out_df


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
	"""Salva o dataframe em arquivo parquet com compressao."""
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, path, compression="snappy")


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	"""Salva o dataframe em CSV no padrao brasileiro."""
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")

	money_cols = {
		"mont_mi",
		"iqr",
		"upper_bound",
		"lower_bound",
		"avg",
		"median",
		"atipico_degree",
	}
	shap_columns = [col for col in csv_df.columns if col.lower().startswith("shap")]
	columns_to_format = [
		col for col in csv_df.columns if col in money_cols or col in shap_columns
	]

	for col in columns_to_format:
		csv_df[col] = _format_brl_series(csv_df[col])

	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	main()


