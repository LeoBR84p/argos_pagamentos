from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, overload
import gc
import json
import sys
from typing import cast

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.neighbors import KernelDensity
from tqdm import tqdm

from config import (
	KDEADAPTIVE_ALPHA,
	KDEADAPTIVE_CONTAMINATION,
	KDEADAPTIVE_GLOBAL_TRAIN_CAP,
	KDEADAPTIVE_H_CLIP_MAX,
	KDEADAPTIVE_H_CLIP_MIN,
	KDEADAPTIVE_H_GLOBAL_MIN,
	KDEADAPTIVE_MIN_LANCAMENTOS,
	KDEADAPTIVE_RANDOM_STATE,
	KDEADAPTIVE_SCORE_CHUNK_SIZE,
	KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
	KDEADAPTIVE_SIZE_BUCKET_Q1,
	KDEADAPTIVE_SIZE_BUCKET_Q2,
	KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
	KDEADAPTIVE_SCALE_EPSILON,
	KDEADAPTIVE_THRESHOLD_STABILITY_ALERT,
	KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
)
from helpers import _format_brl_series, get_drift_logger, get_general_logger, log_drift_event, log_execution_event
from paths import (
	DICT_IQR_PATH,
	KDEADAPTIVE_META_PATH,
	KDEADAPTIVE_MODEL_PATH,
	KDEADAPTIVE_OUTPUT_CSV_PATH,
	KDEADAPTIVE_OUTPUT_PARQUET_PATH,
	MODELS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
	RULER_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = KDEADAPTIVE_MODEL_PATH
MODEL_META_PATH = KDEADAPTIVE_META_PATH
OUTPUT_CSV_PATH = KDEADAPTIVE_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = KDEADAPTIVE_OUTPUT_PARQUET_PATH

KDE_FEATURE_COLUMNS = ["mont_mi_z", "log1p_var_median_3m", "dias_ultimo", "sin_data", "cos_data"]

SIZE_BUCKET_SMALL = "small"
SIZE_BUCKET_MEDIUM = "medium"
SIZE_BUCKET_LARGE = "large"
SIZE_BUCKETS = [SIZE_BUCKET_SMALL, SIZE_BUCKET_MEDIUM, SIZE_BUCKET_LARGE]
SIZE_BUCKET_MIN_GROUPS = int(KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS)
_GC_COLLECT_INTERVAL = 500

OUTPUT_COLUMNS = [
	"id",
	"emp",
	"no_doc",
	"tipo_doc",
	"destino",
	"area_depto",
	"data_lancto",
	"mont_mi",
	"mont_mi_z",
	"atipico",
	"atipico_degree",
	"is_new_account",
	"avg",
	"median",
]

SCORE_ROW_COLUMNS = [
	"__row_idx",
	"destino",
	"area_depto",
	"atipico",
	"atipico_degree",
	"score_raw",
	"n_train",
	"size_bucket",
	"threshold_used",
	"is_fallback",
	"is_new_account",
]

LOAD_COLUMNS = sorted(
	set(
		OUTPUT_COLUMNS
		+ KDE_FEATURE_COLUMNS
		+ [
			"mont_mi_w",
			"mont_mi_wz",
		]
	)
)

GLOBAL_NORMALIZATION_COLUMNS = ("dias_ultimo", "log1p_var_median_3m")


def main() -> None:
	"""Executa o fluxo principal deste modulo."""
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 9

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		"""Executa a rotina log step da etapa."""
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline KDEAdaptive", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df, score_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_validate_required_columns(score_df, "PAINEL_FIT")
		_log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
		pbar.update(1)

		step_start = datetime.now()
		train_df = _prepare_reference_keys(train_df)
		test_df = _prepare_reference_keys(test_df)
		score_df = _prepare_reference_keys(score_df)
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		global_normalization_meta: dict[str, dict[str, float]] | str = "unavailable"
		if not RULER_PATH.exists():
			logger.warning(
				"Ruler nao encontrado em %s; seguindo sem normalizacao global para dias_ultimo/log1p_var_median_3m.",
				RULER_PATH,
			)
		else:
			try:
				ruler = _load_standardization_ruler(RULER_PATH)
				global_norm_stats = _extract_global_normalization_stats(ruler)
				train_full = _apply_global_normalization(train_full, global_norm_stats)
				test_df = _apply_global_normalization(test_df, global_norm_stats)
				score_df = _apply_global_normalization(score_df, global_norm_stats)
				global_normalization_meta = global_norm_stats
			except Exception as exc:
				logger.warning(
					"Falha ao aplicar normalizacao global via ruler (%s): %s. Seguindo sem normalizacao global.",
					RULER_PATH,
					exc,
				)
		del train_df
		gc.collect()
		train_rows_total = int(len(train_full))
		_log_step(3, "preparar chaves de referencia", step_start, f"train_rows_total={train_rows_total}")
		pbar.update(1)

		step_start = datetime.now()
		kde_models, global_kde, train_stats = _train_kde_models(train_full)
		_log_step(
			4,
			"treinar kdes por conta e global",
			step_start,
			(
				f"kde_models={train_stats['kde_models_trained']}; "
				f"fallback_train_groups={train_stats['train_groups_fallback']}; "
				f"global_cap={KDEADAPTIVE_GLOBAL_TRAIN_CAP}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		_stream_payload = _stream_group_scores(
			train_full,
			kde_models=kde_models,
			global_kde=global_kde,
			include_group_ids=True,
		)
		if len(_stream_payload) == 4:
			_stream_scores, _stream_is_fallback, _stream_n_train, _stream_group_ids = cast(
				tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
				_stream_payload,
			)
		else:
			_stream_scores, _stream_is_fallback, _stream_n_train = cast(
				tuple[np.ndarray, np.ndarray, np.ndarray],
				_stream_payload,
			)
			_stream_group_ids = np.arange(_stream_scores.shape[0], dtype=np.int64)
		individual_scores = _stream_scores[~_stream_is_fallback]
		individual_scores = individual_scores[np.isfinite(individual_scores)]
		global_scores = _stream_scores[_stream_is_fallback]
		global_scores = global_scores[np.isfinite(global_scores)]
		all_scores = _stream_scores[np.isfinite(_stream_scores)]

		threshold = _quantile_threshold(individual_scores if individual_scores.size > 0 else all_scores, KDEADAPTIVE_CONTAMINATION)
		threshold_global = _quantile_threshold(global_scores if global_scores.size > 0 else all_scores, KDEADAPTIVE_CONTAMINATION)
		thresholds_by_size = _compute_thresholds_by_size_from_arrays(
			_stream_scores,
			_stream_is_fallback,
			_stream_n_train,
			KDEADAPTIVE_CONTAMINATION,
			group_id_arr=_stream_group_ids,
		)
		train_rows_scored = int(len(_stream_scores))
		del _stream_scores, _stream_is_fallback, _stream_n_train, _stream_group_ids
		gc.collect()
		_log_step(
			5,
			"calcular thresholds",
			step_start,
			(
				f"threshold={threshold:.6f}; "
				f"threshold_global={threshold_global:.6f}; "
				f"size_thresholds_enabled={bool(thresholds_by_size.get('enabled', False))}; "
				f"train_rows_scored={train_rows_scored}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		test_payload = _stream_group_scores(
			test_df,
			kde_models=kde_models,
			global_kde=global_kde,
			include_group_ids=True,
		)
		if len(test_payload) == 4:
			test_scores, test_is_fallback, test_n_train, test_group_ids = cast(
				tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
				test_payload,
			)
		else:
			test_scores, test_is_fallback, test_n_train = cast(
				tuple[np.ndarray, np.ndarray, np.ndarray],
				test_payload,
			)
			test_group_ids = np.arange(test_scores.shape[0], dtype=np.int64)
		test_individual_scores = test_scores[~test_is_fallback]
		test_individual_scores = test_individual_scores[np.isfinite(test_individual_scores)]
		test_global_scores = test_scores[test_is_fallback]
		test_global_scores = test_global_scores[np.isfinite(test_global_scores)]
		test_all_scores = test_scores[np.isfinite(test_scores)]
		threshold_test_calibrated = _quantile_threshold(
			test_individual_scores if test_individual_scores.size > 0 else test_all_scores,
			KDEADAPTIVE_CONTAMINATION,
		)
		threshold_global_test_calibrated = _quantile_threshold(
			test_global_scores if test_global_scores.size > 0 else test_all_scores,
			KDEADAPTIVE_CONTAMINATION,
		)
		thresholds_by_size_test = _compute_thresholds_by_size_from_arrays(
			test_scores,
			test_is_fallback,
			test_n_train,
			KDEADAPTIVE_CONTAMINATION,
			group_id_arr=test_group_ids,
		)
		threshold_train = float(threshold)
		threshold_delta_abs = abs(threshold_train - threshold_test_calibrated)
		threshold_delta_rel = threshold_delta_abs / threshold_train if abs(threshold_train) > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(KDEADAPTIVE_THRESHOLD_STABILITY_ALERT))
		threshold = float(threshold_test_calibrated)
		threshold_global = float(threshold_global_test_calibrated)
		thresholds_by_size = thresholds_by_size_test
		_log_step(
			6,
			"calibrar threshold no painel_test",
			step_start,
			(
				f"threshold_test_calibrated={threshold_test_calibrated:.6f}; "
				f"threshold_global_test_calibrated={threshold_global_test_calibrated:.6f}; "
				f"threshold_delta_abs={threshold_delta_abs:.6f}; "
				f"threshold_delta_rel={threshold_delta_rel:.6f}; "
				f"threshold_stability_warning={threshold_stability_warning}"
			),
		)
		if threshold_stability_warning:
			logger.warning(
				"KDEAdaptive threshold instability detected: train=%.6f, test=%.6f, delta_abs=%.6f, delta_rel=%.6f, alert=%.6f",
				threshold_train,
				threshold_test_calibrated,
				threshold_delta_abs,
				threshold_delta_rel,
				float(KDEADAPTIVE_THRESHOLD_STABILITY_ALERT),
			)
		del test_scores, test_is_fallback, test_n_train, test_group_ids
		del test_df
		gc.collect()
		pbar.update(1)

		step_start = datetime.now()
		score_groups_df = _build_score_groups(
			score_df,
			kde_models=kde_models,
			global_kde=global_kde,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
			by_row=True,
		)
		score_rows_scored = int(len(score_groups_df))
		score_groups = int(score_groups_df[["destino", "area_depto"]].drop_duplicates().shape[0]) if score_rows_scored > 0 else 0
		score_groups_fallback = int(
			score_groups_df.loc[score_groups_df["is_fallback"], ["destino", "area_depto"]].drop_duplicates().shape[0]
		) if score_rows_scored > 0 else 0
		n_kde_models_trained = int(
			score_groups_df.loc[~score_groups_df["is_fallback"], ["destino", "area_depto"]].drop_duplicates().shape[0]
		) if score_rows_scored > 0 else 0
		score_groups_individual = int(n_kde_models_trained)
		n_kde_models_fallback = int(score_groups_fallback)
		_log_step(
			7,
			"pontuar score por lancamento",
			step_start,
			(
				f"score_rows={score_rows_scored}; "
				f"score_groups={score_groups}; "
				f"score_groups_fallback={score_groups_fallback}; "
				f"atipico_rows={int((score_groups_df['atipico'] == 1).sum())}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		merge_cols = ["__row_idx", "atipico", "atipico_degree", "is_new_account", "is_fallback", "score_raw"]
		work_score_df = score_df.reset_index(drop=True).copy()
		work_score_df["__row_idx"] = np.arange(len(work_score_df), dtype=np.int64)
		if "__row_idx" in score_groups_df.columns:
			result_df = work_score_df.merge(score_groups_df[merge_cols], on="__row_idx", how="left", validate="one_to_one")
			result_df = result_df.drop(columns=["__row_idx"])
		else:
			compat_cols = ["destino", "area_depto", "atipico", "atipico_degree", "is_new_account", "is_fallback", "score_raw"]
			result_df = work_score_df.merge(
				score_groups_df[compat_cols],
				on=["destino", "area_depto"],
				how="left",
				validate="many_to_one",
			)
			result_df = result_df.drop(columns=["__row_idx"])
		score_rows_after_merge = int(len(result_df))
		if score_rows_after_merge != int(len(score_df)):
			raise ValueError(
				"Integridade violada no merge de score por lancamento: "
				f"score_rows={len(score_df)}; score_rows_after_merge={score_rows_after_merge}"
			)

		result_df["atipico"] = pd.to_numeric(result_df["atipico"], errors="coerce").fillna(0).astype(np.int8)
		result_df["atipico_degree"] = pd.to_numeric(result_df["atipico_degree"], errors="coerce").fillna(0.0)
		result_df["is_new_account"] = result_df["is_new_account"].fillna(True).astype(bool)
		result_df["is_fallback"] = result_df["is_fallback"].fillna(True).astype(bool)

		dict_pair_df = _load_iqr_dictionary(DICT_IQR_PATH)
		global_avg, global_median = _build_global_reference_stats(train_full)
		result_df = _enrich_with_reference_stats(result_df, dict_pair_df, global_avg, global_median)

		anomaly_rows_before_filter = int((result_df["atipico"] == 1).sum())
		anomaly_groups = int(score_groups_df.loc[score_groups_df["atipico"] == 1, ["destino", "area_depto"]].drop_duplicates().shape[0])
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_log_step(8, "propagar scores, enriquecer e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		all_stats = _compute_degree_stats(pd.to_numeric(score_groups_df["atipico_degree"], errors="coerce").to_numpy(dtype=np.float64, copy=False))
		anomaly_stats = _compute_degree_stats(
			score_groups_df.loc[score_groups_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float64, copy=False)
		)

		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="kdeadaptive",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold": threshold,
				"threshold_global": threshold_global,
				"thresholds_by_size_enabled": bool(thresholds_by_size.get("enabled", False)),
				"thresholds_by_size": thresholds_by_size.get("thresholds", {}),
				"size_bucket_cuts": thresholds_by_size.get("cuts", {}),
				"size_bucket_counts": thresholds_by_size.get("counts", {}),
				"threshold_test_calibrated": threshold_test_calibrated,
				"score_rows": int(len(score_df)),
				"anomaly_rows": anomaly_rows_before_filter,
				"taxa_efetiva": (
					float(anomaly_rows_before_filter) / float(len(score_df))
					if int(len(score_df)) > 0
					else 0.0
				),
				"score_groups": score_groups,
				"score_groups_fallback": score_groups_fallback,
			},
		)

		_persist_model(
			kde_models=kde_models,
			global_kde=global_kde,
			feature_names=KDE_FEATURE_COLUMNS,
			threshold=threshold,
			threshold_global=threshold_global,
			thresholds_by_size=thresholds_by_size,
			threshold_test_calibrated=threshold_test_calibrated,
			threshold_delta_abs=threshold_delta_abs,
			threshold_delta_rel=threshold_delta_rel,
			threshold_stability_warning=threshold_stability_warning,
			n_kde_models_trained=n_kde_models_trained,
			n_kde_models_fallback=n_kde_models_fallback,
			score_groups_individual=score_groups_individual,
			n_train_distribution=train_stats["n_train_distribution"],
			score_groups=score_groups,
			score_groups_fallback=score_groups_fallback,
			score_rows=int(len(score_df)),
			score_rows_after_merge=score_rows_after_merge,
			anomaly_rows=anomaly_rows_before_filter,
			anomaly_groups=anomaly_groups,
			train_rows_total=train_rows_total,
			taxa_efetiva=(
				float(anomaly_rows_before_filter) / float(len(score_df))
				if int(len(score_df)) > 0
				else 0.0
			),
			global_normalization=global_normalization_meta,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
		)
		_save_outputs(result_df)
		_log_step(9, "persistir modelo e saidas", step_start, f"modelo={MODEL_PATH.name}; meta={MODEL_META_PATH.name}; parquet_registros={len(result_df)}")
		pbar.update(1)

	logger.info("CSV salvo: %s", OUTPUT_CSV_PATH)
	logger.info("Parquet salvo: %s", OUTPUT_PARQUET_PATH)
	logger.info("Modelo salvo: %s", MODEL_PATH)
	logger.info("Metadados salvos: %s", MODEL_META_PATH)
	logger.info("Total de registros atipicos: %s", f"{len(result_df):,}")
	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	"""Carrega os paineis de treino, teste e score a partir dos caminhos configurados."""
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(TRAIN_PATH), _read_panel(TEST_PATH), _read_panel(SCORE_PATH)


def _read_panel(path: Path) -> pd.DataFrame:
	"""Le um painel em parquet selecionando apenas as colunas necessarias."""
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	"""Valida a presenca das colunas obrigatorias no painel informado."""
	required = ["id", "emp", "no_doc", "tipo_doc", "destino", "area_depto", "data_lancto"] + KDE_FEATURE_COLUMNS
	missing = [col for col in required if col not in df.columns and not (col == "mont_mi_z" and "mont_mi_wz" in df.columns)]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")
	if "mont_mi" not in df.columns and "mont_mi_w" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi' ou 'mont_mi_w'")


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Normaliza chaves e colunas de referencia para uso consistente no pipeline."""
	work = df.copy()
	work["destino"] = work["destino"].astype(str).str.strip()
	work["area_depto"] = work["area_depto"].fillna("AUTO").astype(str).str.strip().replace("", "AUTO")
	base_col = "mont_mi" if "mont_mi" in work.columns else "mont_mi_w"
	if base_col not in work.columns:
		raise KeyError("Coluna obrigatoria ausente para calculo monetario: mont_mi ou mont_mi_w")
	work["mont_mi"] = pd.to_numeric(work[base_col], errors="coerce")
	if "mont_mi_z" not in work.columns and "mont_mi_wz" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_wz"], errors="coerce")
	if "mont_mi_z" in work.columns:
		work["mont_mi_z"] = pd.to_numeric(work["mont_mi_z"], errors="coerce")
	work["data_lancto"] = pd.to_datetime(work["data_lancto"].to_numpy(copy=False), errors="coerce")
	return work


def _load_standardization_ruler(path: Path) -> dict[str, dict[str, float]]:
	"""Carrega a regua de padronizacao global de features numericas."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)
	return {
		feature: {
			"mean": float(stats["mean"]),
			"std": float(stats["std"]),
		}
		for feature, stats in payload.items()
	}


def _extract_global_normalization_stats(ruler: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
	"""Extrai e valida estatisticas globais de normalizacao para colunas selecionadas."""
	stats: dict[str, dict[str, float]] = {}
	for col in GLOBAL_NORMALIZATION_COLUMNS:
		if col not in ruler:
			raise KeyError(f"Ruler sem coluna obrigatoria para normalizacao global: {col}")
		if "mean" not in ruler[col] or "std" not in ruler[col]:
			raise KeyError(f"Ruler sem chaves obrigatorias em {col}: esperado mean/std")
		mean = float(ruler[col]["mean"])
		std = float(ruler[col]["std"])
		if not np.isfinite(mean):
			raise ValueError(f"Ruler invalido para {col}: mean nao finito")
		if not np.isfinite(std) or std == 0.0:
			std = 1.0
		stats[col] = {"mean": mean, "std": std}
	return stats


def _apply_global_normalization(df: pd.DataFrame, stats: dict[str, dict[str, float]]) -> pd.DataFrame:
	"""Aplica z-score global em dias_ultimo e log1p_var_median_3m usando o ruler."""
	work = df.copy()
	for col in GLOBAL_NORMALIZATION_COLUMNS:
		work[col] = pd.to_numeric(work[col], errors="coerce")
		work[col] = (work[col] - float(stats[col]["mean"])) / float(stats[col]["std"])
	return work


def _resolve_feature_series(df: pd.DataFrame, feature_name: str) -> pd.Series:
	"""Resolve a serie de feature correspondente, considerando aliases de coluna."""
	if feature_name == "mont_mi_z":
		source_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	else:
		source_col = feature_name
	if source_col not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente para KDEAdaptive: {source_col}")
	return df[source_col]


def _extract_kde_features(df: pd.DataFrame, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
	"""Extrai e sanitiza as features usadas no KDE.

	Args:
		df: Painel de entrada contendo as colunas de features.
		feature_names: Lista ordenada de features esperadas pelo modelo.

	Returns:
		Uma tupla ``(matrix, valid_mask)``, onde ``matrix`` e a matriz ``(N, F)`` em
		``float64`` com NaN/inf tratados e ``valid_mask`` indica quais linhas eram
		integralmente finitas antes da sanitização.
	"""
	columns: list[np.ndarray] = []
	for feature_name in feature_names:
		series = _resolve_feature_series(df, feature_name)
		columns.append(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False))

	if not columns:
		empty = np.empty((len(df), 0), dtype=np.float64)
		return empty, np.ones((len(df),), dtype=bool)

	matrix = np.column_stack(columns).astype(np.float64, copy=False)
	valid_mask = np.all(np.isfinite(matrix), axis=1)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	return matrix, valid_mask


def _sample_group_indices(
	indices: np.ndarray,
	data_lancto_series: pd.Series,
	cap: int,
	random_state: int,
) -> np.ndarray:
	"""Realiza amostragem estratificada temporal de indices de treino.

	Args:
		indices: Indices candidatos de uma conta/grupo no painel.
		data_lancto_series: Serie de datas usada para estratificacao mensal.
		cap: Limite maximo de amostras a manter no grupo.
		random_state: Semente para reprodutibilidade da amostragem.

	Returns:
		Array de indices selecionados (ordenado), preservando cobertura de meses
		quando o grupo excede ``cap``.
	"""
	idx = np.asarray(indices, dtype=np.int64)
	if cap <= 0 or idx.size <= int(cap):
		return idx.copy()

	rng = np.random.default_rng(int(random_state))

	data_lancto_arr = pd.to_datetime(data_lancto_series.to_numpy(copy=False), errors="coerce").to_numpy(copy=False)

	dates_sub = data_lancto_arr[idx]
	months = dates_sub.astype("datetime64[M]")
	stratum_code = months.astype(np.int64, copy=False)

	_, inverse, counts = np.unique(stratum_code, return_inverse=True, return_counts=True)
	total_rows = int(idx.size)
	quota_float = counts.astype(np.float64) * (float(cap) / float(total_rows))
	quota = np.floor(quota_float).astype(np.int64)
	quota = np.minimum(quota, counts)

	allocated = int(quota.sum())
	remainder = max(int(cap) - allocated, 0)
	if remainder > 0:
		frac = quota_float - np.floor(quota_float)
		order = np.lexsort((-counts, -frac))
		for i in order:
			if remainder <= 0:
				break
			if quota[i] < counts[i]:
				quota[i] += 1
				remainder -= 1

	parts: list[np.ndarray] = []
	for stratum_i in range(len(counts)):
		n_take = int(quota[stratum_i])
		if n_take <= 0:
			continue
		members = idx[inverse == stratum_i]
		if n_take >= members.size:
			parts.append(members)
		else:
			pick = rng.choice(members.size, size=n_take, replace=False)
			parts.append(members[pick])

	if not parts:
		return np.empty((0,), dtype=np.int64)

	selected = np.concatenate(parts).astype(np.int64, copy=False)
	if selected.size > int(cap):
		pick = rng.choice(selected.size, size=int(cap), replace=False)
		selected = selected[pick]

	selected.sort(kind="stable")
	return selected


def _fit_kde_account(X_train: np.ndarray, alpha: float, h_clip_min: float, h_clip_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
	"""Ajusta o KDE adaptativo de um grupo de treino.

	A estrategia usa um KDE piloto para estimar densidade local e derivar
	``bandwidth`` por amostra via fator de Abramson (``lambda_local``), com
	clip inferior/superior para estabilidade numerica.

	Args:
		X_train: Matriz de treino ``(N, F)`` com features numericas.
		alpha: Intensidade da adaptacao local de bandwidth.
		h_clip_min: Multiplicador minimo relativo ao bandwidth global.
		h_clip_max: Multiplicador maximo relativo ao bandwidth global.

	Returns:
		Tupla ``(X_scaled, h_local, scaler_mean, scaler_scale, h_global)`` pronta
		para inferencia no scoring adaptativo.
	"""
	if X_train.ndim != 2 or X_train.shape[0] == 0:
		raise ValueError("X_train invalido para _fit_kde_account")

	scaler_mean = X_train.mean(axis=0).astype(np.float64, copy=False)
	scaler_scale = X_train.std(axis=0, ddof=0).astype(np.float64, copy=False)
	scaler_scale = np.where(scaler_scale < float(KDEADAPTIVE_SCALE_EPSILON), 1.0, scaler_scale)
	X_scaled = ((X_train - scaler_mean) / scaler_scale).astype(np.float64, copy=False)

	n_train, n_features = X_scaled.shape
	std_per_feature = np.std(X_scaled, axis=0, ddof=0).astype(np.float64, copy=False)
	std_mean = float(np.mean(std_per_feature)) if std_per_feature.size > 0 else 1.0
	h_global = float(std_mean * (float(n_train) ** (-1.0 / float(n_features + 4))))
	if not np.isfinite(h_global):
		h_global = float(KDEADAPTIVE_H_GLOBAL_MIN)
	h_global = max(float(h_global), float(KDEADAPTIVE_H_GLOBAL_MIN))

	pilot = KernelDensity(kernel="gaussian", bandwidth=h_global)
	pilot.fit(X_scaled)
	log_f_pilot = pilot.score_samples(X_scaled).astype(np.float64, copy=False)
	log_g = float(np.mean(log_f_pilot))
	lambda_local = np.exp(-float(alpha) * (log_f_pilot - log_g))

	h_local = h_global * lambda_local
	# Floor garante h_local > 0 (evita underflow no kernel gaussiano) mesmo com
	# h_clip_min == 0; usa-se o mesmo piso global aplicado a h_global.
	h_local_floor = max(h_global * float(h_clip_min), float(KDEADAPTIVE_H_GLOBAL_MIN))
	h_local = np.clip(
		h_local,
		h_local_floor,
		h_global * float(h_clip_max),
	).astype(np.float64, copy=False)
	# Sanity check final: substitui non-finite por h_global e garante > 0.
	bad_mask = ~np.isfinite(h_local) | (h_local <= 0.0)
	if bool(bad_mask.any()):
		h_local[bad_mask] = h_global
	return X_scaled.astype(np.float32, copy=False), h_local.astype(np.float32, copy=False), scaler_mean, scaler_scale, h_global


def _score_adaptive_kde(
	X_new_scaled: np.ndarray,
	X_train_scaled: np.ndarray,
	h_local: np.ndarray,
	chunk_size: int = KDEADAPTIVE_SCORE_CHUNK_SIZE,
) -> np.ndarray:
	"""Calcula log-densidade para novas amostras usando KDE adaptativo.

	A implementacao avalia o somatorio de kernels gaussianos com bandwidth local
	por amostra de treino e usa a tecnica de ``log-sum-exp`` para manter
	estabilidade numerica em lotes grandes.

	Args:
		X_new_scaled: Matriz ``(M, F)`` das amostras a pontuar em escala padrao.
		X_train_scaled: Matriz ``(N, F)`` de treino em escala padrao.
		h_local: Vetor ``(N,)`` de bandwidths locais por ponto de treino.
		chunk_size: Tamanho maximo de lote para controlar uso de memoria.

	Returns:
		Array ``(M,)`` com log-densidade estimada para cada amostra nova.
	"""
	if X_new_scaled.ndim != 2 or X_train_scaled.ndim != 2:
		raise ValueError("Entradas invalidas para _score_adaptive_kde")
	if X_new_scaled.shape[1] != X_train_scaled.shape[1]:
		raise ValueError("Dimensao de features incompatível entre score e treino")
	if X_train_scaled.shape[0] == 0:
		return np.zeros((X_new_scaled.shape[0],), dtype=np.float64)

	n_train = int(X_train_scaled.shape[0])
	n_features = int(X_train_scaled.shape[1])
	log_norm_const = -0.5 * float(n_features) * np.log(2.0 * np.pi)
	log_n = np.log(float(n_train))
	h_local_arr = np.asarray(h_local, dtype=np.float64).reshape(-1)
	if h_local_arr.shape[0] != n_train:
		raise ValueError("Tamanho de h_local incompatível com n_train")
	log_h = np.log(h_local_arr.reshape(1, -1))
	inv_h_sq = (1.0 / (h_local_arr * h_local_arr)).reshape(1, -1)

	# Limit memory pressure: avoid large temporary matrices that can freeze the system.
	bytes_per_float64 = 8
	target_working_bytes = 256 * 1024 * 1024
	chunk_cap_by_memory = max(1, target_working_bytes // max(n_train * bytes_per_float64 * 6, 1))
	chunk_step = max(1, min(int(chunk_size), int(chunk_cap_by_memory)))

	x_train_sq_norm = np.sum(X_train_scaled * X_train_scaled, axis=1, dtype=np.float64).reshape(1, -1)

	out = np.empty((X_new_scaled.shape[0],), dtype=np.float64)
	for start_idx in range(0, X_new_scaled.shape[0], chunk_step):
		end_idx = min(start_idx + chunk_step, X_new_scaled.shape[0])
		chunk = X_new_scaled[start_idx:end_idx, :].astype(np.float64, copy=False)
		chunk_sq_norm = np.sum(chunk * chunk, axis=1, dtype=np.float64).reshape(-1, 1)
		dot = chunk @ X_train_scaled.T
		sq_dist_base = chunk_sq_norm + x_train_sq_norm - (2.0 * dot)
		sq_dist_base = np.maximum(sq_dist_base, 0.0)
		sq_dist = sq_dist_base * inv_h_sq
		log_kernel = -0.5 * sq_dist + log_norm_const - float(n_features) * log_h
		log_contrib = log_kernel - log_n
		max_contrib = np.max(log_contrib, axis=1, keepdims=True)
		sum_exp = np.sum(np.exp(log_contrib - max_contrib), axis=1)
		out[start_idx:end_idx] = np.log(sum_exp) + max_contrib.ravel()
	return out


def _score_group(X_score_raw: np.ndarray, kde_entry: dict[str, Any]) -> np.ndarray:
	"""Pontua cada lancamento de um grupo com ``-log_density`` adaptativo.

	Args:
		X_score_raw: Matriz ``(M, F)`` com os lancamentos do grupo a pontuar.
		kde_entry: Artefatos do KDE do grupo (ou fallback global), incluindo
		parametros de escala e bandas locais.

	Returns:
		Array ``(M,)`` com score individual por lancamento. Valores nao finitos
		sao substituidos por zero para evitar contaminacao do pipeline.
	"""
	mean = np.asarray(kde_entry["scaler_mean"], dtype=np.float64)
	scale = np.asarray(kde_entry["scaler_scale"], dtype=np.float64)
	X_train_scaled = np.asarray(kde_entry["X_train_scaled"], dtype=np.float64)
	h_local = np.asarray(kde_entry["h_local"], dtype=np.float64)
	if X_score_raw.size == 0:
		return np.empty((0,), dtype=np.float64)
	X_score_scaled = (X_score_raw - mean) / scale
	log_density = _score_adaptive_kde(X_score_scaled, X_train_scaled, h_local)
	neg_log_density = -log_density
	return np.nan_to_num(neg_log_density, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64, copy=False)


def _iter_group_scores(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None = None,
) -> Any:
	"""Itera grupos de score e produz scores por lancamento com metadados do grupo."""
	work = df.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)
	for _grp_counter, ((destino, area_depto), grp) in enumerate(work.groupby(["destino", "area_depto"], sort=False)):
		if _grp_counter > 0 and _grp_counter % _GC_COLLECT_INTERVAL == 0:
			gc.collect()
		grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
		grp_valid_mask = valid_all[grp_idx]
		scored_idx = grp_idx[grp_valid_mask] if np.any(grp_valid_mask) else grp_idx
		X_score = X_all_raw[scored_idx, :]

		key = f"{str(destino)}|{str(area_depto)}"
		is_new_account = bool(key not in kde_models)
		is_fallback = is_new_account
		kde_entry = kde_models.get(key, global_kde)
		n_train = int(kde_entry.get("n_train", 0)) if isinstance(kde_entry, dict) else 0
		size_bucket = _size_bucket_for_n_train(n_train, thresholds_by_size)
		threshold_used = float(threshold_global) if is_fallback else float(_threshold_for_size_bucket(size_bucket, threshold, thresholds_by_size))
		raw_scores = _score_group(X_score, kde_entry)
		yield {
			"destino": str(destino),
			"area_depto": str(area_depto),
			"grp_idx": grp_idx,
			"scored_idx": scored_idx,
			"raw_scores": raw_scores,
			"is_fallback": bool(is_fallback),
			"is_new_account": bool(is_new_account),
			"n_train": int(n_train),
			"size_bucket": str(size_bucket),
			"threshold_used": float(threshold_used),
		}


def _train_global_kde(train_full: pd.DataFrame, feature_names: list[str], global_cap: int, alpha: float, h_clip_min: float, h_clip_max: float, random_state: int) -> dict[str, Any]:
	"""Treina o KDE global usado como fallback para grupos sem modelo individual."""
	X_raw, valid_mask = _extract_kde_features(train_full, feature_names)
	valid_idx = np.flatnonzero(valid_mask).astype(np.int64, copy=False)
	if valid_idx.size == 0:
		raise ValueError("Nao foi possivel treinar KDE global: nenhuma linha valida.")

	sampled_idx = _sample_group_indices(
		valid_idx,
		data_lancto_series=train_full["data_lancto"],
		cap=int(global_cap),
		random_state=int(random_state),
	)
	X_sample = X_raw[sampled_idx, :]
	X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
		X_sample,
		alpha=float(alpha),
		h_clip_min=float(h_clip_min),
		h_clip_max=float(h_clip_max),
	)
	return {
		"X_train_scaled": X_scaled,
		"h_local": h_local,
		"scaler_mean": scaler_mean,
		"scaler_scale": scaler_scale,
		"n_train": int(X_sample.shape[0]),
		"h_global": float(h_global),
	}


def _train_kde_models(train_full: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
	"""Treina modelos KDE por grupo de destino e area_depto."""
	kde_models: dict[str, dict[str, Any]] = {}
	n_train_values: list[int] = []
	train_groups_fallback = 0
	random_state_cfg = int(cast(Any, KDEADAPTIVE_RANDOM_STATE))
	work = train_full.reset_index(drop=True)
	X_all_raw, valid_all = _extract_kde_features(work, KDE_FEATURE_COLUMNS)

	for (destino, area_depto), grp in work.groupby(["destino", "area_depto"], sort=False):
		grp_idx = grp.index.to_numpy(dtype=np.int64, copy=False)
		grp_valid_mask = valid_all[grp_idx]
		grp_valid_idx = grp_idx[grp_valid_mask]
		if grp_valid_idx.size < int(KDEADAPTIVE_MIN_LANCAMENTOS):
			train_groups_fallback += 1
			continue

		sampled_idx = _sample_group_indices(
			grp_valid_idx,
			data_lancto_series=work["data_lancto"],
			cap=int(KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT),
			random_state=random_state_cfg,
		)
		X_sample = X_all_raw[sampled_idx, :]

		X_scaled, h_local, scaler_mean, scaler_scale, h_global = _fit_kde_account(
			X_sample,
			alpha=float(KDEADAPTIVE_ALPHA),
			h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
			h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
		)
		key = f"{str(destino)}|{str(area_depto)}"
		kde_models[key] = {
			"X_train_scaled": X_scaled,
			"h_local": h_local,
			"scaler_mean": scaler_mean,
			"scaler_scale": scaler_scale,
			"n_train": int(X_sample.shape[0]),
			"h_global": float(h_global),
		}
		n_train_values.append(int(X_sample.shape[0]))

	global_kde = _train_global_kde(
		train_full,
		feature_names=KDE_FEATURE_COLUMNS,
		global_cap=int(KDEADAPTIVE_GLOBAL_TRAIN_CAP),
		alpha=float(KDEADAPTIVE_ALPHA),
		h_clip_min=float(KDEADAPTIVE_H_CLIP_MIN),
		h_clip_max=float(KDEADAPTIVE_H_CLIP_MAX),
		random_state=random_state_cfg,
	)

	stats = {
		"kde_models_trained": int(len(kde_models)),
		"train_groups_fallback": int(train_groups_fallback),
		"n_train_distribution": _compute_n_train_distribution(np.asarray(n_train_values, dtype=np.float64)),
	}
	return kde_models, global_kde, stats


@overload
def _stream_group_scores(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	include_group_ids: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	...


@overload
def _stream_group_scores(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	include_group_ids: Literal[True],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	...


def _stream_group_scores(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	include_group_ids: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Retorna arrays de score individual por lancamento para calibracao de limiares.

	Args:
		df: Painel de entrada para extracao de scores.
		kde_models: Modelos KDE por conta/departamento.
		global_kde: Modelo fallback para grupos sem KDE proprio.

	Returns:
		Quando ``include_group_ids=False``, retorna um score agregado por grupo em
		``(score_raw, is_fallback, n_train)`` para compatibilidade retroativa.
		Quando ``include_group_ids=True``, retorna valores por lancamento em
		``(score_raw, is_fallback, n_train, group_id)``.
	"""
	score_raw_list: list[float] = []
	is_fallback_list: list[bool] = []
	n_train_list: list[int] = []
	group_id_list: list[int] = []
	for group_id, item in enumerate(_iter_group_scores(
		df,
		kde_models=kde_models,
		global_kde=global_kde,
		threshold=0.0,
		threshold_global=0.0,
		thresholds_by_size=None,
	)):
		raw_scores = np.asarray(item["raw_scores"], dtype=np.float64)
		if raw_scores.size == 0:
			continue
		if include_group_ids:
			score_raw_list.extend(raw_scores.tolist())
			is_fallback_list.extend([bool(item["is_fallback"])] * int(raw_scores.size))
			n_train_list.extend([int(item["n_train"])] * int(raw_scores.size))
			group_id_list.extend([int(group_id)] * int(raw_scores.size))
		else:
			valid_scores = raw_scores[np.isfinite(raw_scores)]
			if valid_scores.size == 0:
				continue
			score_raw_list.append(float(valid_scores.mean()))
			is_fallback_list.append(bool(item["is_fallback"]))
			n_train_list.append(int(item["n_train"]))
	base = (
		np.array(score_raw_list, dtype=np.float64),
		np.array(is_fallback_list, dtype=bool),
		np.array(n_train_list, dtype=np.int64),
	)
	if not include_group_ids:
		return base
	return base + (np.array(group_id_list, dtype=np.int64),)


def _build_score_groups(
	df: pd.DataFrame,
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any] | None = None,
	by_row: bool = False,
) -> pd.DataFrame:
	"""Monta score por lancamento com atipico e grau usando limiar aplicavel.

	Args:
		df: Painel de score a ser pontuado.
		kde_models: Modelos KDE por conta/departamento.
		global_kde: Modelo fallback para grupos sem modelo individual.
		threshold: Limiar base para grupos com KDE individual.
		threshold_global: Limiar para grupos em fallback global.
		thresholds_by_size: Limiar opcional por faixa de ``n_train``.

	Returns:
		DataFrame no nivel de lancamento quando ``by_row=True``. Por
		compatibilidade retroativa, quando ``by_row=False`` agrega por grupo
		``(destino, area_depto)``.
	"""
	work = df.reset_index(drop=True)
	result = pd.DataFrame(
		{
			"__row_idx": np.arange(len(work), dtype=np.int64),
			"destino": work["destino"].astype(str).to_numpy(copy=False),
			"area_depto": work["area_depto"].astype(str).to_numpy(copy=False),
			"atipico": np.zeros(len(work), dtype=np.int8),
			"atipico_degree": np.zeros(len(work), dtype=np.float64),
			"score_raw": np.zeros(len(work), dtype=np.float64),
			"n_train": np.zeros(len(work), dtype=np.int64),
			"size_bucket": np.full(len(work), SIZE_BUCKET_MEDIUM, dtype=object),
			"threshold_used": np.zeros(len(work), dtype=np.float64),
			"is_fallback": np.ones(len(work), dtype=bool),
			"is_new_account": np.ones(len(work), dtype=bool),
		}
	)

	for item in _iter_group_scores(
		work,
		kde_models=kde_models,
		global_kde=global_kde,
		threshold=threshold,
		threshold_global=threshold_global,
		thresholds_by_size=thresholds_by_size,
	):
		grp_idx = np.asarray(item["grp_idx"], dtype=np.int64)
		scored_idx = np.asarray(item["scored_idx"], dtype=np.int64)
		raw_scores = np.asarray(item["raw_scores"], dtype=np.float64)
		threshold_used = float(item["threshold_used"])

		result.loc[grp_idx, "n_train"] = int(item["n_train"])
		result.loc[grp_idx, "size_bucket"] = str(item["size_bucket"])
		result.loc[grp_idx, "threshold_used"] = threshold_used
		result.loc[grp_idx, "is_fallback"] = bool(item["is_fallback"])
		result.loc[grp_idx, "is_new_account"] = bool(item["is_new_account"])

		if raw_scores.size == 0:
			continue

		finite_mask = np.isfinite(raw_scores)
		if not np.any(finite_mask):
			continue
		scored_idx = scored_idx[finite_mask]
		raw_scores = raw_scores[finite_mask]

		result.loc[scored_idx, "score_raw"] = raw_scores
		atipico = (raw_scores > threshold_used).astype(np.int8, copy=False)
		result.loc[scored_idx, "atipico"] = atipico
		result.loc[scored_idx, "atipico_degree"] = raw_scores / max(threshold_used, 1e-12)

	result_rows = result.loc[:, SCORE_ROW_COLUMNS].copy()
	if by_row:
		return result_rows

	agg = result_rows.groupby(["destino", "area_depto"], as_index=False).agg(
		{
			"atipico": "max",
			"atipico_degree": "mean",
			"score_raw": "mean",
			"n_train": "first",
			"size_bucket": "first",
			"threshold_used": "first",
			"is_fallback": "first",
			"is_new_account": "first",
		}
	)
	return agg


def _size_bucket_for_n_train(n_train: int, thresholds_by_size: dict[str, Any] | None) -> str:
	"""Classifica ``n_train`` na faixa small/medium/large para limiar adaptativo.

	Args:
		n_train: Quantidade de amostras de treino do grupo.
		thresholds_by_size: Estrutura com cortes e limiares por faixa.

	Returns:
		Nome da faixa de tamanho aplicavel ao grupo.
	"""
	if not isinstance(thresholds_by_size, dict) or not bool(thresholds_by_size.get("enabled", False)):
		return SIZE_BUCKET_MEDIUM

	cuts = thresholds_by_size.get("cuts", {})
	if not isinstance(cuts, dict):
		return SIZE_BUCKET_MEDIUM

	small_max = int(cuts.get("small_max", 0) or 0)
	medium_max = int(cuts.get("medium_max", 0) or 0)
	if n_train <= small_max:
		return SIZE_BUCKET_SMALL
	if n_train <= medium_max:
		return SIZE_BUCKET_MEDIUM
	return SIZE_BUCKET_LARGE


def _threshold_for_size_bucket(size_bucket: str, threshold_default: float, thresholds_by_size: dict[str, Any] | None) -> float:
	"""Resolve o limiar aplicavel para a faixa de tamanho informada."""
	if not isinstance(thresholds_by_size, dict) or not bool(thresholds_by_size.get("enabled", False)):
		return float(threshold_default)

	thresholds = thresholds_by_size.get("thresholds", {})
	if not isinstance(thresholds, dict):
		return float(threshold_default)

	try:
		raw_value = thresholds.get(size_bucket)
		if raw_value is None:
			return float(threshold_default)
		value = float(raw_value)
		if np.isfinite(value) and value > 0.0:
			return value
	except (TypeError, ValueError):
		pass
	return float(threshold_default)


def _compute_thresholds_by_size_from_arrays(
	score_raw_arr: np.ndarray,
	is_fallback_arr: np.ndarray,
	n_train_arr: np.ndarray,
	contamination: float,
	group_id_arr: np.ndarray | None = None,
) -> dict[str, Any]:
	"""Versao sem DataFrame de _compute_thresholds_by_size para uso na etapa de threshold."""
	indiv_mask = ~is_fallback_arr
	scores_indiv = score_raw_arr[indiv_mask].astype(np.float64, copy=False)
	n_train_indiv = n_train_arr[indiv_mask].astype(np.int64, copy=False)
	group_id_indiv: np.ndarray | None = None
	if group_id_arr is not None:
		group_id_indiv = group_id_arr[indiv_mask].astype(np.int64, copy=False)
	valid_mask = np.isfinite(scores_indiv)
	scores_indiv = scores_indiv[valid_mask]
	n_train_indiv = n_train_indiv[valid_mask]
	if group_id_indiv is not None:
		group_id_indiv = group_id_indiv[valid_mask]

	if scores_indiv.size == 0:
		return {
			"enabled": False,
			"reason": "no_individual_groups",
			"cuts": {"small_max": 0, "medium_max": 0},
			"thresholds": {},
			"counts": {},
		}

	q1 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q1), 0.05), 0.90)
	q2 = min(max(float(KDEADAPTIVE_SIZE_BUCKET_Q2), q1 + 0.01), 0.99)
	small_max = int(np.quantile(n_train_indiv.astype(np.float64), q1))
	medium_max = int(np.quantile(n_train_indiv.astype(np.float64), q2))

	size_bucket = np.full(scores_indiv.shape, SIZE_BUCKET_LARGE, dtype=object)
	size_bucket[n_train_indiv <= small_max] = SIZE_BUCKET_SMALL
	size_bucket[(n_train_indiv > small_max) & (n_train_indiv <= medium_max)] = SIZE_BUCKET_MEDIUM

	thresholds: dict[str, float] = {}
	counts: dict[str, int] = {}
	base_threshold = _quantile_threshold(scores_indiv, contamination)
	for bucket in SIZE_BUCKETS:
		arr = scores_indiv[size_bucket == bucket]
		if group_id_indiv is not None:
			counts[bucket] = int(np.unique(group_id_indiv[size_bucket == bucket]).size)
		else:
			counts[bucket] = int(arr.size)
		if arr.size >= SIZE_BUCKET_MIN_GROUPS:
			thresholds[bucket] = float(_quantile_threshold(arr, contamination))
		else:
			thresholds[bucket] = float(base_threshold)

	return {
		"enabled": bool(KDEADAPTIVE_SIZE_BUCKETS_ENABLED),
		"reason": "quantile_by_n_train_bucket",
		"quantiles": {"q1": float(q1), "q2": float(q2)},
		"min_groups_per_bucket": int(SIZE_BUCKET_MIN_GROUPS),
		"cuts": {"small_max": int(small_max), "medium_max": int(medium_max)},
		"thresholds": thresholds,
		"counts": counts,
	}


def _compute_n_train_distribution(values: np.ndarray) -> dict[str, float]:
	"""Executa a rotina compute n train distribution da etapa."""
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return {"p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0.0}
	p25, p50, p75 = np.percentile(arr, [25, 50, 75])
	return {"p25": float(p25), "p50": float(p50), "p75": float(p75), "max": float(arr.max())}


def _quantile_threshold(values: np.ndarray, contamination: float) -> float:
	"""Calcula o limiar pelo quantil informado sobre os scores validos."""
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return 0.0
	q = min(max(1.0 - float(contamination), 0.0), 1.0)
	return float(np.quantile(arr, q=q))


def _compute_degree_stats(values: np.ndarray) -> dict[str, float]:
	"""Calcula estatisticas descritivas dos scores de anomalia."""
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return {
			"count": 0.0,
			"mean": 0.0,
			"std": 0.0,
			"p50": 0.0,
			"p90": 0.0,
			"p95": 0.0,
			"p99": 0.0,
			"max": 0.0,
		}
	percentiles = np.percentile(arr, [50, 90, 95, 99])
	return {
		"count": float(arr.size),
		"mean": float(arr.mean()),
		"std": float(arr.std(ddof=0)),
		"p50": float(percentiles[0]),
		"p90": float(percentiles[1]),
		"p95": float(percentiles[2]),
		"p99": float(percentiles[3]),
		"max": float(arr.max()),
	}


def _load_iqr_dictionary(path: Path) -> pd.DataFrame:
	"""Carrega e valida o dicionario IQR usado para enriquecimento de referencia."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)

	dict_pair_df = pd.DataFrame(payload.get("rows", []))

	required_pair = ["destino", "area_depto", "avg", "median"]
	missing_pair = [col for col in required_pair if col not in dict_pair_df.columns]
	if missing_pair:
		raise KeyError(f"Colunas obrigatorias ausentes no dict_iqr nivel par: {missing_pair}")

	dict_pair_df = dict_pair_df[["destino", "area_depto", "avg", "median"]].copy()
	dict_pair_df["destino"] = dict_pair_df["destino"].astype(str)
	dict_pair_df["area_depto"] = dict_pair_df["area_depto"].astype(str)
	for col in ["avg", "median"]:
		dict_pair_df[col] = pd.to_numeric(dict_pair_df[col], errors="coerce")
	if dict_pair_df["median"].notna().sum() == 0:
		raise ValueError("dict_iqr invalido: coluna 'median' sem valores validos no nivel (destino, area_depto).")
	return dict_pair_df


def _enrich_with_reference_stats(
	result_df: pd.DataFrame,
	dict_pair_df: pd.DataFrame,
	global_avg: float,
	global_median: float,
) -> pd.DataFrame:
	"""Enriquece os resultados com estatisticas de referencia por destino e area_depto."""
	pair_stats = dict_pair_df.rename(columns={"avg": "avg_pair", "median": "median_pair"})

	enriched = result_df.merge(
		pair_stats,
		on=["destino", "area_depto"],
		how="left",
		validate="many_to_one",
	)
	enriched["avg"] = enriched["avg_pair"].fillna(global_avg)
	enriched["median"] = enriched["median_pair"].fillna(global_median)
	return enriched


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
	"""Calcula media e mediana globais para fallback de referencias monetarias."""
	base_col = "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi"
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	*,
	kde_models: dict[str, dict[str, Any]],
	global_kde: dict[str, Any],
	feature_names: list[str],
	threshold: float,
	threshold_global: float,
	thresholds_by_size: dict[str, Any],
	threshold_test_calibrated: float,
	threshold_delta_abs: float,
	threshold_delta_rel: float,
	threshold_stability_warning: bool,
	n_kde_models_trained: int,
	n_kde_models_fallback: int,
	score_groups_individual: int,
	n_train_distribution: dict[str, float],
	score_groups: int,
	score_groups_fallback: int,
	score_rows: int,
	score_rows_after_merge: int,
	anomaly_rows: int,
	anomaly_groups: int,
	train_rows_total: int,
	taxa_efetiva: float = 0.0,
	global_normalization: dict[str, dict[str, float]] | str = "unavailable",
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
) -> None:
	"""Persiste o modelo treinado e os metadados de execucao."""
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	joblib.dump(
		{
			"kde_models": kde_models,
			"global_kde": global_kde,
			"feature_names": feature_names,
			"threshold": threshold,
			"threshold_global": threshold_global,
			"thresholds_by_size": thresholds_by_size,
		},
		MODEL_PATH,
		compress="lz4",  # type: ignore[arg-type]
	)

	meta = {
		"model_type": "KDEAdaptive",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"score": str(SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
			"ruler": str(RULER_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"parameters": {
			"contamination": KDEADAPTIVE_CONTAMINATION,
			"min_lancamentos": KDEADAPTIVE_MIN_LANCAMENTOS,
			"train_cap_per_account": KDEADAPTIVE_TRAIN_CAP_PER_ACCOUNT,
			"global_train_cap": KDEADAPTIVE_GLOBAL_TRAIN_CAP,
			"alpha": KDEADAPTIVE_ALPHA,
			"h_clip_min": KDEADAPTIVE_H_CLIP_MIN,
			"h_clip_max": KDEADAPTIVE_H_CLIP_MAX,
			"h_global_min": KDEADAPTIVE_H_GLOBAL_MIN,
			"size_buckets_enabled": KDEADAPTIVE_SIZE_BUCKETS_ENABLED,
			"size_bucket_q1": KDEADAPTIVE_SIZE_BUCKET_Q1,
			"size_bucket_q2": KDEADAPTIVE_SIZE_BUCKET_Q2,
			"size_bucket_min_groups": KDEADAPTIVE_SIZE_BUCKET_MIN_GROUPS,
		},
		"feature_names": feature_names,
		"n_kde_models_trained": int(n_kde_models_trained),
		"n_kde_models_fallback": int(n_kde_models_fallback),
		"score_groups_individual": int(score_groups_individual),
		"n_train_distribution": n_train_distribution,
		"threshold": float(threshold),
		"threshold_global": float(threshold_global),
		"thresholds_by_size": thresholds_by_size,
		"threshold_test_calibrated": float(threshold_test_calibrated),
		"threshold_delta_abs": float(threshold_delta_abs),
		"threshold_delta_rel": float(threshold_delta_rel),
		"threshold_stability_warning": bool(threshold_stability_warning),
		"score_groups": int(score_groups),
		"score_groups_fallback": int(score_groups_fallback),
		"score_rows": int(score_rows),
		"score_rows_after_merge": int(score_rows_after_merge),
		"anomaly_rows": int(anomaly_rows),
		"taxa_efetiva": float(taxa_efetiva),
		"anomaly_groups": int(anomaly_groups),
		"train_rows_total": int(train_rows_total),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"scoring_granularity": "por_lancamento",
		"score_definition": "-log_density_adaptativa_por_lancamento / threshold_por_faixa_n_train",
		"bandwidth_strategy": "pilot_kde_scott + local_bandwidth_alpha_0.5",
		"normalization": "StandardScaler por conta+depto, scale=1 para variance=0",
		"global_normalization": global_normalization,
		"freq_postprocessing": "nao_aplicavel_kde_nao_usa_predicao_de_frequencias",
	}

	with open(MODEL_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2)


def _save_outputs(df: pd.DataFrame) -> None:
	"""Salva os resultados finais em parquet e csv."""
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	_save_parquet(df, OUTPUT_PARQUET_PATH)
	_save_csv_brl(df, OUTPUT_CSV_PATH)


def _save_parquet(df: pd.DataFrame, path: Path) -> None:
	"""Salva o dataframe em arquivo parquet com compressao."""
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, path, compression="snappy")


def _save_csv_brl(df: pd.DataFrame, path: Path) -> None:
	"""Salva o dataframe em CSV no padrao brasileiro."""
	csv_df = df.copy()
	csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
	fixed_format_columns = {"mont_mi", "mont_mi_z", "atipico_degree", "avg", "median"}
	shap_columns = [col for col in csv_df.columns if col.lower().startswith("shap")]
	columns_to_format = [
		col for col in csv_df.columns if col in fixed_format_columns or col in shap_columns
	]
	for col in columns_to_format:
		csv_df[col] = _format_brl_series(csv_df[col])
	if "atipico" in csv_df.columns:
		csv_df["atipico"] = pd.to_numeric(csv_df["atipico"], errors="coerce").fillna(0).astype(np.int8)
	if "is_new_account" in csv_df.columns:
		csv_df["is_new_account"] = csv_df["is_new_account"].astype(np.int8)
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	main()


