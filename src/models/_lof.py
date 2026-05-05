from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import sys

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm

from config import (
	AUTO_TOKEN,
	FEATURE_ABS_CLIP,
	LOF_ALGORITHM,
	LOF_CONTAMINATION,
	LOF_LEAF_SIZE,
	LOF_METRIC,
	LOF_N_JOBS,
	LOF_N_NEIGHBORS,
	LOF_NOVELTY,
	LOF_P,
	LOF_RANDOM_STATE,
	LOF_SCORE_BATCH_SIZE,
	LOF_TRAINING_ROWS_CAP,
	OOV_TOKEN,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event, _format_brl_series
from paths import (
	DICT_DESTINO_IK_PATH,
	DICT_IQR_PATH,
	DICT_AREA_DEPTO_IK_PATH,
	LOF_META_PATH,
	LOF_MODEL_PATH,
	LOF_OUTPUT_CSV_PATH,
	LOF_OUTPUT_PARQUET_PATH,
	MODELS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)

TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = LOF_MODEL_PATH
MODEL_META_PATH = LOF_META_PATH
OUTPUT_CSV_PATH = LOF_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = LOF_OUTPUT_PARQUET_PATH

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
CATEGORY_FEATURES = ["destino", "area_depto"]
ROBUST_SCALE_FEATURE = "log1p_var_median_3m"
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
	"avg",
	"median",
]
LOAD_COLUMNS = sorted(
	set(
		OUTPUT_COLUMNS
		+ [
			"tipo_doc_hot",
			"sin_data",
			"cos_data",
			"dias_ultimo",
			"e_primeiro",
			"log1p_var_median_3m",
			"mont_mi_w",
			"mont_mi_wz",
		]
	)
)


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

	with tqdm(total=total_steps, desc="Pipeline LOF", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df, score_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")
		pbar.set_postfix_str(f"train={len(train_df):,} test={len(test_df):,} score={len(score_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_validate_required_columns(train_df, "painel_train")
		_validate_required_columns(test_df, "painel_test")
		_validate_required_columns(score_df, "PAINEL_FIT")
		_log_step(2, "validar colunas obrigatorias", step_start, "validacao_ok")
		pbar.update(1)

		step_start = datetime.now()
		account_dict = _load_embedding_dictionary(DICT_DESTINO_IK_PATH, "destino")
		unit_dict = _load_embedding_dictionary(DICT_AREA_DEPTO_IK_PATH, "area_depto")
		embedding_meta = {
			"account_dim": int(account_dict["embedding_dim"]),
			"unit_dim": int(unit_dict["embedding_dim"]),
			"account_categories": int(account_dict["total_categories"]),
			"unit_categories": int(unit_dict["total_categories"]),
		}
		_log_step(3, "carregar dicionarios de embedding ik", step_start, f"account_dim={embedding_meta['account_dim']}; unit_dim={embedding_meta['unit_dim']}")
		pbar.set_postfix_str(f"emb_account_dim={embedding_meta['account_dim']} emb_unit_dim={embedding_meta['unit_dim']}")
		pbar.update(1)

		step_start = datetime.now()
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_df
		del test_df
		del train_full
		_log_step(4, "preparar base de treino", step_start, f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}")
		pbar.set_postfix_str(f"treino_total={training_meta['training_rows_total']:,} ajuste={len(train_fit_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		robust_scaler, scaling_info = _fit_log1p_robust_scaler(train_fit_df)
		X_train, feature_names, embedding_sizes = _prepare_model_matrix(
			train_fit_df,
			account_dict,
			unit_dict,
			robust_scaler=robust_scaler,
		)
		X_train_fit = _deduplicate_training_matrix(X_train)
		effective_n_neighbors = _resolve_effective_n_neighbors(X_train_fit.shape[0], int(LOF_N_NEIGHBORS))
		del train_fit_df
		_log_step(
			5,
			"montar matriz de treino",
			step_start,
			(
				f"features={len(feature_names)}; "
				f"robust_scaler_feature={ROBUST_SCALE_FEATURE}; "
				f"center={scaling_info['center']:.6f}; "
				f"scale={scaling_info['scale']:.6f}"
			),
		)
		pbar.set_postfix_str(f"features={len(feature_names):,}")
		pbar.update(1)

		step_start = datetime.now()
		model = _fit_lof(X_train_fit, n_neighbors=effective_n_neighbors)
		threshold_degree, threshold_source = _resolve_lof_threshold(model)
		del X_train
		_log_step(
			6,
			"treinar local outlier factor",
			step_start,
			(
				f"novelty={LOF_NOVELTY}; algorithm={_resolve_algorithm_name()}; "
				f"n_neighbors={effective_n_neighbors}; threshold_source={threshold_source}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df, threshold_degree = _predict_lof(
			model,
			score_df,
			account_dict,
			unit_dict,
			robust_scaler,
			threshold_degree=threshold_degree,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="lof",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_degree": threshold_degree,
				"threshold_source": threshold_source,
				"n_neighbors_effective": int(effective_n_neighbors),
				"contamination": float(LOF_CONTAMINATION),
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
			},
		)
		_log_step(
			7,
			"pontuar score",
			step_start,
			(
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_degree={threshold_degree:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.set_postfix_str(f"atipicos={int(result_df['atipico'].sum()):,}")
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
		)
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_log_step(8, "enriquecer referencias e filtrar", step_start, f"saida_parquet={len(result_df)}")
		pbar.set_postfix_str(f"saida={len(result_df):,}")
		pbar.update(1)

		step_start = datetime.now()
		_persist_model(
			model,
			feature_names,
			embedding_sizes,
			training_meta,
			embedding_meta,
			robust_scaler,
			scaling_info,
			n_neighbors_effective=effective_n_neighbors,
			threshold_degree=threshold_degree,
			threshold_source=threshold_source,
		)
		_save_outputs(result_df)
		_log_step(9, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	print(f"CSV salvo: {OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {MODEL_PATH}")
	print(f"Metadados salvos: {MODEL_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	"""Carrega os paineis de treino, teste e score a partir dos caminhos configurados."""
	for path in [TRAIN_PATH, TEST_PATH, SCORE_PATH, DICT_IQR_PATH, DICT_DESTINO_IK_PATH, DICT_AREA_DEPTO_IK_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

	train_df = _read_panel(TRAIN_PATH)
	test_df = _read_panel(TEST_PATH)
	score_df = _read_panel(SCORE_PATH)
	return train_df, test_df, score_df


def _read_panel(path: Path) -> pd.DataFrame:
	"""Le um painel em parquet selecionando apenas as colunas necessarias."""
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	"""Valida a presenca das colunas obrigatorias no painel informado."""
	required = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"destino",
		"area_depto",
		"data_lancto",
		"log1p_var_median_3m",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")

	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


def _normalize_category(value: Any, fill_auto: bool) -> str:
	"""Executa a rotina normalize category da etapa."""
	if pd.isna(value):
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	text = str(value).strip()
	if not text:
		return AUTO_TOKEN if fill_auto else OOV_TOKEN
	return text


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Normaliza chaves e colunas de referencia para uso consistente no pipeline."""
	df = df.copy()
	df["destino"] = df["destino"].astype(str)
	df["area_depto"] = df["area_depto"].map(lambda x: _normalize_category(x, fill_auto=True))
	base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia de sinal: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
	return df


def _collect_training_metadata(train_full: pd.DataFrame) -> dict[str, Any]:
	"""Coleta metadados do conjunto de treino para rastreabilidade do modelo."""
	train_start = pd.to_datetime(train_full["data_lancto"], errors="coerce").min()
	train_end = pd.to_datetime(train_full["data_lancto"], errors="coerce").max()
	global_avg, global_median = _build_global_reference_stats(train_full)
	return {
		"training_rows_total": int(len(train_full)),
		"training_period_start": None if pd.isna(train_start) else train_start.strftime("%Y-%m-%d"),
		"training_period_end": None if pd.isna(train_end) else train_end.strftime("%Y-%m-%d"),
		"global_avg": global_avg,
		"global_median": global_median,
	}


def _downsample_training_frame(train_full: pd.DataFrame) -> pd.DataFrame:
	"""Aplica amostragem estratificada no treino quando o volume excede o limite configurado."""
	if LOF_TRAINING_ROWS_CAP <= 0 or len(train_full) <= LOF_TRAINING_ROWS_CAP:
		return train_full

	work = train_full.copy()
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
	work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["destino"].astype(str).fillna("?")

	total_rows = len(work)
	if total_rows == 0:
		return work

	by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
	target = int(LOF_TRAINING_ROWS_CAP)
	by_stratum["quota_float"] = by_stratum["n"] * (target / total_rows)
	by_stratum["quota"] = np.floor(by_stratum["quota_float"]).astype(int)
	by_stratum["quota"] = by_stratum[["quota", "n"]].min(axis=1)

	allocated = int(by_stratum["quota"].sum())
	remainder = max(target - allocated, 0)

	if remainder > 0:
		by_stratum["frac"] = by_stratum["quota_float"] - np.floor(by_stratum["quota_float"])
		by_stratum = by_stratum.sort_values(by=["frac", "n"], ascending=[False, False], kind="stable").reset_index(drop=True)
		quota_arr = by_stratum["quota"].to_numpy(dtype=np.int64, copy=True)
		n_arr = by_stratum["n"].to_numpy(dtype=np.int64, copy=False)
		for i in range(len(quota_arr)):
			if remainder <= 0:
				break
			if quota_arr[i] < n_arr[i]:
				quota_arr[i] += 1
				remainder -= 1
		by_stratum["quota"] = quota_arr

	quota_map = dict(
		zip(
			by_stratum["stratum"].astype(str).tolist(),
			by_stratum["quota"].to_numpy(dtype=np.int64, copy=False).tolist(),
		)
	)
	parts: list[pd.DataFrame] = []
	for stratum, grp in work.groupby("stratum", sort=False):
		n_take = quota_map.get(str(stratum), 0)
		if n_take <= 0:
			continue
		if n_take >= len(grp):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=LOF_RANDOM_STATE))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=LOF_RANDOM_STATE)
	sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
	sampled = sampled.drop(columns=["period_ym", "stratum"], errors="ignore")

	print(
		"Treino muito grande para ajuste integral; "
		f"amostrando {len(sampled):,} de {len(train_full):,} linhas "
		"com estratificacao proporcional por periodo e destino."
	)
	return sampled


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	"""Converte uma serie numerica para float32 com tratamento de nulos e infinitos."""
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _extract_embedding_matrix(
	series: pd.Series,
	category_to_vector: dict[str, list[float]],
	embedding_dim: int,
	fill_auto: bool,
) -> np.ndarray:
	"""Monta a matriz de embeddings por categoria com fallback para tokens fora do vocabulario."""
	fallback_oov = np.asarray(category_to_vector[OOV_TOKEN], dtype=np.float32)
	if fallback_oov.shape[0] != embedding_dim:
		raise ValueError(
			f"Dimensao de embedding invalida para token='{OOV_TOKEN}': esperado {embedding_dim}, recebido {fallback_oov.shape[0]}"
		)

	normalized = series.map(lambda raw: _normalize_category(raw, fill_auto=fill_auto)).astype(str)
	mapped = normalized.map(category_to_vector)
	values = mapped.to_numpy(dtype=object)
	missing_mask = mapped.isna().to_numpy()

	rows = np.empty((len(series), embedding_dim), dtype=np.float32)
	rows[missing_mask] = fallback_oov

	if (~missing_mask).any():
		valid_vectors = values[~missing_mask]
		stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in valid_vectors.tolist()]).astype(np.float32, copy=False)
		if stacked.shape[1] != embedding_dim:
			raise ValueError(
				f"Dimensao de embedding invalida em mapeamento vetorizado: esperado {embedding_dim}, recebido {stacked.shape[1]}"
			)
		rows[~missing_mask] = stacked

	return rows


def _prepare_model_matrix(
	df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	robust_scaler: RobustScaler | None = None,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
	"""Monta a matriz final de features utilizada pelo modelo."""
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	base = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], fill_value=0.0),
			_to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
			_to_float32_feature(df["sin_data"], fill_value=0.0),
			_to_float32_feature(df["cos_data"], fill_value=0.0),
			_to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
			_to_float32_feature(df["e_primeiro"], fill_value=0.0),
			_to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
		]
	)
	if robust_scaler is not None:
		scale_idx = SCALAR_FEATURES.index(ROBUST_SCALE_FEATURE)
		base[:, scale_idx] = robust_scaler.transform(base[:, [scale_idx]]).reshape(-1)

	account_dim = int(account_dict["embedding_dim"])
	unit_dim = int(unit_dict["embedding_dim"])
	account_embeddings = _extract_embedding_matrix(
		df["destino"],
		account_dict["category_to_vector"],
		account_dim,
		fill_auto=False,
	)
	unit_embeddings = _extract_embedding_matrix(
		df["area_depto"],
		unit_dict["category_to_vector"],
		unit_dim,
		fill_auto=True,
	)

	matrix = np.concatenate([base, account_embeddings, unit_embeddings], axis=1).astype(np.float32, copy=False)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)

	feature_names = list(SCALAR_FEATURES)
	feature_names.extend([f"destino_emb_{idx}" for idx in range(account_dim)])
	feature_names.extend([f"area_depto_emb_{idx}" for idx in range(unit_dim)])

	embedding_sizes = {
		"destino": account_dim,
		"area_depto": unit_dim,
	}
	return matrix, feature_names, embedding_sizes


def _fit_log1p_robust_scaler(df: pd.DataFrame) -> tuple[RobustScaler, dict[str, float]]:
	"""Ajusta log1p robust scaler."""
	series = _to_float32_feature(df[ROBUST_SCALE_FEATURE], fill_value=0.0).reshape(-1, 1)
	scaler = RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0))
	scaler.fit(series)
	center = float(scaler.center_[0]) if getattr(scaler, "center_", None) is not None else 0.0
	scale = float(scaler.scale_[0]) if getattr(scaler, "scale_", None) is not None else 1.0
	if not np.isfinite(scale) or scale == 0.0:
		scale = 1.0
		scaler.scale_ = np.array([1.0], dtype=np.float64)
	return scaler, {"center": center, "scale": scale}


def _deduplicate_training_matrix(X_train: np.ndarray) -> np.ndarray:
	"""Remove duplicidades de treino matriz."""
	if X_train.ndim != 2:
		raise ValueError("Matriz de treino invalida para LOF")
	if X_train.shape[0] == 0:
		raise ValueError("Treino LOF vazio apos preparacao")
	X_unique = np.unique(X_train, axis=0)
	if X_unique.shape[0] < 2:
		raise ValueError("LOF requer pelo menos 2 linhas distintas no treino")
	return X_unique


def _resolve_effective_n_neighbors(n_rows: int, configured_n_neighbors: int) -> int:
	"""Resolve effective n neighbors."""
	return min(max(int(configured_n_neighbors), 1), max(int(n_rows) - 1, 1))


def _resolve_algorithm_name() -> str:
	"""Resolve algorithm name."""
	mapping = {1: "auto", 2: "ball_tree", 3: "brute"}
	return mapping.get(int(LOF_ALGORITHM), "ball_tree")


def _fit_lof(X_train: np.ndarray, *, n_neighbors: int | None = None) -> LocalOutlierFactor:
	"""Ajusta lof."""
	algorithm_name = _resolve_algorithm_name()
	effective_n_neighbors = _resolve_effective_n_neighbors(X_train.shape[0], int(LOF_N_NEIGHBORS) if n_neighbors is None else int(n_neighbors))
	kwargs: dict[str, Any] = {
		"n_neighbors": effective_n_neighbors,
		"contamination": float(LOF_CONTAMINATION),
		"novelty": bool(LOF_NOVELTY),
		"metric": str(LOF_METRIC),
		"p": int(LOF_P),
		"algorithm": algorithm_name,
		"n_jobs": int(LOF_N_JOBS),
	}
	if algorithm_name == "ball_tree":
		kwargs["leaf_size"] = int(LOF_LEAF_SIZE)

	model = LocalOutlierFactor(**kwargs)
	model.fit(X_train)
	return model


def _resolve_lof_threshold(model: LocalOutlierFactor) -> tuple[float, str]:
	"""Resolve lof threshold."""
	threshold_degree = float(-getattr(model, "offset_", np.nan))
	if np.isfinite(threshold_degree):
		return threshold_degree, "model_offset"

	neg = np.asarray(getattr(model, "negative_outlier_factor_", np.asarray([], dtype=np.float64)), dtype=np.float64)
	degree = -neg[np.isfinite(neg)]
	if degree.size == 0:
		return 0.0, "fallback_zero_no_finite_train_scores"

	quantile = min(max(1.0 - float(LOF_CONTAMINATION), 0.0), 1.0)
	threshold_degree = float(np.quantile(degree, q=quantile))
	return threshold_degree, "recomputed_quantile_from_train_scores"


def _predict_lof(
	model: LocalOutlierFactor,
	score_df: pd.DataFrame,
	account_dict: dict[str, Any],
	unit_dict: dict[str, Any],
	robust_scaler: RobustScaler,
	threshold_degree: float | None = None,
	) -> tuple[pd.DataFrame, float]:
	"""Gera previsoes para lof."""
	predictions = np.empty(len(score_df), dtype=np.int8)
	atipico_degree = np.empty(len(score_df), dtype=np.float32)
	if threshold_degree is None:
		threshold_degree, _ = _resolve_lof_threshold(model)

	for start in tqdm(range(0, len(score_df), LOF_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + LOF_SCORE_BATCH_SIZE, len(score_df))
		chunk = score_df.iloc[start:stop]
		X_chunk, _, _ = _prepare_model_matrix(
			chunk,
			account_dict,
			unit_dict,
			robust_scaler=robust_scaler,
		)
		chunk_degree = (-model.score_samples(X_chunk)).astype(np.float32)
		atipico_degree[start:stop] = chunk_degree
		predictions[start:stop] = (chunk_degree > threshold_degree).astype(np.int8)

	score_df["atipico"] = predictions
	score_df["atipico_degree"] = atipico_degree
	return score_df, threshold_degree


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


def _load_embedding_dictionary(path: Path, field_name: str) -> dict[str, Any]:
	"""Carrega e valida o dicionario de embeddings utilizado pelo modelo."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)

	if "category_to_vector" in payload:
		category_to_vector_raw = payload["category_to_vector"]
	else:
		raise KeyError(
			f"Formato de dicionario invalido em {path}: esperado 'category_to_vector'. Rode train_embedding_ik.py antes do lof."
		)

	category_to_vector: dict[str, list[float]] = {}
	for token, vec in category_to_vector_raw.items():
		if not isinstance(vec, list):
			raise TypeError(f"Vetor invalido para token='{token}' em {path}: esperado lista.")
		category_to_vector[str(token)] = [float(x) for x in vec]

	if OOV_TOKEN not in category_to_vector:
		raise KeyError(f"Token obrigatorio '{OOV_TOKEN}' ausente em {path}.")
	if AUTO_TOKEN not in category_to_vector:
		category_to_vector[AUTO_TOKEN] = list(category_to_vector[OOV_TOKEN])

	embedding_dim = len(category_to_vector[OOV_TOKEN])
	if embedding_dim <= 0:
		raise ValueError(f"Dimensao de embedding invalida em {path}: {embedding_dim}")

	for token, vec in category_to_vector.items():
		if len(vec) != embedding_dim:
			raise ValueError(
				f"Dimensoes inconsistentes em {path}: token='{token}' tem {len(vec)}, esperado {embedding_dim}."
			)

	return {
		"field": field_name,
		"embedding_dim": embedding_dim,
		"total_categories": len(category_to_vector),
		"category_to_vector": category_to_vector,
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
	if dict_pair_df["median"].isna().all():
		raise ValueError("Dicionario IQR invalido: coluna 'median' sem valores validos")
	return dict_pair_df


def _enrich_with_reference_stats(
	result_df: pd.DataFrame,
	dict_pair_df: pd.DataFrame,
) -> pd.DataFrame:
	"""Enriquece os resultados com estatisticas de referencia por destino e area_depto."""
	pair_stats = dict_pair_df.rename(columns={"avg": "avg_pair", "median": "median_pair"})

	enriched = result_df.merge(
		pair_stats,
		on=["destino", "area_depto"],
		how="left",
		validate="many_to_one",
	)

	enriched["avg"] = enriched["avg_pair"]
	enriched["median"] = enriched["median_pair"]
	return enriched


def _build_global_reference_stats(train_full: pd.DataFrame) -> tuple[float, float]:
	"""Calcula media e mediana globais para fallback de referencias monetarias."""
	base_col = "mont_mi_w" if "mont_mi_w" in train_full.columns else "mont_mi"
	series = pd.to_numeric(train_full[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	model: LocalOutlierFactor,
	feature_names: list[str],
	embedding_sizes: dict[str, int],
	training_meta: dict[str, Any],
	embedding_meta: dict[str, Any],
	robust_scaler: RobustScaler,
	scaling_info: dict[str, float],
	n_neighbors_effective: int,
	threshold_degree: float,
	threshold_source: str,
) -> None:
	"""Persiste o modelo treinado e os metadados de execucao."""
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	payload = {
		"model": model,
		"scaler": robust_scaler,
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"category_features": CATEGORY_FEATURES,
		"embedding_sizes": embedding_sizes,
		"embedding_source": {
			"dict_account": str(DICT_DESTINO_IK_PATH),
			"dict_unit": str(DICT_AREA_DEPTO_IK_PATH),
			"account_dim": embedding_meta["account_dim"],
			"unit_dim": embedding_meta["unit_dim"],
		},
		"fill_values": {
			"mont_mi_z": 0.0,
			"tipo_doc_hot": 0,
			"sin_data": 0.0,
			"cos_data": 0.0,
			"dias_ultimo": -1.0,
			"e_primeiro": 0,
			"log1p_var_median_3m": 0.0,
			"oov_token": OOV_TOKEN,
			"auto_token": AUTO_TOKEN,
		},
		"scaling": {
			"method": "RobustScaler",
			"features_scaled": [ROBUST_SCALE_FEATURE],
			"quantile_range": [25.0, 75.0],
			"center": {ROBUST_SCALE_FEATURE: scaling_info["center"]},
			"scale": {ROBUST_SCALE_FEATURE: scaling_info["scale"]},
		},
	}
	joblib.dump(payload, MODEL_PATH, compress="lz4")  # type: ignore[arg-type]

	meta = {
		"model_type": "LocalOutlierFactor",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"score": str(SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
			"dict_account": str(DICT_DESTINO_IK_PATH),
			"dict_unit": str(DICT_AREA_DEPTO_IK_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"parameters": {
			"n_neighbors": LOF_N_NEIGHBORS,
			"n_neighbors_effective": int(n_neighbors_effective),
			"contamination": LOF_CONTAMINATION,
			"novelty": LOF_NOVELTY,
			"metric": LOF_METRIC,
			"p": LOF_P,
			"algorithm_index": LOF_ALGORITHM,
			"algorithm_name": _resolve_algorithm_name(),
			"n_jobs": LOF_N_JOBS,
			"leaf_size": LOF_LEAF_SIZE,
			"sample_cap": LOF_TRAINING_ROWS_CAP,
		},
		"scaling": {
			"method": "RobustScaler",
			"features_scaled": [ROBUST_SCALE_FEATURE],
			"quantile_range": [25.0, 75.0],
			"center": {ROBUST_SCALE_FEATURE: scaling_info["center"]},
			"scale": {ROBUST_SCALE_FEATURE: scaling_info["scale"]},
		},
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"category_features": CATEGORY_FEATURES,
		"embedding_sizes": embedding_sizes,
		"embedding_source": {
			"account_dim": embedding_meta["account_dim"],
			"unit_dim": embedding_meta["unit_dim"],
			"account_categories": embedding_meta["account_categories"],
			"unit_categories": embedding_meta["unit_categories"],
			"oov_token": OOV_TOKEN,
			"auto_token": AUTO_TOKEN,
		},
		"training_rows": training_meta["training_rows_total"],
		"training_rows_fit": min(training_meta["training_rows_total"], LOF_TRAINING_ROWS_CAP),
		"training_period": {
			"start": training_meta["training_period_start"],
			"end": training_meta["training_period_end"],
		},
		"fit_sampling": "estratificado proporcional por periodo (YYYY-MM) e destino",
		"reference_stats_source": "dict_iqr.json por par destino-area_depto",
		"anomaly_degree_definition": "-score_samples",
		"threshold_degree": float(threshold_degree),
		"threshold_source": str(threshold_source),
		"output_filter": "apenas registros com atipico = 1",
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
	csv_df.to_csv(path, sep=";", encoding="utf-8", index=False)


if __name__ == "__main__":
	main()


