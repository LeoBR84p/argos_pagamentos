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
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from tqdm import tqdm

from config import (
	FEATURE_ABS_CLIP,
	GMM_CONTAMINATION,
	GMM_COVARIANCE_TYPE,
	GMM_MAX_ITER,
	GMM_MAX_COMPONENTS,
	GMM_N_COMPONENTS,
	GMM_N_INIT,
	GMM_RANDOM_STATE,
	GMM_REG_COVAR,
	GMM_SCORE_BATCH_SIZE,
	GMM_THRESHOLD_STABILITY_ALERT,
	GMM_TOL,
	GMM_TRAINING_ROWS_CAP,
	GMM_WEIGHT_CONCENTRATION_PRIOR,
	GMM_WEIGHT_CONCENTRATION_PRIOR_TYPE,
)
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event, _format_brl_series
from paths import (
	DICT_IQR_PATH,
	GMM_META_PATH,
	GMM_MODEL_PATH,
	GMM_OUTPUT_CSV_PATH,
	GMM_OUTPUT_PARQUET_PATH,
	MODELS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
)


TRAIN_PATH = PANEL_TRAIN_PATH
TEST_PATH = PANEL_TEST_PATH
SCORE_PATH = PANEL_SCORE_PATH
MODEL_PATH = GMM_MODEL_PATH
MODEL_META_PATH = GMM_META_PATH
OUTPUT_CSV_PATH = GMM_OUTPUT_CSV_PATH
OUTPUT_PARQUET_PATH = GMM_OUTPUT_PARQUET_PATH

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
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


class BayesianGMMDetector:
	"""Wrapper de BayesianGaussianMixture com interface compatível ao pipeline atual."""

	def __init__(self, detector: BayesianGaussianMixture, contamination: float) -> None:
		self.detector_ = detector
		self.contamination_ = float(contamination)
		self.threshold_ = 0.0
		self.decision_scores_ = np.asarray([], dtype=np.float64)
		self.weights_ = np.asarray([], dtype=np.float64)
		self.n_iter_ = 0
		self.lower_bound_ = 0.0

	def fit(self, X_train: np.ndarray) -> "BayesianGMMDetector":
		self.detector_.fit(X_train)
		scores = -self.detector_.score_samples(X_train)
		scores = np.asarray(scores, dtype=np.float64)
		scores = scores[np.isfinite(scores)]
		self.decision_scores_ = scores
		self.threshold_ = _quantile_threshold(scores, self.contamination_)
		self.weights_ = np.asarray(getattr(self.detector_, "weights_", np.asarray([], dtype=np.float64)), dtype=np.float64)
		self.n_iter_ = int(getattr(self.detector_, "n_iter_", 0))
		self.lower_bound_ = float(getattr(self.detector_, "lower_bound_", 0.0))
		return self

	def decision_function(self, X: np.ndarray) -> np.ndarray:
		return -np.asarray(self.detector_.score_samples(X), dtype=np.float64)


def main() -> None:
	"""Executa o fluxo principal deste modulo."""
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 7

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

	with tqdm(total=total_steps, desc="Pipeline GMM", unit="etapa") as pbar:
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
		train_full = pd.concat([train_df, test_df], axis=0, ignore_index=True)
		train_full = _prepare_reference_keys(train_full)
		score_df = _prepare_reference_keys(score_df)
		test_df = _prepare_reference_keys(test_df)
		training_meta = _collect_training_metadata(train_full)
		train_fit_df = _downsample_training_frame(train_full)
		del train_df
		_log_step(
			3,
			"preparar base de treino",
			step_start,
			f"treino_total={training_meta['training_rows_total']}; ajuste={len(train_fit_df)}",
		)
		pbar.update(1)

		step_start = datetime.now()
		X_train, feature_names = _prepare_scalar_matrix(train_fit_df)
		model, selected_n_components, bic_sweep = _fit_gmm(X_train)
		threshold_train_model = float(getattr(model, "threshold_", 0.0))
		train_scores = np.asarray(getattr(model, "decision_scores_", np.asarray([], dtype=np.float64)), dtype=np.float64)
		anomaly_rate_train = float((train_scores > threshold_train_model).mean()) if train_scores.size > 0 else 0.0
		weights = np.asarray(getattr(model, "weights_", np.asarray([], dtype=np.float64)), dtype=np.float64)
		detector = getattr(model, "detector_", None)
		if detector is None:
			raise RuntimeError("GMM treinado sem detector_ interno; fit invalido")
		converged = bool(getattr(detector, "converged_", False))
		n_iter_em = int(getattr(model, "n_iter_", 0))
		lower_bound = float(getattr(model, "lower_bound_", 0.0))
		bic, aic = _safe_bic_aic(detector, X_train)
		effective_components = int((weights > 1e-3).sum())
		if not converged:
			logger.warning(
				json.dumps(
					{
						"level": "WARNING",
						"arquivo": Path(__file__).name,
						"etapa": "4/7 - treinar gmm",
						"evento": "gmm_em_not_converged",
						"converged": False,
						"n_iter_em": n_iter_em,
						"max_iter": int(GMM_MAX_ITER),
						"lower_bound": lower_bound,
					},
					ensure_ascii=False,
				)
			)
		_log_step(
			4,
			"treinar gmm",
			step_start,
			(
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"anomaly_rate_train={anomaly_rate_train:.6f}; "
				f"n_components_selected_bic={selected_n_components}; "
				f"n_components_max={weights.size}; "
				f"n_components_effective={effective_components}; "
				f"converged={converged}; "
				f"n_iter_em={n_iter_em}; "
				f"bic={bic:.6f}; aic={aic:.6f}; "
				f"bic_sweep={[round(b, 3) if np.isfinite(b) else None for b in bic_sweep]}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		threshold_test_calibrated, n_test_calibrated, anomaly_rate_test = _calibrate_threshold_test(model, test_df)
		threshold_delta_abs = abs(threshold_train_model - threshold_test_calibrated)
		threshold_delta_rel = threshold_delta_abs / threshold_train_model if threshold_train_model > 0.0 else 0.0
		threshold_stability_warning = bool(threshold_delta_rel > float(GMM_THRESHOLD_STABILITY_ALERT))
		_log_step(
			5,
			"calibrar threshold no painel_test",
			step_start,
			(
				f"threshold_test_calibrated={threshold_test_calibrated:.6f}; "
				f"n_test_calibrated={n_test_calibrated}; "
				f"anomaly_rate_test={anomaly_rate_test:.6f}; "
				f"threshold_delta_rel={threshold_delta_rel:.6f}; "
				f"threshold_stability_warning={threshold_stability_warning}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		result_df = _predict_gmm(
			model=model,
			score_df=score_df,
			threshold_train_model=threshold_train_model,
		)
		all_stats = _compute_degree_stats(result_df["atipico_degree"].to_numpy(dtype=np.float32, copy=False))
		anomaly_stats = _compute_degree_stats(
			result_df.loc[result_df["atipico"] == 1, "atipico_degree"].to_numpy(dtype=np.float32, copy=False)
		)
		log_drift_event(
			drift_logger,
			executed_file=__file__,
			model_name="gmm",
			stage="score",
			stats_all=all_stats,
			stats_anomalies=anomaly_stats,
			extra={
				"threshold_train_model": threshold_train_model,
				"threshold_test_calibrated": threshold_test_calibrated,
				"contamination": float(GMM_CONTAMINATION),
				"anomaly_rate_train": anomaly_rate_train,
				"anomaly_rate_test": anomaly_rate_test,
				"n_test_calibrated": n_test_calibrated,
				"score_rows": int(len(result_df)),
				"anomaly_rows": int((result_df["atipico"] == 1).sum()),
			},
		)
		_log_step(
			6,
			"pontuar score",
			step_start,
			(
				f"atipicos={int(result_df['atipico'].sum())}; "
				f"threshold_train_model={threshold_train_model:.6f}; "
				f"p95={all_stats['p95']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		dict_pair_df = _load_iqr_dictionary(DICT_IQR_PATH)
		result_df = _enrich_with_reference_stats(
			result_df,
			dict_pair_df,
		)
		anomaly_rows = int((result_df["atipico"] == 1).sum())
		result_df = result_df.loc[result_df["atipico"] == 1, OUTPUT_COLUMNS].copy()
		_persist_model(
			model=model,
			feature_names=feature_names,
			training_meta=training_meta,
			threshold_train_model=threshold_train_model,
			threshold_test_calibrated=threshold_test_calibrated,
			n_test_calibrated=n_test_calibrated,
			anomaly_rate_train=anomaly_rate_train,
			anomaly_rate_test=anomaly_rate_test,
			threshold_delta_abs=threshold_delta_abs,
			threshold_delta_rel=threshold_delta_rel,
			threshold_stability_warning=threshold_stability_warning,
			converged=converged,
			n_iter_em=n_iter_em,
			lower_bound=lower_bound,
			bic=bic,
			aic=aic,
			selected_n_components=int(selected_n_components),
			bic_sweep=bic_sweep,
			score_rows=int(len(score_df)),
			anomaly_rows=anomaly_rows,
			drift_stats_all=all_stats,
			drift_stats_anomalies=anomaly_stats,
		)
		_save_outputs(result_df)
		_log_step(7, "persistir modelo e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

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
	required = [
		"id",
		"emp",
		"no_doc",
		"tipo_doc",
		"destino",
		"area_depto",
		"data_lancto",
		"tipo_doc_hot",
		"sin_data",
		"cos_data",
		"dias_ultimo",
		"e_primeiro",
		"log1p_var_median_3m",
	]
	missing = [col for col in required if col not in df.columns]
	if missing:
		raise KeyError(f"Colunas obrigatorias ausentes em {label}: {missing}")
	if "mont_mi_z" not in df.columns and "mont_mi_wz" not in df.columns:
		raise KeyError(f"Coluna obrigatoria ausente em {label}: esperado 'mont_mi_z' ou 'mont_mi_wz'")


def _normalize_category(value: Any) -> str:
	"""Executa a rotina normalize category da etapa."""
	if pd.isna(value):
		return "AUTO"
	text = str(value).strip()
	if not text:
		return "AUTO"
	return text


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Normaliza chaves e colunas de referencia para uso consistente no pipeline."""
	df = df.copy()
	df["destino"] = df["destino"].astype(str)
	df["area_depto"] = df["area_depto"].map(_normalize_category)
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
	if GMM_TRAINING_ROWS_CAP <= 0 or len(train_full) <= GMM_TRAINING_ROWS_CAP:
		return train_full

	work = train_full.copy()
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["period_ym"] = work["data_lancto"].dt.to_period("M").astype(str)
	work["stratum"] = work["period_ym"].fillna("unknown") + "|" + work["destino"].astype(str).fillna("?")

	total_rows = len(work)
	if total_rows == 0:
		return work

	by_stratum = work.groupby("stratum", sort=False).size().reset_index(name="n")
	target = int(GMM_TRAINING_ROWS_CAP)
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

	quota_map = dict(zip(by_stratum["stratum"].astype(str).tolist(), by_stratum["quota"].astype(int).tolist()))
	parts: list[pd.DataFrame] = []
	for stratum, grp in work.groupby("stratum", sort=False):
		n_take = int(quota_map.get(str(stratum), 0))
		if n_take <= 0:
			continue
		if n_take >= len(grp):
			parts.append(grp)
		else:
			parts.append(grp.sample(n=n_take, random_state=GMM_RANDOM_STATE))

	sampled = pd.concat(parts, axis=0, ignore_index=False) if parts else work.iloc[0:0].copy()
	if len(sampled) > target:
		sampled = sampled.sample(n=target, random_state=GMM_RANDOM_STATE)
	sampled = sampled.sort_index(kind="stable").reset_index(drop=True)
	return sampled.drop(columns=["period_ym", "stratum"], errors="ignore")


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	"""Converte uma serie numerica para float32 com tratamento de nulos e infinitos."""
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	"""Monta a matriz escalar de entrada a partir das colunas numericas configuradas."""
	mont_z_col = "mont_mi_z" if "mont_mi_z" in df.columns else "mont_mi_wz"
	matrix = np.column_stack(
		[
			_to_float32_feature(df[mont_z_col], fill_value=0.0),
			_to_float32_feature(df["tipo_doc_hot"], fill_value=0.0),
			_to_float32_feature(df["sin_data"], fill_value=0.0),
			_to_float32_feature(df["cos_data"], fill_value=0.0),
			_to_float32_feature(df["dias_ultimo"], fill_value=-1.0),
			_to_float32_feature(df["e_primeiro"], fill_value=0.0),
			_to_float32_feature(df["log1p_var_median_3m"], fill_value=0.0),
		]
	).astype(np.float32, copy=False)
	matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
	np.clip(matrix, -FEATURE_ABS_CLIP, FEATURE_ABS_CLIP, out=matrix)
	return matrix, list(SCALAR_FEATURES)


def _select_n_components_by_bic(X_train: np.ndarray, k_min: int, k_max: int) -> tuple[int, list[float]]:
	"""Seleciona o numero de componentes do GMM minimizando BIC.

	Ajusta uma `GaussianMixture` para cada k em `[k_min, k_max]` e devolve o k
	com menor BIC, garantindo selecao estatistica do numero de modos. Em caso
	de falha de convergencia ou erro numerico, esse k recebe BIC=+inf e fica
	descartado da selecao. Retorna tambem a lista de BICs computados (na ordem
	dos k testados) para registro nos metadados.
	"""
	k_min = int(max(1, k_min))
	k_max = int(max(k_min, k_max))
	bics: list[float] = []
	best_k = k_min
	best_bic = float("inf")
	for k in range(k_min, k_max + 1):
		try:
			probe = GaussianMixture(
				n_components=k,
				covariance_type=GMM_COVARIANCE_TYPE,
				tol=float(GMM_TOL),
				reg_covar=float(GMM_REG_COVAR),
				max_iter=int(GMM_MAX_ITER),
				n_init=int(GMM_N_INIT),
				random_state=int(GMM_RANDOM_STATE),
			)
			probe.fit(X_train)
			bic = float(probe.bic(X_train))
		except Exception:
			bic = float("inf")
		bics.append(bic)
		if np.isfinite(bic) and bic < best_bic:
			best_bic = bic
			best_k = k
	return best_k, bics


def _fit_gmm(X_train: np.ndarray) -> tuple[BayesianGMMDetector, int, list[float]]:
	"""Ajusta o BayesianGMM com k selecionado por BIC.

	Primeiro varre k em [GMM_N_COMPONENTS, GMM_MAX_COMPONENTS] com `GaussianMixture`
	para escolher o k que minimiza BIC (criterio classico de selecao). Em seguida
	ajusta o `BayesianGaussianMixture` com esse k, mantendo a regularizacao do
	prior Dirichlet/Dirichlet-process.

	Retorna o detector treinado, o k selecionado e a lista de BICs por k.
	"""
	k_min = int(max(GMM_N_COMPONENTS, 1))
	k_max = int(max(GMM_MAX_COMPONENTS, k_min))
	selected_k, bics = _select_n_components_by_bic(X_train, k_min=k_min, k_max=k_max)
	base_kwargs = {
		"n_components": selected_k,
		"covariance_type": GMM_COVARIANCE_TYPE,
		"tol": float(GMM_TOL),
		"reg_covar": float(GMM_REG_COVAR),
		"max_iter": int(GMM_MAX_ITER),
		"n_init": int(GMM_N_INIT),
		"random_state": int(GMM_RANDOM_STATE),
		"weight_concentration_prior": (None if GMM_WEIGHT_CONCENTRATION_PRIOR is None else float(GMM_WEIGHT_CONCENTRATION_PRIOR)),
	}
	if str(GMM_WEIGHT_CONCENTRATION_PRIOR_TYPE).strip().lower() == "dirichlet_distribution":
		detector = BayesianGaussianMixture(
			weight_concentration_prior_type="dirichlet_distribution",
			**base_kwargs,
		)
	else:
		detector = BayesianGaussianMixture(
			weight_concentration_prior_type="dirichlet_process",
			**base_kwargs,
		)
	model = BayesianGMMDetector(detector=detector, contamination=float(GMM_CONTAMINATION))
	model.fit(X_train)
	return model, selected_k, bics


def _quantile_threshold(values: np.ndarray, contamination: float) -> float:
	"""Calcula o limiar pelo quantil informado sobre os scores validos."""
	arr = np.asarray(values, dtype=np.float64)
	arr = arr[np.isfinite(arr)]
	if arr.size == 0:
		return 0.0
	quantile = min(max(1.0 - float(contamination), 0.0), 1.0)
	return float(np.quantile(arr, q=quantile))


def _safe_bic_aic(detector: Any, X_train: np.ndarray) -> tuple[float, float]:
	"""Executa a rotina safe bic aic da etapa."""
	bic = float("nan")
	aic = float("nan")
	if hasattr(detector, "bic"):
		try:
			bic = float(detector.bic(X_train))
		except Exception:
			bic = float("nan")
	if hasattr(detector, "aic"):
		try:
			aic = float(detector.aic(X_train))
		except Exception:
			aic = float("nan")
	return bic, aic


def _predict_gmm(
	*,
	model: Any,
	score_df: pd.DataFrame,
	threshold_train_model: float,
) -> pd.DataFrame:
	"""Gera previsoes para gmm."""
	out = score_df.copy()
	predictions = np.empty(len(out), dtype=np.int8)
	degrees = np.empty(len(out), dtype=np.float32)

	for start in tqdm(range(0, len(out), GMM_SCORE_BATCH_SIZE), desc="Aplicando score", unit="lote", leave=False):
		stop = min(start + GMM_SCORE_BATCH_SIZE, len(out))
		chunk = out.iloc[start:stop]
		X_chunk, _ = _prepare_scalar_matrix(chunk)
		decision = np.asarray(model.decision_function(X_chunk), dtype=np.float32)
		degrees[start:stop] = decision
		predictions[start:stop] = (decision > threshold_train_model).astype(np.int8)

	out["atipico"] = predictions
	out["atipico_degree"] = degrees
	return out


def _calibrate_threshold_test(model: Any, test_df: pd.DataFrame) -> tuple[float, int, float]:
	"""Calibra o limiar de anomalia com base nos scores do painel de teste."""
	if len(test_df) == 0:
		return 0.0, 0, 0.0

	X_test, _ = _prepare_scalar_matrix(test_df)
	scores = np.asarray(model.decision_function(X_test), dtype=np.float64)
	scores = scores[np.isfinite(scores)]
	n_test_calibrated = int(scores.size)
	if n_test_calibrated == 0:
		return 0.0, 0, 0.0

	quantile = min(max(1.0 - float(GMM_CONTAMINATION), 0.0), 1.0)
	threshold_test = float(np.quantile(scores, q=quantile))
	anomaly_rate_test = float((scores > threshold_test).mean())
	return threshold_test, n_test_calibrated, anomaly_rate_test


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

	dict_pair_df = dict_pair_df[required_pair].copy()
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
	*,
	model: Any,
	feature_names: list[str],
	training_meta: dict[str, Any],
	threshold_train_model: float,
	threshold_test_calibrated: float,
	n_test_calibrated: int,
	anomaly_rate_train: float,
	anomaly_rate_test: float,
	threshold_delta_abs: float,
	threshold_delta_rel: float,
	threshold_stability_warning: bool,
	converged: bool,
	n_iter_em: int,
	lower_bound: float,
	bic: float,
	aic: float,
	selected_n_components: int,
	bic_sweep: list[float],
	score_rows: int,
	anomaly_rows: int,
	drift_stats_all: dict[str, float],
	drift_stats_anomalies: dict[str, float],
) -> None:
	"""Persiste o modelo treinado e os metadados de execucao."""
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	detector = getattr(model, "detector_", model)
	payload = {
		"model": detector,
		"model_kind": "sklearn_bayesian_gaussian_mixture",
		"threshold_train_model": float(threshold_train_model),
		"feature_names": feature_names,
		"scalar_features": SCALAR_FEATURES,
		"fill_values": {
			"mont_mi_z": 0.0,
			"tipo_doc_hot": 0,
			"sin_data": 0.0,
			"cos_data": 0.0,
			"dias_ultimo": -1.0,
			"e_primeiro": 0,
			"log1p_var_median_3m": 0.0,
		},
	}
	joblib.dump(payload, MODEL_PATH, compress=3)

	weights = np.asarray(getattr(model, "weights_", np.asarray([], dtype=np.float64)), dtype=np.float64)
	weights_fitted = [float(v) for v in weights.tolist()]
	n_components_fitted = int(weights.size)
	n_components_effective = int((weights > 1e-3).sum())
	training_rows_total = int(training_meta["training_rows_total"])
	training_rows_fit = int(training_rows_total if GMM_TRAINING_ROWS_CAP <= 0 else min(training_rows_total, GMM_TRAINING_ROWS_CAP))

	meta = {
		"model_type": "GMM",
		"algorithm_reference": "sklearn BayesianGaussianMixture (variational Bayes)",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(TRAIN_PATH),
			"test": str(TEST_PATH),
			"score": str(SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
		},
		"output_files": {
			"model": str(MODEL_PATH),
			"meta": str(MODEL_META_PATH),
			"csv": str(OUTPUT_CSV_PATH),
			"parquet": str(OUTPUT_PARQUET_PATH),
		},
		"parameters": {
			"n_components": int(GMM_N_COMPONENTS),
			"max_components": int(max(GMM_MAX_COMPONENTS, GMM_N_COMPONENTS, 1)),
			"weight_concentration_prior_type": str(GMM_WEIGHT_CONCENTRATION_PRIOR_TYPE),
			"weight_concentration_prior": (None if GMM_WEIGHT_CONCENTRATION_PRIOR is None else float(GMM_WEIGHT_CONCENTRATION_PRIOR)),
			"covariance_type": GMM_COVARIANCE_TYPE,
			"tol": float(GMM_TOL),
			"reg_covar": float(GMM_REG_COVAR),
			"max_iter": int(GMM_MAX_ITER),
			"n_init": int(GMM_N_INIT),
			"contamination": float(GMM_CONTAMINATION),
			"score_batch_size": int(GMM_SCORE_BATCH_SIZE),
			"training_rows_cap": int(GMM_TRAINING_ROWS_CAP),
			"random_state": int(GMM_RANDOM_STATE),
		},
		"feature_names": feature_names,
		"n_components_fitted": n_components_fitted,
		"n_components_effective": n_components_effective,
		"weights_fitted": weights_fitted,
		"converged": bool(converged),
		"n_iter_em": int(n_iter_em),
		"lower_bound": float(lower_bound),
		"bic": float(bic),
		"aic": float(aic),
		"selected_n_components": int(selected_n_components),
		"bic_sweep": [None if (b is None or not np.isfinite(b)) else float(b) for b in bic_sweep],
		"threshold_train_model": float(threshold_train_model),
		"threshold_test_calibrated": float(threshold_test_calibrated),
		"n_test_calibrated": int(n_test_calibrated),
		"anomaly_rate_train": float(anomaly_rate_train),
		"anomaly_rate_test": float(anomaly_rate_test),
		"threshold_delta_abs": float(threshold_delta_abs),
		"threshold_delta_rel": float(threshold_delta_rel),
		"threshold_stability_warning": bool(threshold_stability_warning),
		"training_rows": training_rows_total,
		"training_rows_fit": training_rows_fit,
		"score_rows": int(score_rows),
		"anomaly_rows": int(anomaly_rows),
		"drift_stats_all": drift_stats_all,
		"drift_stats_anomalies": drift_stats_anomalies,
		"score_definition": "atipico_degree = -log_likelihood(x | GMM); positivo; MAIOR = MAIS ANOMALO",
		"signal_note": "threshold_train_model e positivo; atipico=1 quando decision_function > threshold_train_model",
		"fit_sampling": "estratificado proporcional por periodo (YYYY-MM) e destino",
		"reference_stats_source": "dict_iqr.json por par destino-area_depto",
		"complementarity_note": "BGMM captura multimodalidade com poda automatica de componentes por inferencia variacional, reduzindo overfitting.",
		"gaussian_assumption_note": "BGMM assume mistura de gaussianas; pesos proximos de zero sao podados automaticamente no posterior.",
		"n_components_note": "n_components_effective representa quantos componentes permaneceram ativos (peso > 1e-3).",
		"embedding_dicts_required": [],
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


