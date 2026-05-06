from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple
import hashlib
import json
import logging
import os
import random
import sys
import time

_THIS = Path(__file__).resolve()
SRC_DIR = _THIS.parents[1]
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import AUTO_TOKEN, EMBEDDING_DIM_IK, FEATURE_ABS_CLIP, OOV_TOKEN, TCN_AUTOENCODER_CONFIG
from helpers import get_drift_logger, get_general_logger, log_drift_event, log_execution_event, _format_brl_series
from paths import (
	DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
	DICT_IQR_PATH,
	DICT_UNIT_TCN_AUTOENCODER_PATH,
	MODEL_ARTIFACTS_DIR,
	OUTPUT_DIR,
	PANEL_SCORE_PATH,
	PANEL_TEST_PATH,
	PANEL_TRAIN_PATH,
	TCN_AUTOENCODER_META_PATH,
	TCN_AUTOENCODER_MODEL_PATH,
	TCN_AUTOENCODER_OUTPUT_CSV_PATH,
	TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
)

# polars e shap são importados de forma tardia nas únicas funções que os utilizam
# (_build_sliding_windows e _compute_shap_values_temporal) para reduzir o tempo de
# inicialização do módulo em ambientes onde DLLs de extensão são carregados lentamente
# (ex: caminho OneDrive com varredura por antivírus).

CHECKPOINT_PATH = TCN_AUTOENCODER_MODEL_PATH.with_name(f"{TCN_AUTOENCODER_MODEL_PATH.stem}_checkpoint.pt")
CHECKPOINT_META_PATH = CHECKPOINT_PATH.with_suffix(".meta.json")
PREPROC_CACHE_PATH = TCN_AUTOENCODER_MODEL_PATH.with_name(f"{TCN_AUTOENCODER_MODEL_PATH.stem}_preproc_cache.json")
TRAIN_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_train_windows.npz"
TEST_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_test_windows.npz"
SCORE_WINDOWS_NPZ_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_score_windows.npz"
TCN_SCALER_PATH = MODEL_ARTIFACTS_DIR / "tcnautoencoder_scaler.json"

# Nomes-base canônicos dos artefatos .npy lidos/gravados por este módulo.
# Usar constantes aqui garante que as checagens de existência em _load_preproc_cache
# e as chamadas de salvamento em main() sempre referenciem os mesmos nomes de arquivo.
_TRAIN_SCALAR_NAME  = "tcnautoencoder_train_scalar"
_TEST_SCALAR_NAME   = "tcnautoencoder_test_scalar"
_SCORE_SCALAR_NAME  = "tcnautoencoder_score_scalar"
_TRAIN_ACCOUNT_NAME = "tcnautoencoder_train_account_idx"
_TEST_ACCOUNT_NAME  = "tcnautoencoder_test_account_idx"
_SCORE_ACCOUNT_NAME = "tcnautoencoder_score_account_idx"
_TRAIN_UNIT_NAME    = "tcnautoencoder_train_unit_idx"
_TEST_UNIT_NAME     = "tcnautoencoder_test_unit_idx"
_SCORE_UNIT_NAME    = "tcnautoencoder_score_unit_idx"

SCALAR_FEATURES = [
	"mont_mi_z",
	"tipo_doc_hot",
	"sin_data",
	"cos_data",
	"dias_ultimo",
	"e_primeiro",
	"log1p_var_median_3m",
]
DAILY_AGG_FEATURES = [
	"dia_soma_mont_mi",
	"dia_contagem_lanc",
	"dia_max_mont_mi",
	"dia_min_mont_mi",
	"dia_std_mont_mi",
	"dia_media_tipo_doc_hot",
	"dia_media_log1p_var_median_3m",
]
TCN_SCALER_COLUMNS = (
	"dia_soma_mont_mi",
	"dia_contagem_lanc",
	"dia_max_mont_mi",
	"dia_min_mont_mi",
	"dia_std_mont_mi",
	"dia_media_log1p_var_median_3m",
)
SET_POOL_FEATURES = [
	"set_mont_mi_z",
	"set_tipo_doc_hot",
	"set_sin_data",
	"set_cos_data",
	"set_dias_ultimo",
	"set_e_primeiro",
	"set_log1p_var_median_3m",
]
GROUP_COLUMNS = ["emp", "destino", "area_depto"]
IDENTITY_COLUMNS = [
	"id",
	"emp",
	"no_doc",
	"tipo_doc",
	"destino",
	"area_depto",
	"data_lancto",
	"mont_mi",
]
OUTPUT_BASE_COLUMNS = IDENTITY_COLUMNS + ["atipico", "atipico_degree", "avg", "median"]

LOAD_COLUMNS = sorted(
	set(
		IDENTITY_COLUMNS
		+ [
			"mont_mi_z",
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


class TemporalResidualBlock(nn.Module):
	"""Bloco residual convolucional 1-D dilatado de duas camadas com normalização por batch.

	Aplica duas passagens Conv1d→BN→ReLU→Dropout com uma conexão de atalho da entrada,
	produzindo saída com o mesmo formato da entrada.

	Args:
		channels: Número de canais de entrada e saída (o bloco preserva a dimensão de canais).
		kernel_size: Tamanho do kernel para as duas camadas convolucionais.
		dilation: Fator de dilatação aplicado às duas convoluções.
		dropout: Probabilidade de dropout aplicada após cada ativação.
	"""
	def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
		super().__init__()
		padding = ((kernel_size - 1) * dilation) // 2
		self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
		self.bn1 = nn.BatchNorm1d(channels)
		self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation)
		self.bn2 = nn.BatchNorm1d(channels)
		self.dropout = nn.Dropout(dropout)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		residual = x
		out = self.conv1(x)
		out = self.bn1(out)
		out = F.relu(out)
		out = self.dropout(out)
		out = self.conv2(out)
		out = self.bn2(out)
		out = self.dropout(out)
		return F.relu(out + residual)


class TcnAutoencoder(nn.Module):
	"""Autoencoder de Rede Convolucional Temporal (TCN) para detecção de anomalias em séries temporais.

	Codifica uma janela deslizante de features escalares junto com embeddings aprendidos
	para conta contábil e unidade organizacional em um gargalo compacto, depois decodifica
	de volta para a sequência escalar. O erro de reconstrução orienta a pontuação de anomalias.

	Args:
		scalar_dim: Número de features escalares de entrada por passo de tempo.
		account_vocab_size: Tamanho do vocabulário para o embedding de código de conta.
		unit_vocab_size: Tamanho do vocabulário para o embedding de unidade organizacional.
		sequence_length: Número de passos de tempo em cada janela deslizante.
		bottleneck_channels: Profundidade de canais do gargalo latente.
		bottleneck_time: Comprimento temporal do gargalo latente após pooling adaptativo.
		kernel_size: Tamanho do kernel compartilhado entre todas as camadas convolucionais.
		dropout: Probabilidade de dropout usada em toda a rede.
	"""
	def __init__(
		self,
		scalar_dim: int,
		account_vocab_size: int,
		unit_vocab_size: int,
		sequence_length: int,
		bottleneck_channels: int,
		bottleneck_time: int,
		kernel_size: int,
		dropout: float,
	) -> None:
		super().__init__()
		self.scalar_dim = int(scalar_dim)
		self.embedding_dim = int(EMBEDDING_DIM_IK)
		self.account_embedding = nn.Embedding(account_vocab_size, self.embedding_dim)
		self.unit_embedding = nn.Embedding(unit_vocab_size, self.embedding_dim)
		self.input_dim = self.scalar_dim + (2 * self.embedding_dim)
		self.output_dim = self.scalar_dim
		self.sequence_length = int(sequence_length)
		self.bottleneck_channels = int(bottleneck_channels)
		self.bottleneck_time = int(bottleneck_time)

		self.stem = nn.Sequential(
			nn.Conv1d(self.input_dim, 64, kernel_size=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
		)
		self.enc_block1 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=1, dropout=dropout)
		self.down1 = nn.Conv1d(64, 64, kernel_size=kernel_size, stride=3, padding=1)
		self.enc_block2 = TemporalResidualBlock(64, kernel_size=kernel_size, dilation=2, dropout=dropout)
		self.down2 = nn.Conv1d(64, self.bottleneck_channels, kernel_size=kernel_size, stride=2, padding=1)

		self.dec_block1 = nn.Sequential(
			nn.Conv1d(self.bottleneck_channels, 64, kernel_size=kernel_size, padding=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.dec_block2 = nn.Sequential(
			nn.Conv1d(64, 64, kernel_size=kernel_size, padding=1),
			nn.BatchNorm1d(64),
			nn.ReLU(),
			nn.Dropout(dropout),
		)
		self.out_conv = nn.Conv1d(64, self.output_dim, kernel_size=1)

	def compose_input(
		self,
		scalar_seq: torch.Tensor,
		account_idx_seq: torch.Tensor,
		unit_idx_seq: torch.Tensor,
	) -> torch.Tensor:
		account_vec = self.account_embedding(account_idx_seq)
		unit_vec = self.unit_embedding(unit_idx_seq)
		return torch.cat([scalar_seq, account_vec, unit_vec], dim=2)

	def encode(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		x = x_full_seq.transpose(1, 2)
		x = self.stem(x)
		x = self.enc_block1(x)
		x = self.down1(x)
		x = self.enc_block2(x)
		x = self.down2(x)
		return F.adaptive_avg_pool1d(x, self.bottleneck_time)

	def decode(self, z: torch.Tensor) -> torch.Tensor:
		mid_time = max(self.bottleneck_time * 2, self.sequence_length // 3)
		x = F.interpolate(z, size=mid_time, mode="linear", align_corners=False)
		x = self.dec_block1(x)
		x = F.interpolate(x, size=self.sequence_length, mode="linear", align_corners=False)
		x = self.dec_block2(x)
		x = self.out_conv(x)
		return x.transpose(1, 2)

	def forward(
		self,
		scalar_seq: torch.Tensor,
		account_idx_seq: torch.Tensor,
		unit_idx_seq: torch.Tensor,
	) -> tuple[torch.Tensor, torch.Tensor]:
		x_full = self.compose_input(scalar_seq, account_idx_seq, unit_idx_seq)
		z = self.encode(x_full)
		recon = self.decode(z)
		return recon, scalar_seq

	def forward_dense(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		z = self.encode(x_full_seq)
		return self.decode(z)


class ReconstructionErrorTemporalModel(nn.Module):
	"""Wrapper que expõe o erro de reconstrução MSE por amostra como saída do forward.

	Projetado para uso com ferramentas de explicabilidade baseadas em gradiente (ex: SHAP
	``GradientExplainer``).  O ``TcnAutoencoder`` embutido é chamado via ``forward_dense``,
	que espera o tensor de entrada pré-composto completo (escalares + embedding de conta
	+ embedding de unidade concatenados ao longo do eixo de features).

	Args:
		model: Uma instância treinada de ``TcnAutoencoder``.

	Retorna:
		Tensor de formato ``(B, 1, 1)`` contendo o erro quadrático médio de reconstrução
		sobre todos os passos de tempo e features escalares para cada amostra do lote.
	"""
	def __init__(self, model: TcnAutoencoder) -> None:
		super().__init__()
		self.model = model

	def forward(self, x_full_seq: torch.Tensor) -> torch.Tensor:
		recon = self.model.forward_dense(x_full_seq)
		scalar_target = x_full_seq[:, :, : self.model.scalar_dim]
		return ((recon - scalar_target) ** 2).mean(dim=(1, 2), keepdim=True)


@dataclass(frozen=True)
class SlidingWindowSpec:
	sorted_row_idx: np.ndarray
	endpoint_sorted_pos: np.ndarray
	endpoint_row_idx: np.ndarray
	sequence_length: int

	@property
	def count(self) -> int:
		return int(self.endpoint_sorted_pos.shape[0])


@dataclass(frozen=True)
class DenseMatrixRef:
	path: Path
	shape: tuple[int, int]
	dtype: str

	@property
	def feature_dim(self) -> int:
		return int(self.shape[1])


@dataclass(frozen=True)
class IndexVectorRef:
	path: Path
	shape: tuple[int]
	dtype: str


class PreprocessingResult(NamedTuple):
	account_vocab: dict[str, int]
	unit_vocab: dict[str, int]
	scalar_feature_names: list[str]
	train_scalar_ref: DenseMatrixRef
	test_scalar_ref: DenseMatrixRef
	score_scalar_ref: DenseMatrixRef
	train_account_ref: IndexVectorRef
	test_account_ref: IndexVectorRef
	score_account_ref: IndexVectorRef
	train_unit_ref: IndexVectorRef
	test_unit_ref: IndexVectorRef
	score_unit_ref: IndexVectorRef
	train_windows: SlidingWindowSpec
	test_windows: SlidingWindowSpec
	score_windows: SlidingWindowSpec
	score_groups_total: int
	score_groups_excluded: int
	score_len: int
	global_avg: float
	global_median: float
	step_results: dict[int, str]


class SlidingWindowDataset(Dataset):
	"""Dataset PyTorch que materializa lotes de janelas deslizantes a partir de arquivos .npy mapeados em memória.

	As matrizes escalares e vetores de índice nunca são carregados inteiramente na RAM;
	são mapeados em memória no primeiro acesso e compartilhados entre workers do DataLoader
	via ``mmap_mode="r"``.  Os campos de cache são limpos no pickle (``__getstate__``)
	para que cada processo worker reabra seu próprio handle mmap.

	Args:
		scalar_ref: Referência à matriz escalar mapeada em memória ``(N, F)``.
		account_idx_ref: Referência ao vetor de índices de conta ``(N,)``.
		unit_idx_ref: Referência ao vetor de índices de unidade ``(N,)``.
		window_spec: Especificação pré-computada das janelas deslizantes (endpoints e índices ordenados).
	"""

	def __init__(
		self,
		scalar_ref: DenseMatrixRef,
		account_idx_ref: IndexVectorRef,
		unit_idx_ref: IndexVectorRef,
		window_spec: SlidingWindowSpec,
	) -> None:
		self.scalar_ref = scalar_ref
		self.account_idx_ref = account_idx_ref
		self.unit_idx_ref = unit_idx_ref
		self.sorted_row_idx = window_spec.sorted_row_idx
		self.endpoint_sorted_pos = window_spec.endpoint_sorted_pos
		self.sequence_length = int(window_spec.sequence_length)
		self._window_offsets = np.arange(self.sequence_length, dtype=np.int64)
		self._scalar_matrix_cache: np.ndarray | None = None
		self._account_idx_cache: np.ndarray | None = None
		self._unit_idx_cache: np.ndarray | None = None

	def __len__(self) -> int:
		return int(self.endpoint_sorted_pos.shape[0])

	def __getitem__(self, index: int) -> int:
		return int(self.endpoint_sorted_pos[index])

	def __getstate__(self) -> dict[str, Any]:
		state = self.__dict__.copy()
		state["_scalar_matrix_cache"] = None
		state["_account_idx_cache"] = None
		state["_unit_idx_cache"] = None
		return state

	def _scalar_matrix(self) -> np.ndarray:
		if self._scalar_matrix_cache is None:
			self._scalar_matrix_cache = np.load(self.scalar_ref.path, mmap_mode="r")
		assert self._scalar_matrix_cache is not None
		return self._scalar_matrix_cache

	def _account_idx(self) -> np.ndarray:
		if self._account_idx_cache is None:
			self._account_idx_cache = np.load(self.account_idx_ref.path, mmap_mode="r")
		assert self._account_idx_cache is not None
		return self._account_idx_cache

	def _unit_idx(self) -> np.ndarray:
		if self._unit_idx_cache is None:
			self._unit_idx_cache = np.load(self.unit_idx_ref.path, mmap_mode="r")
		assert self._unit_idx_cache is not None
		return self._unit_idx_cache

	def materialize_by_endpoints(self, endpoint_sorted_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		if len(endpoint_sorted_pos) == 0:
			empty_scalar = np.empty((0, self.sequence_length, self.scalar_ref.feature_dim), dtype=np.float32)
			empty_idx = np.empty((0, self.sequence_length), dtype=np.int64)
			return empty_scalar, empty_idx, empty_idx

		scalar_matrix = self._scalar_matrix()
		account_idx = self._account_idx()
		unit_idx = self._unit_idx()

		window_starts = endpoint_sorted_pos - (self.sequence_length - 1)
		window_sorted_pos = window_starts[:, None] + self._window_offsets[None, :]
		window_row_idx = self.sorted_row_idx[window_sorted_pos]
		scalar_seq = scalar_matrix[window_row_idx].astype(np.float32, copy=False)
		account_seq = account_idx[window_row_idx].astype(np.int64, copy=False)
		unit_seq = unit_idx[window_row_idx].astype(np.int64, copy=False)
		return scalar_seq, account_seq, unit_seq

	def materialize_by_indices(self, sample_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		if len(sample_indices) == 0:
			empty_scalar = np.empty((0, self.sequence_length, self.scalar_ref.feature_dim), dtype=np.float32)
			empty_idx = np.empty((0, self.sequence_length), dtype=np.int64)
			return empty_scalar, empty_idx, empty_idx
		endpoints = self.endpoint_sorted_pos[sample_indices]
		return self.materialize_by_endpoints(endpoints)

	def collate_endpoints(self, batch_endpoints: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		endpoints_np = np.asarray(batch_endpoints, dtype=np.int64)
		scalar_np, account_np, unit_np = self.materialize_by_endpoints(endpoints_np)
		return torch.from_numpy(scalar_np), torch.from_numpy(account_np), torch.from_numpy(unit_np)


def _compute_data_fingerprint(cfg: Any) -> str:
	"""Executa a rotina compute data fingerprint da etapa."""
	parts: list[str] = []
	for path in (PANEL_TRAIN_PATH, PANEL_TEST_PATH, PANEL_SCORE_PATH):
		stat = path.stat()
		parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
	parts.append(f"sequence_length:{cfg.sequence_length}")
	parts.append(f"embedding_dim:{EMBEDDING_DIM_IK}")
	temporal_strategy = _resolve_temporal_strategy(cfg)
	parts.append(f"temporal_strategy:{temporal_strategy}")
	parts.append(f"set_pooling:{_resolve_set_pooling(cfg)}")
	parts.append(f"tcn_scaler_columns:{'|'.join(TCN_SCALER_COLUMNS)}")
	if temporal_strategy == "dia_agregado" and TCN_SCALER_PATH.exists():
		stat = TCN_SCALER_PATH.stat()
		parts.append(f"tcn_scaler:{TCN_SCALER_PATH.name}:{stat.st_mtime_ns}:{stat.st_size}")
		try:
			with open(TCN_SCALER_PATH, "rb") as fp:
				parts.append(f"tcn_scaler_sha1:{hashlib.sha1(fp.read()).hexdigest()}")
		except OSError:
			parts.append("tcn_scaler_sha1:unavailable")
	else:
		parts.append("tcn_scaler:unavailable")
	return hashlib.sha1("|".join(parts).encode()).hexdigest()


def _compute_and_save_tcn_scaler(train_temporal_df: pd.DataFrame, path: Path) -> dict[str, dict[str, float]]:
	"""Calcula e salva estatisticas (mean/std) do scaler local para estrategia dia_agregado."""
	scaler: dict[str, dict[str, float]] = {}
	for col in TCN_SCALER_COLUMNS:
		series = pd.to_numeric(train_temporal_df[col], errors="coerce") if col in train_temporal_df.columns else pd.Series([], dtype="float64")
		arr = series.to_numpy(dtype=np.float64, copy=False)
		arr = arr[np.isfinite(arr)]
		if arr.size == 0:
			mean = 0.0
			std = 1.0
		else:
			mean = float(np.mean(arr))
			std = float(np.std(arr, ddof=0))
		if not np.isfinite(std) or std == 0.0:
			std = 1.0
		scaler[col] = {"mean": float(mean), "std": float(std)}

	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as fp:
		json.dump(scaler, fp, ensure_ascii=False, indent=2)
	return scaler


def _load_tcn_scaler(path: Path) -> dict[str, dict[str, float]]:
	"""Carrega o scaler local do TCN salvo em JSON."""
	with open(path, "r", encoding="utf-8-sig") as fp:
		payload = json.load(fp)
	if not isinstance(payload, dict):
		raise ValueError("Scaler TCN invalido: objeto JSON deve ser um dicionario")

	scaler: dict[str, dict[str, float]] = {}
	for col in TCN_SCALER_COLUMNS:
		raw_stats = payload.get(col, {})
		if not isinstance(raw_stats, dict):
			raw_stats = {}
		mean = float(raw_stats.get("mean", 0.0))
		std = float(raw_stats.get("std", 1.0))
		if not np.isfinite(std) or std == 0.0:
			std = 1.0
		scaler[col] = {"mean": mean, "std": std}
	return scaler


def _apply_tcn_scaler(df: pd.DataFrame, scaler: dict[str, dict[str, float]]) -> pd.DataFrame:
	"""Aplica z-score nas colunas do scaler presentes no DataFrame informado."""
	work = df.copy()
	for col in TCN_SCALER_COLUMNS:
		if col not in work.columns or col not in scaler:
			continue
		stats = scaler[col]
		mean = float(stats.get("mean", 0.0))
		std = float(stats.get("std", 1.0))
		if not np.isfinite(std) or std == 0.0:
			std = 1.0
		work[col] = pd.to_numeric(work[col], errors="coerce")
		work[col] = (work[col] - mean) / std
	return work


def _save_windows_npz(path: Path, spec: SlidingWindowSpec) -> None:
	"""Serializa um ``SlidingWindowSpec`` em formato .npz comprimido no caminho especificado."""
	np.savez(
		path,
		sorted_row_idx=spec.sorted_row_idx,
		endpoint_sorted_pos=spec.endpoint_sorted_pos,
		endpoint_row_idx=spec.endpoint_row_idx,
	)


def _load_windows_npz(path: Path, sequence_length: int) -> SlidingWindowSpec:
	"""Executa a rotina load windows npz da etapa."""
	data = np.load(path)
	return SlidingWindowSpec(
		sorted_row_idx=data["sorted_row_idx"].astype(np.int64, copy=False),
		endpoint_sorted_pos=data["endpoint_sorted_pos"].astype(np.int64, copy=False),
		endpoint_row_idx=data["endpoint_row_idx"].astype(np.int64, copy=False),
		sequence_length=int(sequence_length),
	)


def _reconstruct_dense_ref(name: str) -> DenseMatrixRef:
	"""Reconstrói um ``DenseMatrixRef`` a partir de um arquivo ``<name>_dense.npy`` existente em ``MODEL_ARTIFACTS_DIR``."""
	path = MODEL_ARTIFACTS_DIR / f"{name}_dense.npy"
	arr = np.load(path, mmap_mode="r")
	return DenseMatrixRef(path=path, shape=(int(arr.shape[0]), int(arr.shape[1])), dtype=str(arr.dtype))


def _reconstruct_index_ref(name: str) -> IndexVectorRef:
	"""Reconstrói um ``IndexVectorRef`` a partir de um arquivo ``<name>.npy`` existente em ``MODEL_ARTIFACTS_DIR``."""
	path = MODEL_ARTIFACTS_DIR / f"{name}.npy"
	arr = np.load(path, mmap_mode="r")
	return IndexVectorRef(path=path, shape=(int(arr.shape[0]),), dtype=str(arr.dtype))


def _save_preproc_cache(
	fingerprint: str,
	account_vocab: dict[str, int],
	unit_vocab: dict[str, int],
	scalar_feature_names: list[str],
	score_groups_total: int,
	score_groups_excluded: int,
	score_len: int,
	global_avg: float,
	global_median: float,
	train_windows: SlidingWindowSpec,
	test_windows: SlidingWindowSpec,
	score_windows: SlidingWindowSpec,
) -> None:
	"""Executa a rotina save preproc cache da etapa."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	payload: dict[str, Any] = {
		"fingerprint": fingerprint,
		"account_vocab": account_vocab,
		"unit_vocab": unit_vocab,
		"scalar_feature_names": scalar_feature_names,
		"score_groups_total": int(score_groups_total),
		"score_groups_excluded": int(score_groups_excluded),
		"score_len": int(score_len),
		"global_avg": float(global_avg),
		"global_median": float(global_median),
	}
	with open(PREPROC_CACHE_PATH, "w", encoding="utf-8") as fp:
		json.dump(payload, fp, ensure_ascii=False)
	_save_windows_npz(TRAIN_WINDOWS_NPZ_PATH, train_windows)
	_save_windows_npz(TEST_WINDOWS_NPZ_PATH, test_windows)
	_save_windows_npz(SCORE_WINDOWS_NPZ_PATH, score_windows)


def _load_preproc_cache(fingerprint: str) -> dict[str, Any] | None:
	"""Retorna os dados de pré-processamento em cache se a impressão digital corresponder e todos os artefatos .npy/.npz existirem."""
	if not PREPROC_CACHE_PATH.exists():
		return None
	for npz_path in (TRAIN_WINDOWS_NPZ_PATH, TEST_WINDOWS_NPZ_PATH, SCORE_WINDOWS_NPZ_PATH):
		if not npz_path.exists():
			return None
	for npy_name in (
		f"{_TRAIN_SCALAR_NAME}_dense",
		f"{_TEST_SCALAR_NAME}_dense",
		f"{_SCORE_SCALAR_NAME}_dense",
	):
		if not (MODEL_ARTIFACTS_DIR / f"{npy_name}.npy").exists():
			return None
	for npy_name in (
		_TRAIN_ACCOUNT_NAME,
		_TEST_ACCOUNT_NAME,
		_SCORE_ACCOUNT_NAME,
		_TRAIN_UNIT_NAME,
		_TEST_UNIT_NAME,
		_SCORE_UNIT_NAME,
	):
		if not (MODEL_ARTIFACTS_DIR / f"{npy_name}.npy").exists():
			return None
	try:
		with open(PREPROC_CACHE_PATH, encoding="utf-8") as fp:
			cache: dict[str, Any] = json.load(fp)
	except Exception as exc:
		logging.getLogger(__name__).warning("Falha ao ler cache %s: %s", PREPROC_CACHE_PATH, exc)
		return None
	if cache.get("fingerprint") != fingerprint:
		return None
	return cache


def _configure_torch_threads() -> dict[str, int]:
	"""Configura o número de threads do PyTorch com base na contagem de CPUs disponíveis e retorna um dicionário com os valores efetivos."""
	total_threads = max(1, int(os.cpu_count() or 1))
	torch.set_num_threads(total_threads)
	interop_threads = total_threads
	try:
		torch.set_num_interop_threads(total_threads)
	except RuntimeError:
		interop_threads = int(torch.get_num_interop_threads())

	return {
		"num_threads": int(torch.get_num_threads()),
		"num_interop_threads": int(interop_threads),
	}


def _save_npy(name: str, array: np.ndarray) -> Path:
	"""Cria o diretório de artefatos se necessário, salva *array* em ``MODEL_ARTIFACTS_DIR/<name>.npy`` e retorna o caminho."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	path = MODEL_ARTIFACTS_DIR / f"{name}.npy"
	np.save(path, array, allow_pickle=False)
	return path


def _save_dense_matrix_to_npy(name: str, matrix: np.ndarray) -> DenseMatrixRef:
	"""Salva a matriz densa em arquivo NPY e retorna a referencia de leitura mapeada."""
	path = _save_npy(f"{name}_dense", matrix)
	return DenseMatrixRef(path=path, shape=(int(matrix.shape[0]), int(matrix.shape[1])), dtype=str(matrix.dtype))


def _save_index_vector_to_npy(name: str, vector: np.ndarray) -> IndexVectorRef:
	"""Executa a rotina save index vector to npy da etapa."""
	path = _save_npy(name, vector)
	return IndexVectorRef(path=path, shape=(int(vector.shape[0]),), dtype=str(vector.dtype))


def _jsonify_rng_state(value: Any) -> Any:
	"""Converte estruturas de estado RNG para formato serializável em JSON."""
	if isinstance(value, tuple):
		return {"__kind__": "tuple", "items": [_jsonify_rng_state(item) for item in value]}
	if isinstance(value, list):
		return [_jsonify_rng_state(item) for item in value]
	if isinstance(value, dict):
		return {str(key): _jsonify_rng_state(item) for key, item in value.items()}
	if isinstance(value, np.ndarray):
		return {
			"__kind__": "ndarray",
			"dtype": str(value.dtype),
			"items": value.tolist(),
		}
	if isinstance(value, np.integer | np.floating):
		return value.item()
	return value


def _dejsonify_rng_state(value: Any) -> Any:
	"""Reconstrói estruturas de estado RNG serializadas em JSON."""
	if isinstance(value, list):
		return [_dejsonify_rng_state(item) for item in value]
	if isinstance(value, dict):
		kind = value.get("__kind__")
		if kind == "tuple":
			items = value.get("items", [])
			return tuple(_dejsonify_rng_state(item) for item in items)
		if kind == "ndarray":
			dtype = np.dtype(str(value.get("dtype", "float64")))
			items = value.get("items", [])
			return np.asarray(items, dtype=dtype)
		return {key: _dejsonify_rng_state(item) for key, item in value.items()}
	return value


def _prompt_checkpoint_resume() -> bool:
	"""Detecta checkpoint existente e pergunta ao usuário se deseja retomá-lo.

	Retorna True se o usuário optar por retomar; False caso contrário.
	Retorna True automaticamente quando executado de forma não interativa (sem TTY).
	"""
	if not CHECKPOINT_PATH.exists() or not CHECKPOINT_META_PATH.exists():
		return False
	try:
		with open(CHECKPOINT_META_PATH, encoding="utf-8") as fp:
			chkpt_meta: dict[str, Any] = json.load(fp)
	except Exception as exc:
		logging.getLogger(__name__).warning("Falha ao carregar metadados de checkpoint %s: %s", CHECKPOINT_META_PATH, exc)
		return False

	last_epoch = int(chkpt_meta.get("epoch", -1))
	best_val_loss = float(chkpt_meta.get("best_val_loss", float("nan")))
	history: list[dict[str, Any]] = list(chkpt_meta.get("history", []))
	if history:
		train_loss = history[-1].get("train_loss", float("nan"))
		val_loss = history[-1].get("val_loss", float("nan"))
	else:
		train_loss = float("nan")
		val_loss = best_val_loss
	lr = float(chkpt_meta.get("last_lr", float("nan")))
	created_at = chkpt_meta.get("created_at", "")

	_prompt_logger = logging.getLogger(__name__)
	_prompt_logger.info("")
	_prompt_logger.info("=" * 60)
	_prompt_logger.info("  Checkpoint de treinamento encontrado")
	_prompt_logger.info("  Criado em  : %s", created_at)
	_prompt_logger.info("  Ultima epoch: %s", last_epoch)
	_prompt_logger.info("  train_loss  : %.6f", train_loss)
	_prompt_logger.info("  val_loss    : %.6f", val_loss)
	_prompt_logger.info("  best_val_loss: %.6f", best_val_loss)
	_prompt_logger.info("  lr          : %.2e", lr)
	_prompt_logger.info("=" * 60)

	if not sys.stdin.isatty():
		_prompt_logger.info("Execucao nao-interativa detectada. Retomando automaticamente.")
		return True

	try:
		answer = input("Deseja retomar o treinamento a partir deste checkpoint? [Y/n]: ").strip().lower()
	except (EOFError, KeyboardInterrupt):
		_prompt_logger.info("")
		return True

	return answer not in ("n", "nao", "no")


def _run_preprocessing(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
	score_df: pd.DataFrame,
	cfg: Any,
	fingerprint: str,
) -> PreprocessingResult:
	"""Executa o pre-processamento completo e retorna artefatos para treino e score."""
	_validate_required_columns(train_df, "painel_train")
	_validate_required_columns(test_df, "painel_test")
	_validate_required_columns(score_df, "PAINEL_FIT")

	train_df = _prepare_reference_keys(train_df)
	test_df = _prepare_reference_keys(test_df)
	score_df = _prepare_reference_keys(score_df)
	train_temporal_df = _prepare_temporal_panel_for_tcn(train_df, cfg)
	test_temporal_df = _prepare_temporal_panel_for_tcn(test_df, cfg)
	score_temporal_df = _prepare_temporal_panel_for_tcn(score_df, cfg)
	if _resolve_temporal_strategy(cfg) == "dia_agregado":
		tcn_scaler = _compute_and_save_tcn_scaler(train_temporal_df, TCN_SCALER_PATH)
		train_temporal_df = _apply_tcn_scaler(train_temporal_df, tcn_scaler)
		test_temporal_df = _apply_tcn_scaler(test_temporal_df, tcn_scaler)
		score_temporal_df = _apply_tcn_scaler(score_temporal_df, tcn_scaler)

	account_vocab, unit_vocab = _build_vocabs_from_train(train_temporal_df)

	# Processamento sequencial por painel: cada painel é processado e seus arrays
	# NumPy são persistidos em disco e imediatamente liberados da RAM, reduzindo o
	# pico de memória em ~2/3 comparado ao processamento paralelo.
	x_train_scalar, scalar_feature_names = _prepare_scalar_matrix(train_temporal_df)
	train_account_idx = _map_category_to_index(train_temporal_df["destino"], account_vocab, fill_auto=False)
	train_unit_idx = _map_category_to_index(train_temporal_df["area_depto"], unit_vocab, fill_auto=True)
	train_scalar_ref = _save_dense_matrix_to_npy(_TRAIN_SCALAR_NAME, x_train_scalar)
	train_account_ref = _save_index_vector_to_npy(_TRAIN_ACCOUNT_NAME, train_account_idx)
	train_unit_ref = _save_index_vector_to_npy(_TRAIN_UNIT_NAME, train_unit_idx)
	del x_train_scalar, train_account_idx, train_unit_idx

	x_test_scalar, _ = _prepare_scalar_matrix(test_temporal_df)
	test_account_idx = _map_category_to_index(test_temporal_df["destino"], account_vocab, fill_auto=False)
	test_unit_idx = _map_category_to_index(test_temporal_df["area_depto"], unit_vocab, fill_auto=True)
	test_scalar_ref = _save_dense_matrix_to_npy(_TEST_SCALAR_NAME, x_test_scalar)
	test_account_ref = _save_index_vector_to_npy(_TEST_ACCOUNT_NAME, test_account_idx)
	test_unit_ref = _save_index_vector_to_npy(_TEST_UNIT_NAME, test_unit_idx)
	del x_test_scalar, test_account_idx, test_unit_idx

	x_score_scalar, _ = _prepare_scalar_matrix(score_temporal_df)
	score_account_idx = _map_category_to_index(score_temporal_df["destino"], account_vocab, fill_auto=False)
	score_unit_idx = _map_category_to_index(score_temporal_df["area_depto"], unit_vocab, fill_auto=True)
	score_scalar_ref = _save_dense_matrix_to_npy(_SCORE_SCALAR_NAME, x_score_scalar)
	score_account_ref = _save_index_vector_to_npy(_SCORE_ACCOUNT_NAME, score_account_idx)
	score_unit_ref = _save_index_vector_to_npy(_SCORE_UNIT_NAME, score_unit_idx)
	del x_score_scalar, score_account_idx, score_unit_idx

	# Libera cada DataFrame logo após construir suas janelas, sem aguardar os demais painéis.
	global_avg, global_median = _build_global_reference_stats(train_df)
	train_windows = _build_sliding_windows(train_temporal_df, cfg.sequence_length)
	del train_df, train_temporal_df

	test_windows = _build_sliding_windows(test_temporal_df, cfg.sequence_length)
	del test_df, test_temporal_df

	score_group_sizes = score_temporal_df.groupby(GROUP_COLUMNS, dropna=False, observed=False).size()
	score_groups_total = int(score_group_sizes.shape[0])
	score_groups_excluded = int((score_group_sizes < int(cfg.sequence_length)).sum())
	score_len = len(score_temporal_df)
	score_windows = _build_sliding_windows(score_temporal_df, cfg.sequence_length)
	del score_df, score_temporal_df

	_save_preproc_cache(
		fingerprint,
		account_vocab,
		unit_vocab,
		scalar_feature_names,
		score_groups_total,
		score_groups_excluded,
		score_len,
		global_avg,
		global_median,
		train_windows,
		test_windows,
		score_windows,
	)

	step_results = {
		2: "validacao_ok",
		3: f"chaves_ok; estrategia={_resolve_temporal_strategy(cfg)}",
		4: f"account_vocab={len(account_vocab)}; unit_vocab={len(unit_vocab)}",
		5: f"features={len(scalar_feature_names)}",
		6: (
			f"train_windows={train_windows.count}; test_windows={test_windows.count}; score_windows={score_windows.count}; "
			f"{score_groups_excluded} contas excluidas do score TCN por sequencia insuficiente (< {cfg.sequence_length} lancamentos) "
			f"em {score_groups_total} grupos"
		),
	}

	return PreprocessingResult(
		account_vocab=account_vocab,
		unit_vocab=unit_vocab,
		scalar_feature_names=scalar_feature_names,
		train_scalar_ref=train_scalar_ref,
		test_scalar_ref=test_scalar_ref,
		score_scalar_ref=score_scalar_ref,
		train_account_ref=train_account_ref,
		test_account_ref=test_account_ref,
		score_account_ref=score_account_ref,
		train_unit_ref=train_unit_ref,
		test_unit_ref=test_unit_ref,
		score_unit_ref=score_unit_ref,
		train_windows=train_windows,
		test_windows=test_windows,
		score_windows=score_windows,
		score_groups_total=score_groups_total,
		score_groups_excluded=score_groups_excluded,
		score_len=score_len,
		global_avg=global_avg,
		global_median=global_median,
		step_results=step_results,
	)


def _run_scoring(
	model: TcnAutoencoder,
	score_dataset: SlidingWindowDataset,
	score_windows: SlidingWindowSpec,
	cfg: Any,
	score_len: int,
	global_avg: float,
	global_median: float,
	*,
	threshold: float,
	device: torch.device,
	drift_logger: Any,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
	"""Executa o score do painel e retorna erros, mascaras e dataframe enriquecido."""
	score_errors = _compute_reconstruction_errors(model, score_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro score")
	score_window_anomaly_mask = score_errors > threshold
	score_window_anomaly_count = int(score_window_anomaly_mask.sum())
	all_stats = _compute_degree_stats(score_errors)
	anomaly_stats = _compute_degree_stats(score_errors[score_window_anomaly_mask])
	log_drift_event(
		drift_logger,
		executed_file=__file__,
		model_name="tcnautoencoder",
		stage="score",
		stats_all=all_stats,
		stats_anomalies=anomaly_stats,
		extra={
			"threshold_degree": float(threshold),
			"score_windows": int(score_errors.shape[0]),
			"anomaly_windows": int(score_window_anomaly_count),
			"score_rows": int(score_len),
			"anomaly_rows": int(score_window_anomaly_count),
		},
	)

	row_error = np.full(score_len, np.nan, dtype=np.float32)
	row_error[score_windows.endpoint_row_idx] = score_errors
	row_anomaly_mask = np.zeros(score_len, dtype=bool)
	row_anomaly_mask[score_windows.endpoint_row_idx] = score_window_anomaly_mask
	anomaly_count = int(row_anomaly_mask.sum())

	score_df = _prepare_temporal_panel_for_tcn(_prepare_reference_keys(_read_panel(PANEL_SCORE_PATH)), cfg)
	if _resolve_temporal_strategy(cfg) == "dia_agregado" and TCN_SCALER_PATH.exists():
		score_df = _apply_tcn_scaler(score_df, _load_tcn_scaler(TCN_SCALER_PATH))
	result_df = score_df.loc[row_anomaly_mask].copy()
	result_df["atipico"] = 1
	result_df["atipico_degree"] = row_error[row_anomaly_mask]
	dict_pair_df = _load_iqr_dictionary(DICT_IQR_PATH)
	result_df = _enrich_with_reference_stats(result_df, dict_pair_df, global_avg, global_median)

	return result_df, row_error, row_anomaly_mask, anomaly_count


def _run_shap(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	score_dataset: SlidingWindowDataset,
	train_windows: SlidingWindowSpec,
	score_windows: SlidingWindowSpec,
	row_anomaly_mask: np.ndarray,
	scalar_feature_names: list[str],
	cfg: Any,
	device: torch.device,
	result_df: pd.DataFrame,
) -> pd.DataFrame:
	"""Executa o calculo de SHAP e adiciona contribuicoes no dataframe de resultado."""
	anomaly_count = int(row_anomaly_mask.sum())
	score_window_anomaly_mask = row_anomaly_mask[score_windows.endpoint_row_idx]

	if anomaly_count > 0 and train_windows.count > 0:
		bg_idx = _RNG.choice(
			train_windows.count,
			size=min(cfg.shap_sample, train_windows.count),
			replace=False,
		)
		bg_scalar, bg_account, bg_unit = train_dataset.materialize_by_indices(bg_idx)
		target_idx = np.flatnonzero(score_window_anomaly_mask).astype(np.int64, copy=False)
		tg_scalar, tg_account, tg_unit = score_dataset.materialize_by_indices(target_idx)

		with torch.no_grad():
			bg_x_full = model.compose_input(
				torch.from_numpy(bg_scalar).to(device),
				torch.from_numpy(bg_account).to(device),
				torch.from_numpy(bg_unit).to(device),
			).detach().cpu().numpy().astype(np.float32)
			tg_x_full = model.compose_input(
				torch.from_numpy(tg_scalar).to(device),
				torch.from_numpy(tg_account).to(device),
				torch.from_numpy(tg_unit).to(device),
			).detach().cpu().numpy().astype(np.float32)
		shap_values, shap_peak_timestep, shap_peak_contribution = _compute_shap_values_temporal(
			model,
			bg_x_full,
			tg_x_full,
			cfg.score_batch_size,
			device,
		)
		shap_values = shap_values[:, : len(scalar_feature_names)]
		result_df["shap_peak_timestep"] = shap_peak_timestep
		result_df["shap_peak_contribution"] = shap_peak_contribution
		for idx, feature_name in enumerate(scalar_feature_names):
			result_df[f"shap_{feature_name}"] = shap_values[:, idx]
	else:
		result_df["shap_peak_timestep"] = pd.Series(dtype="int32")
		result_df["shap_peak_contribution"] = pd.Series(dtype="float32")
		for feature_name in scalar_feature_names:
			result_df[f"shap_{feature_name}"] = pd.Series(dtype="float32")

	return result_df


def main() -> None:
	"""Executa o fluxo principal deste modulo."""
	cfg = TCN_AUTOENCODER_CONFIG
	thread_info = _configure_torch_threads()
	_seed_everything(cfg.random_state)
	device = torch.device(cfg.device)
	logger = get_general_logger(__file__)
	drift_logger = get_drift_logger()
	total_steps = 13

	resume_from_checkpoint = _prompt_checkpoint_resume()

	def _log_step(step_idx: int, step_name: str, step_start: datetime, result: str) -> None:
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"{step_idx}/{total_steps} - {step_name}",
			start_time=step_start,
			end_time=datetime.now(),
			result=result,
		)

	with tqdm(total=total_steps, desc="Pipeline TCN Autoencoder", unit="etapa") as pbar:
		step_start = datetime.now()
		train_df, test_df, score_df = _load_panels()
		_log_step(1, "carregar paineis", step_start, f"train={len(train_df)}; test={len(test_df)}; score={len(score_df)}")
		pbar.update(1)

		fingerprint = _compute_data_fingerprint(cfg)
		preproc_cache: dict[str, Any] | None = _load_preproc_cache(fingerprint) if resume_from_checkpoint else None

		if preproc_cache is not None:
			# Etapas 2-6: pula pré-processamento pesado e reaproveita artefatos .npy/.npz persistidos.
			_skip_ts = datetime.now()
			_log_step(2, "validar colunas obrigatorias", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(3, "preparar chaves de referencia", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(4, "construir vocabularios", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(5, "montar matrizes escalares e indices", _skip_ts, "pulado (cache valido)")
			pbar.update(1)
			_log_step(6, "construir janelas temporais", _skip_ts, "pulado (cache valido)")
			pbar.update(1)

			account_vocab: dict[str, int] = preproc_cache["account_vocab"]
			unit_vocab: dict[str, int] = preproc_cache["unit_vocab"]
			scalar_feature_names: list[str] = preproc_cache["scalar_feature_names"]
			score_groups_total: int = preproc_cache["score_groups_total"]
			score_groups_excluded: int = preproc_cache["score_groups_excluded"]
			score_len: int = preproc_cache["score_len"]
			global_avg: float = preproc_cache["global_avg"]
			global_median: float = preproc_cache["global_median"]

			train_scalar_ref = _reconstruct_dense_ref(_TRAIN_SCALAR_NAME)
			test_scalar_ref = _reconstruct_dense_ref(_TEST_SCALAR_NAME)
			score_scalar_ref = _reconstruct_dense_ref(_SCORE_SCALAR_NAME)
			train_account_ref = _reconstruct_index_ref(_TRAIN_ACCOUNT_NAME)
			test_account_ref = _reconstruct_index_ref(_TEST_ACCOUNT_NAME)
			score_account_ref = _reconstruct_index_ref(_SCORE_ACCOUNT_NAME)
			train_unit_ref = _reconstruct_index_ref(_TRAIN_UNIT_NAME)
			test_unit_ref = _reconstruct_index_ref(_TEST_UNIT_NAME)
			score_unit_ref = _reconstruct_index_ref(_SCORE_UNIT_NAME)

			train_windows = _load_windows_npz(TRAIN_WINDOWS_NPZ_PATH, cfg.sequence_length)
			test_windows = _load_windows_npz(TEST_WINDOWS_NPZ_PATH, cfg.sequence_length)
			score_windows = _load_windows_npz(SCORE_WINDOWS_NPZ_PATH, cfg.sequence_length)

			del train_df, test_df, score_df

		else:
			preprocessing = _run_preprocessing(train_df, test_df, score_df, cfg, fingerprint)
			account_vocab = preprocessing.account_vocab
			unit_vocab = preprocessing.unit_vocab
			scalar_feature_names = preprocessing.scalar_feature_names
			train_scalar_ref = preprocessing.train_scalar_ref
			test_scalar_ref = preprocessing.test_scalar_ref
			score_scalar_ref = preprocessing.score_scalar_ref
			train_account_ref = preprocessing.train_account_ref
			test_account_ref = preprocessing.test_account_ref
			score_account_ref = preprocessing.score_account_ref
			train_unit_ref = preprocessing.train_unit_ref
			test_unit_ref = preprocessing.test_unit_ref
			score_unit_ref = preprocessing.score_unit_ref
			train_windows = preprocessing.train_windows
			test_windows = preprocessing.test_windows
			score_windows = preprocessing.score_windows
			score_groups_total = preprocessing.score_groups_total
			score_groups_excluded = preprocessing.score_groups_excluded
			score_len = preprocessing.score_len
			global_avg = preprocessing.global_avg
			global_median = preprocessing.global_median
			step_results = preprocessing.step_results

			for step_idx, step_name in (
				(2, "validar colunas obrigatorias"),
				(3, "preparar chaves de referencia"),
				(4, "construir vocabularios"),
				(5, "montar matrizes escalares e indices"),
				(6, "construir janelas temporais"),
			):
				_log_step(step_idx, step_name, datetime.now(), step_results[step_idx])
				pbar.update(1)

		train_dataset = SlidingWindowDataset(train_scalar_ref, train_account_ref, train_unit_ref, train_windows)
		test_dataset = SlidingWindowDataset(test_scalar_ref, test_account_ref, test_unit_ref, test_windows)
		score_dataset = SlidingWindowDataset(score_scalar_ref, score_account_ref, score_unit_ref, score_windows)

		if train_windows.count == 0 or test_windows.count == 0:
			raise RuntimeError("Janelas insuficientes para treino/validacao. Verifique sequence_length e cardinalidade dos grupos.")

		step_start = datetime.now()
		model = TcnAutoencoder(
			scalar_dim=train_scalar_ref.feature_dim,
			account_vocab_size=len(account_vocab),
			unit_vocab_size=len(unit_vocab),
			sequence_length=cfg.sequence_length,
			bottleneck_channels=cfg.bottleneck_channels,
			bottleneck_time=cfg.bottleneck_time,
			kernel_size=cfg.kernel_size,
			dropout=cfg.dropout,
		).to(device)
		_log_step(
			7,
			"inicializar modelo",
			step_start,
			f"input_dim={model.input_dim}; torch_threads={thread_info['num_threads']}; torch_interop={thread_info['num_interop_threads']}",
		)
		pbar.update(1)

		step_start = datetime.now()
		train_history = _train_model(model, train_dataset, test_dataset, cfg, device, logger, total_steps, resume_from_checkpoint=resume_from_checkpoint)
		_log_step(
			8,
			"treinar autoencoder temporal",
			step_start,
			(
				f"epochs_ran={train_history['epochs_ran']}; "
				f"best_epoch={train_history['best_epoch']}; "
				f"best_val_loss={train_history['best_val_loss']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		val_errors = _compute_reconstruction_errors(model, test_dataset, cfg.score_batch_size, cfg.train_num_workers, device, "Erro validacao")
		threshold = _calibrate_threshold(val_errors, cfg.anomaly_significance_level)
		_log_step(9, "calibrar threshold", step_start, f"threshold={threshold:.6f}")
		pbar.update(1)

		step_start = datetime.now()
		result_df, row_error, row_anomaly_mask, anomaly_count = _run_scoring(
			model,
			score_dataset,
			score_windows,
			cfg,
			score_len,
			global_avg,
			global_median,
			threshold=threshold,
			device=device,
			drift_logger=drift_logger,
		)
		score_errors = row_error[score_windows.endpoint_row_idx]
		all_stats = _compute_degree_stats(score_errors)
		_log_step(
			10,
			"aplicar score no painel",
			step_start,
			(
				f"atipicos={anomaly_count}; "
				f"threshold_degree={threshold:.6f}; "
				f"p50={all_stats['p50']:.6f}; p90={all_stats['p90']:.6f}; "
				f"p95={all_stats['p95']:.6f}; p99={all_stats['p99']:.6f}; max={all_stats['max']:.6f}"
			),
		)
		pbar.update(1)

		step_start = datetime.now()
		_log_step(11, "enriquecer referencias iqr", step_start, f"registros_saida={len(result_df)}")
		pbar.update(1)

		step_start = datetime.now()
		shap_feature_names = list(scalar_feature_names)
		result_df = _run_shap(
			model,
			train_dataset,
			score_dataset,
			train_windows,
			score_windows,
			row_anomaly_mask,
			shap_feature_names,
			cfg,
			device,
			result_df,
		)
		_log_step(12, "gerar explicabilidade shap", step_start, f"features_shap={len(shap_feature_names)}; atipicos={anomaly_count}")
		pbar.update(1)

		step_start = datetime.now()
		ordered_columns = OUTPUT_BASE_COLUMNS + ["shap_peak_timestep", "shap_peak_contribution"] + [f"shap_{name}" for name in shap_feature_names]
		result_df = result_df.loc[:, [col for col in ordered_columns if col in result_df.columns]].copy()
		_save_embedding_dict(
			DICT_ACCOUNT_TCN_AUTOENCODER_PATH,
			"destino",
			account_vocab,
			model.account_embedding.weight.detach().cpu().numpy(),
		)
		_save_embedding_dict(
			DICT_UNIT_TCN_AUTOENCODER_PATH,
			"area_depto",
			unit_vocab,
			model.unit_embedding.weight.detach().cpu().numpy(),
		)
		_persist_model(model, shap_feature_names, threshold, cfg, train_history)
		_save_outputs(result_df)
		_log_step(13, "persistir artefatos e saidas", step_start, f"parquet_registros={len(result_df)}")
		pbar.update(1)

	logger.info("CSV salvo: %s", TCN_AUTOENCODER_OUTPUT_CSV_PATH)
	logger.info("Parquet salvo: %s", TCN_AUTOENCODER_OUTPUT_PARQUET_PATH)
	logger.info("Modelo salvo: %s", TCN_AUTOENCODER_MODEL_PATH)
	logger.info("Metadados salvos: %s", TCN_AUTOENCODER_META_PATH)
	logger.info("Total de registros atipicos: %d", len(result_df))
	print(f"CSV salvo: {TCN_AUTOENCODER_OUTPUT_CSV_PATH}")
	print(f"Parquet salvo: {TCN_AUTOENCODER_OUTPUT_PARQUET_PATH}")
	print(f"Modelo salvo: {TCN_AUTOENCODER_MODEL_PATH}")
	print(f"Metadados salvos: {TCN_AUTOENCODER_META_PATH}")
	print(f"Total de registros atipicos: {len(result_df):,}")


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	"""Verifica a existência dos arquivos de painel e dicionário IQR e retorna os DataFrames de treino, teste e score."""
	for path in [PANEL_TRAIN_PATH, PANEL_TEST_PATH, PANEL_SCORE_PATH, DICT_IQR_PATH]:
		if not path.exists():
			raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
	return _read_panel(PANEL_TRAIN_PATH), _read_panel(PANEL_TEST_PATH), _read_panel(PANEL_SCORE_PATH)


def _read_panel(path: Path) -> pd.DataFrame:
	"""Lê um arquivo Parquet de painel selecionando apenas as colunas presentes em ``LOAD_COLUMNS``."""
	available_columns = set(pq.ParquetFile(path).schema_arrow.names)
	selected_columns = [column for column in LOAD_COLUMNS if column in available_columns]
	return pd.read_parquet(path, columns=selected_columns)


def _validate_required_columns(df: pd.DataFrame, label: str) -> None:
	"""Verifica se todas as colunas obrigatórias estão presentes no DataFrame; levanta ``KeyError`` com diagnóstico em caso de colunas ausentes."""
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


def _normalize_series(series: pd.Series, fill_auto: bool) -> pd.Series:
	"""Normaliza uma serie categorial, preenchendo nulos e vazios com tokens padrao."""
	token = AUTO_TOKEN if fill_auto else OOV_TOKEN
	null_mask = series.isna()
	normalized = series.astype(str).str.strip()
	empty_mask = normalized == ""
	return pd.Series(
		np.where(null_mask | empty_mask, token, normalized),
		index=series.index,
		dtype=str,
	)


def _build_vocabs_from_train(train_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
	"""Constrói vocabulários inteiros para contas e unidades a partir do painel de treino; o índice 0 é reservado para OOV_TOKEN."""
	account_tokens = _normalize_series(train_df["destino"], fill_auto=False)
	unit_tokens = _normalize_series(train_df["area_depto"], fill_auto=True)

	account_unique = sorted(set(account_tokens.tolist()))
	unit_unique = sorted(set(unit_tokens.tolist()) | {AUTO_TOKEN})

	account_vocab = {OOV_TOKEN: 0}
	for idx, token in enumerate(account_unique, start=1):
		if token != OOV_TOKEN:
			account_vocab[token] = idx

	unit_vocab = {OOV_TOKEN: 0}
	for idx, token in enumerate(unit_unique, start=1):
		if token != OOV_TOKEN:
			unit_vocab[token] = idx

	return account_vocab, unit_vocab


def _map_category_to_index(series: pd.Series, vocab: dict[str, int], fill_auto: bool) -> np.ndarray:
	"""Mapeia uma Series de categorias para índices inteiros usando o vocabulário fornecido; tokens desconhecidos recebem o índice de OOV_TOKEN."""
	normalized = _normalize_series(series, fill_auto=fill_auto)
	oov = vocab[OOV_TOKEN]
	# pandas .map(dict) faz busca vetorizada; fillna cobre tokens fora do vocabulário.
	mapped = normalized.map(vocab).fillna(oov)
	return mapped.to_numpy(dtype=np.int64, copy=False)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
	"""Adiciona colunas auxiliares de referência ao DataFrame (destino, area_depto normalizada e mont_mi)."""
	df = df.copy()
	df["destino"] = df["destino"].astype(str)
	df["area_depto"] = _normalize_series(df["area_depto"], fill_auto=True)
	base_col = "mont_mi" if "mont_mi" in df.columns else "mont_mi_w"
	if base_col not in df.columns:
		raise KeyError("Coluna obrigatoria ausente para inferencia monetaria: mont_mi ou mont_mi_w")
	df["mont_mi"] = pd.to_numeric(df[base_col], errors="coerce")
	return df


def _resolve_temporal_strategy(cfg: Any) -> str:
	"""Resolve temporal strategy."""
	raw = str(getattr(cfg, "temporal_strategy", "lancamento")).strip().lower()
	allowed = {"lancamento", "dia_agregado", "dia_set"}
	if raw not in allowed:
		raise ValueError(f"temporal_strategy invalida: {raw}. Opcoes validas: {sorted(allowed)}")
	return raw


def _resolve_set_pooling(cfg: Any) -> str:
	"""Resolve set pooling."""
	raw = str(getattr(cfg, "set_pooling", "mean")).strip().lower()
	allowed = {"mean", "attention"}
	if raw not in allowed:
		raise ValueError(f"set_pooling invalido: {raw}. Opcoes validas: {sorted(allowed)}")
	return raw


def _prepare_temporal_panel_for_tcn(df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
	"""Prepara o painel temporal conforme a estrategia configurada para o TCN."""
	strategy = _resolve_temporal_strategy(cfg)
	if strategy == "lancamento":
		return df.copy()
	if strategy == "dia_agregado":
		return _aggregate_daily_panel(df)
	pooling = _resolve_set_pooling(cfg)
	return _set_pool_daily_panel(df, pooling)


def _aggregate_daily_panel(df: pd.DataFrame) -> pd.DataFrame:
	"""Agrega lançamentos por dia com features estatísticas diárias invariantes a permutação."""
	work = df.copy()
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["dia"] = work["data_lancto"].dt.floor("D")
	group_cols = ["emp", "destino", "area_depto", "dia"]

	agg = (
		work.groupby(group_cols, dropna=False, observed=False)
		.agg(
			id=("id", "first"),
			no_doc=("no_doc", "first"),
			tipo_doc=("tipo_doc", "first"),
			data_lancto=("data_lancto", "max"),
			dia_soma_mont_mi=("mont_mi", "sum"),
			dia_contagem_lanc=("mont_mi", "size"),
			dia_max_mont_mi=("mont_mi", "max"),
			dia_min_mont_mi=("mont_mi", "min"),
			dia_std_mont_mi=("mont_mi", "std"),
			dia_media_tipo_doc_hot=("tipo_doc_hot", "mean"),
			dia_media_log1p_var_median_3m=("log1p_var_median_3m", "mean"),
		)
		.reset_index()
	)

	agg["mont_mi"] = pd.to_numeric(agg["dia_soma_mont_mi"], errors="coerce").fillna(0.0)
	agg["dia_std_mont_mi"] = pd.to_numeric(agg["dia_std_mont_mi"], errors="coerce").fillna(0.0)
	agg["dia_contagem_lanc"] = pd.to_numeric(agg["dia_contagem_lanc"], errors="coerce").fillna(0.0)
	return agg


def _set_pool_daily_panel(df: pd.DataFrame, pooling: str) -> pd.DataFrame:
	"""Aplica pooling set-based por dia para eliminar dependência de ordenação intra-dia."""
	work = df.copy()
	work["data_lancto"] = pd.to_datetime(work["data_lancto"], errors="coerce")
	work["dia"] = work["data_lancto"].dt.floor("D")
	group_cols = ["emp", "destino", "area_depto", "dia"]
	mont_col = "mont_mi_z" if "mont_mi_z" in work.columns else "mont_mi_wz"
	work[mont_col] = pd.to_numeric(work[mont_col], errors="coerce").fillna(0.0)
	work["tipo_doc_hot"] = pd.to_numeric(work["tipo_doc_hot"], errors="coerce").fillna(0.0)
	work["sin_data"] = pd.to_numeric(work["sin_data"], errors="coerce").fillna(0.0)
	work["cos_data"] = pd.to_numeric(work["cos_data"], errors="coerce").fillna(0.0)
	work["dias_ultimo"] = pd.to_numeric(work["dias_ultimo"], errors="coerce").fillna(-1.0)
	work["e_primeiro"] = pd.to_numeric(work["e_primeiro"], errors="coerce").fillna(0.0)
	work["log1p_var_median_3m"] = pd.to_numeric(work["log1p_var_median_3m"], errors="coerce").fillna(0.0)
	work["mont_mi"] = pd.to_numeric(work["mont_mi"], errors="coerce").fillna(0.0)
	identity_aggs: dict[str, tuple[str, str]] = {
		"id": ("id", "first"),
		"no_doc": ("no_doc", "first"),
		"tipo_doc": ("tipo_doc", "first"),
		"data_lancto": ("data_lancto", "max"),
		"mont_mi": ("mont_mi", "sum"),
	}
	feature_aggs: dict[str, tuple[str, str]] = {
		"set_mont_mi_z": (mont_col, "mean"),
		"set_tipo_doc_hot": ("tipo_doc_hot", "mean"),
		"set_sin_data": ("sin_data", "mean"),
		"set_cos_data": ("cos_data", "mean"),
		"set_dias_ultimo": ("dias_ultimo", "mean"),
		"set_e_primeiro": ("e_primeiro", "mean"),
		"set_log1p_var_median_3m": ("log1p_var_median_3m", "mean"),
	}

	if pooling == "mean":
		agg = (
			work.groupby(group_cols, dropna=False, observed=False, sort=False)
			.agg(**identity_aggs, **feature_aggs)
			.reset_index()
		)
		for col in SET_POOL_FEATURES:
			agg[col] = pd.to_numeric(agg[col], errors="coerce").fillna(0.0)
		agg["mont_mi"] = pd.to_numeric(agg["mont_mi"], errors="coerce").fillna(0.0)
		return agg

	rows: list[dict[str, Any]] = []
	# O pooling por atencao permanece em loop por grupo porque os pesos dependem
	# da matriz completa de features de cada conjunto diario.
	for _, grp in work.groupby(group_cols, dropna=False, observed=False, sort=False):
		base = {
			"id": str(grp["id"].iloc[0]),
			"emp": str(grp["emp"].iloc[0]),
			"no_doc": str(grp["no_doc"].iloc[0]),
			"tipo_doc": str(grp["tipo_doc"].iloc[0]),
			"destino": str(grp["destino"].iloc[0]),
			"area_depto": str(grp["area_depto"].iloc[0]),
			"data_lancto": pd.to_datetime(grp["data_lancto"], errors="coerce").max(),
			"mont_mi": float(pd.to_numeric(grp["mont_mi"], errors="coerce").sum()),
		}
		feature_matrix = np.column_stack(
			[
				_to_float32_feature(grp[mont_col], fill_value=0.0),
				_to_float32_feature(grp["tipo_doc_hot"], fill_value=0.0),
				_to_float32_feature(grp["sin_data"], fill_value=0.0),
				_to_float32_feature(grp["cos_data"], fill_value=0.0),
				_to_float32_feature(grp["dias_ultimo"], fill_value=-1.0),
				_to_float32_feature(grp["e_primeiro"], fill_value=0.0),
				_to_float32_feature(grp["log1p_var_median_3m"], fill_value=0.0),
			]
		).astype(np.float32, copy=False)
		if feature_matrix.shape[0] == 1 or pooling == "mean":
			pooled = feature_matrix.mean(axis=0)
		else:
			norm = np.linalg.norm(feature_matrix, axis=1).astype(np.float64, copy=False)
			norm = norm - float(norm.max())
			weights = np.exp(norm)
			weights = weights / float(weights.sum()) if float(weights.sum()) > 0.0 else np.full_like(weights, 1.0 / len(weights))
			pooled = np.average(feature_matrix, axis=0, weights=weights)
		for idx, col in enumerate(SET_POOL_FEATURES):
			base[col] = float(pooled[idx])
		rows.append(base)

	return pd.DataFrame(rows)


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
	"""Converte uma Series para array float32, substituindo NaN e valores infinitos pelo ``fill_value`` informado."""
	values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
	values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
	return values.astype(np.float32, copy=False)


def _prepare_scalar_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	"""Monta a matriz de features escalares (N × F) em float32, com clipping e tratamento de NaN; retorna a matriz e os nomes das features."""
	if all(col in df.columns for col in DAILY_AGG_FEATURES):
		feature_names = list(DAILY_AGG_FEATURES)
		fill_values = {
			"dia_soma_mont_mi": 0.0,
			"dia_contagem_lanc": 0.0,
			"dia_max_mont_mi": 0.0,
			"dia_min_mont_mi": 0.0,
			"dia_std_mont_mi": 0.0,
			"dia_media_tipo_doc_hot": 0.0,
			"dia_media_log1p_var_median_3m": 0.0,
		}
		matrix = np.column_stack([_to_float32_feature(df[col], fill_value=fill_values[col]) for col in feature_names]).astype(np.float32, copy=False)
	elif all(col in df.columns for col in SET_POOL_FEATURES):
		feature_names = list(SET_POOL_FEATURES)
		fill_values = {
			"set_mont_mi_z": 0.0,
			"set_tipo_doc_hot": 0.0,
			"set_sin_data": 0.0,
			"set_cos_data": 0.0,
			"set_dias_ultimo": -1.0,
			"set_e_primeiro": 0.0,
			"set_log1p_var_median_3m": 0.0,
		}
		matrix = np.column_stack([_to_float32_feature(df[col], fill_value=fill_values[col]) for col in feature_names]).astype(np.float32, copy=False)
	else:
		feature_names = list(SCALAR_FEATURES)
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
	return matrix, feature_names


def _build_sliding_windows(df: pd.DataFrame, sequence_length: int) -> SlidingWindowSpec:
	"""Constrói a especificação de janelas deslizantes sobre o DataFrame ordenado por grupo e data; usa Polars internamente para eficiência."""
	import polars as pl  # importação tardia: polars só é necessário aqui
	if len(df) == 0:
		return SlidingWindowSpec(
			sorted_row_idx=np.empty((0,), dtype=np.int64),
			endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
			endpoint_row_idx=np.empty((0,), dtype=np.int64),
			sequence_length=int(sequence_length),
		)

	work = pl.DataFrame(
		{
			"emp": df["emp"].astype(str).tolist(),
			"destino": df["destino"].astype(str).tolist(),
			"area_depto": df["area_depto"].astype(str).tolist(),
			"data_lancto": pd.to_datetime(df["data_lancto"], errors="coerce").tolist(),
			"id": df["id"].astype(str).tolist(),
			"_row_idx": np.arange(len(df), dtype=np.int64),
		}
	)

	work = work.sort(GROUP_COLUMNS + ["data_lancto", "id"]).with_row_index("_sorted_pos")
	work = work.with_columns(pl.int_range(0, pl.len()).over(GROUP_COLUMNS).alias("_pos_in_group"))

	endpoints = work.filter(pl.col("_pos_in_group") >= (sequence_length - 1)).select(["_sorted_pos", "_row_idx"])
	if endpoints.height == 0:
		return SlidingWindowSpec(
			sorted_row_idx=work["_row_idx"].to_numpy().astype(np.int64, copy=False),
			endpoint_sorted_pos=np.empty((0,), dtype=np.int64),
			endpoint_row_idx=np.empty((0,), dtype=np.int64),
			sequence_length=int(sequence_length),
		)

	sorted_row_idx = work["_row_idx"].to_numpy().astype(np.int64, copy=False)
	endpoint_sorted_pos = endpoints["_sorted_pos"].to_numpy().astype(np.int64, copy=False)
	endpoint_row_idx = endpoints["_row_idx"].to_numpy().astype(np.int64, copy=False)

	return SlidingWindowSpec(
		sorted_row_idx=sorted_row_idx,
		endpoint_sorted_pos=endpoint_sorted_pos,
		endpoint_row_idx=endpoint_row_idx,
		sequence_length=int(sequence_length),
	)


def _train_model(
	model: TcnAutoencoder,
	train_dataset: SlidingWindowDataset,
	val_dataset: SlidingWindowDataset,
	cfg: Any,
	device: torch.device,
	logger: Any,
	total_steps: int,
	*,
	resume_from_checkpoint: bool = True,
) -> dict[str, Any]:
	"""Treina modelo."""
	def _capture_rng_state() -> dict[str, Any]:
		return {
			"python_random_state": _jsonify_rng_state(random.getstate()),
			"numpy_random_state": _jsonify_rng_state(np.random.get_state()),
			"torch_random_state": torch.get_rng_state().tolist(),
			"torch_cuda_random_state_all": [state.tolist() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
		}

	def _restore_rng_state(rng_state: dict[str, Any] | None) -> None:
		if not rng_state:
			return
		python_state = _dejsonify_rng_state(rng_state.get("python_random_state"))
		numpy_state = _dejsonify_rng_state(rng_state.get("numpy_random_state"))
		torch_state = rng_state.get("torch_random_state")
		torch_cuda_state_all = rng_state.get("torch_cuda_random_state_all")
		if python_state is not None:
			random.setstate(python_state)
		if numpy_state is not None:
			np.random.set_state(numpy_state)
		if torch_state is not None:
			torch.set_rng_state(torch.tensor(torch_state, dtype=torch.uint8))
		if torch_cuda_state_all is not None and torch.cuda.is_available():
			torch.cuda.set_rng_state_all([torch.tensor(state, dtype=torch.uint8) for state in torch_cuda_state_all])

	def _save_checkpoint(
		epoch_idx: int,
		best_val_loss: float,
		best_epoch_idx: int,
		patience: int,
		history_state: list[dict[str, float]],
		best_model_state: dict[str, torch.Tensor] | None,
	) -> None:
		checkpoint_payload = {
			"model_state_dict": model.state_dict(),
			"optimizer_state_dict": optimizer.state_dict(),
			"scheduler_state_dict": scheduler.state_dict(),
			"best_state_dict": best_model_state,
		}
		checkpoint_meta = {
			"created_at": datetime.now().isoformat(timespec="seconds"),
			"checkpoint_version": 1,
			"epoch": int(epoch_idx),
			"epochs_target": int(cfg.epochs),
			"best_val_loss": float(best_val_loss),
			"best_epoch": int(best_epoch_idx),
			"patience_counter": int(patience),
			"history": history_state,
			"config": asdict(cfg),
			"device": str(device),
			"train_windows": int(len(train_dataset)),
			"val_windows": int(len(val_dataset)),
			"last_lr": float(optimizer.param_groups[0]["lr"]),
			"rng_state": _capture_rng_state(),
		}
		CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
		temp_checkpoint_path = CHECKPOINT_PATH.with_suffix(CHECKPOINT_PATH.suffix + ".tmp")
		temp_checkpoint_meta_path = CHECKPOINT_META_PATH.with_suffix(CHECKPOINT_META_PATH.suffix + ".tmp")
		checkpoint_backup_path = CHECKPOINT_PATH.with_suffix(CHECKPOINT_PATH.suffix + ".bak")
		checkpoint_meta_backup_path = CHECKPOINT_META_PATH.with_suffix(CHECKPOINT_META_PATH.suffix + ".bak")
		torch.save(checkpoint_payload, temp_checkpoint_path)
		with open(temp_checkpoint_meta_path, "w", encoding="utf-8") as fp:
			json.dump(checkpoint_meta, fp, ensure_ascii=False)
		last_exc: PermissionError | None = None
		for attempt in range(5):
			had_checkpoint_backup = False
			had_checkpoint_meta_backup = False
			pt_replaced = False
			meta_replaced = False
			try:
				if checkpoint_backup_path.exists():
					checkpoint_backup_path.unlink()
				if checkpoint_meta_backup_path.exists():
					checkpoint_meta_backup_path.unlink()

				if CHECKPOINT_PATH.exists():
					os.replace(CHECKPOINT_PATH, checkpoint_backup_path)
					had_checkpoint_backup = True
				if CHECKPOINT_META_PATH.exists():
					os.replace(CHECKPOINT_META_PATH, checkpoint_meta_backup_path)
					had_checkpoint_meta_backup = True

				# Mantem o checkpoint anterior valido caso o primeiro replace falhe.
				os.replace(temp_checkpoint_meta_path, CHECKPOINT_META_PATH)
				meta_replaced = True
				os.replace(temp_checkpoint_path, CHECKPOINT_PATH)
				pt_replaced = True

				if checkpoint_backup_path.exists():
					checkpoint_backup_path.unlink()
				if checkpoint_meta_backup_path.exists():
					checkpoint_meta_backup_path.unlink()
				last_exc = None
				break
			except PermissionError as exc:
				last_exc = exc
				# Verificacao explicita de falha parcial: se o .pt novo entrou e o .meta nao,
				# devolve o .pt para temporario antes de restaurar o checkpoint anterior.
				if pt_replaced and not meta_replaced and CHECKPOINT_PATH.exists() and not temp_checkpoint_path.exists():
					try:
						os.replace(CHECKPOINT_PATH, temp_checkpoint_path)
					except OSError as rollback_exc:
						logger.warning("Falha ao reverter .pt no rollback do checkpoint: %s", rollback_exc)

				if meta_replaced and not pt_replaced and CHECKPOINT_META_PATH.exists() and not temp_checkpoint_meta_path.exists():
					try:
						os.replace(CHECKPOINT_META_PATH, temp_checkpoint_meta_path)
					except OSError as rollback_exc:
						logger.warning("Falha ao reverter .meta no rollback do checkpoint: %s", rollback_exc)

				if had_checkpoint_backup and checkpoint_backup_path.exists() and not CHECKPOINT_PATH.exists():
					try:
						os.replace(checkpoint_backup_path, CHECKPOINT_PATH)
					except OSError as rollback_exc:
						logger.warning("Falha ao restaurar backup do checkpoint .pt: %s", rollback_exc)
				if had_checkpoint_meta_backup and checkpoint_meta_backup_path.exists() and not CHECKPOINT_META_PATH.exists():
					try:
						os.replace(checkpoint_meta_backup_path, CHECKPOINT_META_PATH)
					except OSError as rollback_exc:
						logger.warning("Falha ao restaurar backup do checkpoint .meta: %s", rollback_exc)

				logger.debug("PermissionError ao salvar checkpoint (tentativa %d/5): %s", attempt + 1, exc)
				time.sleep(0.2 * float(attempt + 1))
		if last_exc is not None:
			logger.error("Falha ao salvar checkpoint apos 5 tentativas: %s", last_exc)
			raise last_exc

	optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
	scheduler = ReduceLROnPlateau(
		optimizer,
		mode="min",
		factor=float(cfg.scheduler_factor),
		patience=int(cfg.scheduler_patience),
	)
	criterion = nn.MSELoss(reduction="mean")
	use_pin_memory = device.type != "cpu"
	use_persistent_workers = cfg.train_num_workers > 0

	train_loader = DataLoader(
		train_dataset,
		batch_size=cfg.batch_size,
		shuffle=True,
		num_workers=cfg.train_num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=train_dataset.collate_endpoints,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=cfg.batch_size,
		shuffle=False,
		num_workers=cfg.train_num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=val_dataset.collate_endpoints,
	)

	best_val = float("inf")
	best_epoch = 0
	best_state: dict[str, torch.Tensor] | None = None
	patience_counter = 0
	history: list[dict[str, float]] = []
	start_epoch = 0

	if resume_from_checkpoint and CHECKPOINT_PATH.exists():
		try:
			with open(CHECKPOINT_META_PATH, encoding="utf-8") as fp:
				checkpoint_meta: dict[str, Any] = json.load(fp)
			checkpoint_state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
			model_state_dict = checkpoint_state.get("model_state_dict")
			optimizer_state_dict = checkpoint_state.get("optimizer_state_dict")
			scheduler_state_dict = checkpoint_state.get("scheduler_state_dict")
			if model_state_dict is not None and optimizer_state_dict is not None:
				model.load_state_dict(model_state_dict)
				optimizer.load_state_dict(optimizer_state_dict)
				if scheduler_state_dict is not None:
					scheduler.load_state_dict(scheduler_state_dict)
				last_epoch = int(checkpoint_meta.get("epoch", -1))
				start_epoch = max(0, last_epoch + 1)
				best_val = float(checkpoint_meta.get("best_val_loss", float("inf")))
				best_epoch = int(checkpoint_meta.get("best_epoch", 0))
				best_state = checkpoint_state.get("best_state_dict")
				patience_counter = int(checkpoint_meta.get("patience_counter", 0))
				history = list(checkpoint_meta.get("history", []))
				_restore_rng_state(checkpoint_meta.get("rng_state"))
				if start_epoch < cfg.epochs:
					logger.info("Checkpoint carregado de %s. Retomando na epoca %d/%d.", CHECKPOINT_PATH, start_epoch + 1, cfg.epochs)
				else:
					logger.info("Checkpoint carregado de %s. Treino ja concluiu %d epocas alvo.", CHECKPOINT_PATH, start_epoch)
				_chkpt_resume_ts = datetime.now()
				_chkpt_train_loss = history[-1]["train_loss"] if history else float("nan")
				_chkpt_val_loss = history[-1]["val_loss"] if history else float("nan")
				_chkpt_lr = optimizer.param_groups[0]["lr"]
				log_execution_event(
					logger,
					executed_file=__file__,
					process_step=f"8/{total_steps} - retomada de checkpoint",
					start_time=_chkpt_resume_ts,
					end_time=_chkpt_resume_ts + timedelta(seconds=1),
					result=(
						f"retomando treinamento com base na epoch {last_epoch}; "
						f"train_loss={_chkpt_train_loss:.6f}; "
						f"val_loss={_chkpt_val_loss:.6f}; "
						f"lr={_chkpt_lr:.2e}"
					),
				)
		except (KeyError, RuntimeError) as exc:
			logger.warning("Checkpoint incompativel em %s: %s. Iniciando treino do zero.", CHECKPOINT_PATH, exc)
			start_epoch = 0
			best_val = float("inf")
			best_epoch = 0
			best_state = None
			patience_counter = 0
			history = []
		except OSError as exc:
			logger.warning("Falha de arquivo ao carregar checkpoint %s: %s. Iniciando treino do zero.", CHECKPOINT_PATH, exc)
			start_epoch = 0
			best_val = float("inf")
			best_epoch = 0
			best_state = None
			patience_counter = 0
			history = []
		except Exception as exc:
			logger.error("Erro inesperado ao carregar checkpoint %s: %s", CHECKPOINT_PATH, exc, exc_info=True)
			raise

	epoch_bar = tqdm(range(start_epoch, cfg.epochs), desc="Treinando TCN autoencoder", unit="epoca")
	for epoch in epoch_bar:
		epoch_start = datetime.now()

		model.train()
		train_loss_acc = 0.0
		train_samples = 0
		for x_batch in tqdm(
			train_loader,
			desc=f"Epoch {epoch + 1} treino",
			unit="batch",
			leave=False,
			disable=not cfg.batch_progress,
		):
			scalar_batch, account_batch, unit_batch = x_batch
			scalar_batch = scalar_batch.to(device, non_blocking=use_pin_memory)
			account_batch = account_batch.to(device, non_blocking=use_pin_memory)
			unit_batch = unit_batch.to(device, non_blocking=use_pin_memory)
			optimizer.zero_grad(set_to_none=True)
			recon, target = model(scalar_batch, account_batch, unit_batch)
			loss = criterion(recon, target)
			if not torch.isfinite(loss):
				continue
			loss.backward()
			if cfg.gradient_clip > 0:
				torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.gradient_clip))
			optimizer.step()
			train_loss_acc += float(loss.item()) * scalar_batch.size(0)
			train_samples += scalar_batch.size(0)
		train_loss = train_loss_acc / max(train_samples, 1)

		model.eval()
		val_loss_acc = 0.0
		val_samples = 0
		with torch.no_grad():
			for x_batch in tqdm(
				val_loader,
				desc=f"Epoch {epoch + 1} validacao",
				unit="batch",
				leave=False,
				disable=not cfg.batch_progress,
			):
				scalar_batch, account_batch, unit_batch = x_batch
				scalar_batch = scalar_batch.to(device, non_blocking=use_pin_memory)
				account_batch = account_batch.to(device, non_blocking=use_pin_memory)
				unit_batch = unit_batch.to(device, non_blocking=use_pin_memory)
				recon, target = model(scalar_batch, account_batch, unit_batch)
				loss = criterion(recon, target)
				if not torch.isfinite(loss):
					continue
				val_loss_acc += float(loss.item()) * scalar_batch.size(0)
				val_samples += scalar_batch.size(0)
		val_loss = val_loss_acc / max(val_samples, 1)
		scheduler.step(val_loss)

		current_lr = float(optimizer.param_groups[0]["lr"])
		epoch_bar.set_postfix_str(
			f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={current_lr:.2e}"
		)
		if cfg.log_epoch_metrics:
			logger.info(
				"Epoch %d/%d | train_loss=%.6f | val_loss=%.6f | lr=%.2e",
				epoch + 1, cfg.epochs, train_loss, val_loss, current_lr,
			)
		log_execution_event(
			logger,
			executed_file=__file__,
			process_step=f"8/{total_steps} - treinar autoencoder temporal - epoch {epoch + 1}/{cfg.epochs}",
			start_time=epoch_start,
			end_time=datetime.now(),
			result=f"epoch={epoch + 1}; train_loss={train_loss:.6f}; val_loss={val_loss:.6f}; lr={current_lr:.2e}",
		)

		history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

		if val_loss < best_val:
			best_val = val_loss
			best_epoch = epoch + 1
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			patience_counter = 0
		else:
			patience_counter += 1

		_save_checkpoint(
			epoch_idx=epoch,
			best_val_loss=best_val,
			best_epoch_idx=best_epoch,
			patience=patience_counter,
			history_state=history,
			best_model_state=best_state,
		)

		if patience_counter >= cfg.patience:
			break

	if best_state is not None:
		model.load_state_dict(best_state)

	if CHECKPOINT_PATH.exists():
		try:
			CHECKPOINT_PATH.unlink()
		except OSError as exc:
			logger.warning("Nao foi possivel remover checkpoint %s: %s", CHECKPOINT_PATH, exc)
	if CHECKPOINT_META_PATH.exists():
		try:
			CHECKPOINT_META_PATH.unlink()
		except OSError as exc:
			logger.warning("Nao foi possivel remover metadados de checkpoint %s: %s", CHECKPOINT_META_PATH, exc)

	return {
		"best_val_loss": float(best_val),
		"best_epoch": int(best_epoch),
		"epochs_ran": int(len(history)),
		"history": history,
	}


def _compute_reconstruction_errors(
	model: TcnAutoencoder,
	dataset: SlidingWindowDataset,
	batch_size: int,
	num_workers: int,
	device: torch.device,
	progress_desc: str,
) -> np.ndarray:
	"""Computa o erro de reconstrução MSE por janela para todo o dataset em modo de inferência; retorna array float32 de tamanho ``len(dataset)``."""
	if len(dataset) == 0:
		return np.empty((0,), dtype=np.float32)

	use_pin_memory = device.type != "cpu"
	use_persistent_workers = num_workers > 0
	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=use_pin_memory,
		persistent_workers=use_persistent_workers,
		collate_fn=dataset.collate_endpoints,
	)

	model.eval()
	errors = np.empty(len(dataset), dtype=np.float32)
	offset = 0
	with torch.no_grad():
		for scalar_x, account_x, unit_x in tqdm(loader, desc=progress_desc, unit="lote", leave=False):
			scalar_x = scalar_x.to(device, non_blocking=use_pin_memory)
			account_x = account_x.to(device, non_blocking=use_pin_memory)
			unit_x = unit_x.to(device, non_blocking=use_pin_memory)
			recon, target = model(scalar_x, account_x, unit_x)
			err = ((recon - target) ** 2).mean(dim=(1, 2))
			err_np = err.detach().cpu().numpy().astype(np.float32)
			batch_len = len(err_np)
			errors[offset : offset + batch_len] = err_np
			offset += batch_len
	return errors


def _calibrate_threshold(val_errors: np.ndarray, anomaly_significance_level: float) -> float:
	"""Determina o limiar de anomalia como o quantil ``1 - anomaly_significance_level`` dos erros de reconstrução do conjunto de validação."""
	if len(val_errors) == 0:
		return float("inf")
	q = 1.0 - float(anomaly_significance_level)
	q = min(max(q, 0.0), 1.0)
	return float(np.quantile(val_errors, q=q))


def _compute_degree_stats(values: np.ndarray) -> dict[str, float]:
	"""Calcula estatisticas descritivas dos scores de anomalia."""
	if values.size == 0:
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
	arr = np.asarray(values, dtype=np.float64)
	return {
		"count": float(arr.size),
		"mean": float(arr.mean()),
		"std": float(arr.std()),
		"p50": float(np.quantile(arr, 0.50)),
		"p90": float(np.quantile(arr, 0.90)),
		"p95": float(np.quantile(arr, 0.95)),
		"p99": float(np.quantile(arr, 0.99)),
		"max": float(arr.max()),
	}


def _compute_shap_values_temporal(
	model: TcnAutoencoder,
	background_np: np.ndarray,
	target_np: np.ndarray,
	batch_size: int,
	device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Executa a rotina compute shap values temporal da etapa."""
	import shap  # importação tardia: shap só é necessário aqui
	if len(target_np) == 0:
		return (
			np.empty((0, background_np.shape[2]), dtype=np.float32),
			np.empty((0,), dtype=np.int32),
			np.empty((0,), dtype=np.float32),
		)

	model.eval()
	wrapped = ReconstructionErrorTemporalModel(model).to(device)
	background_tensor = torch.from_numpy(background_np).to(device)
	gradient_explainer: Any = shap.GradientExplainer
	explainer = gradient_explainer(wrapped, background_tensor)

	chunks: list[np.ndarray] = []
	peak_timestep_chunks: list[np.ndarray] = []
	peak_contribution_chunks: list[np.ndarray] = []
	for start in tqdm(range(0, len(target_np), batch_size), desc="Calculando SHAP", unit="lote", leave=False):
		stop = min(start + batch_size, len(target_np))
		target_tensor = torch.from_numpy(target_np[start:stop]).to(device)
		shap_values = explainer.shap_values(target_tensor)
		arr = np.asarray(shap_values[0] if isinstance(shap_values, list) else shap_values, dtype=np.float32)

		if arr.ndim == 4 and arr.shape[-1] == 1:
			arr = arr[..., 0]
		if arr.ndim == 3:
			temporal_contrib = np.mean(np.abs(arr), axis=2)
			peak_idx = temporal_contrib.argmax(axis=1).astype(np.int32, copy=False)
			peak_val = temporal_contrib[np.arange(temporal_contrib.shape[0]), peak_idx].astype(np.float32, copy=False)
			agg = np.mean(np.abs(arr), axis=1)
		elif arr.ndim == 4:
			temporal_contrib = np.mean(np.abs(arr), axis=(2, 3))
			peak_idx = temporal_contrib.argmax(axis=1).astype(np.int32, copy=False)
			peak_val = temporal_contrib[np.arange(temporal_contrib.shape[0]), peak_idx].astype(np.float32, copy=False)
			agg = np.mean(np.abs(arr), axis=(1, 3))
		elif arr.ndim == 2:
			agg = np.abs(arr)
			peak_idx = np.zeros((arr.shape[0],), dtype=np.int32)
			peak_val = np.max(np.abs(arr), axis=1).astype(np.float32, copy=False)
		else:
			raise RuntimeError(f"Formato inesperado de SHAP: ndim={arr.ndim}, shape={arr.shape}")

		chunks.append(agg.astype(np.float32, copy=False))
		peak_timestep_chunks.append(peak_idx)
		peak_contribution_chunks.append(peak_val)

	return (
		np.concatenate(chunks, axis=0).astype(np.float32, copy=False),
		np.concatenate(peak_timestep_chunks, axis=0).astype(np.int32, copy=False),
		np.concatenate(peak_contribution_chunks, axis=0).astype(np.float32, copy=False),
	)


def _vector_key(vector: np.ndarray) -> str:
	"""Gera uma chave de string determinística para um vetor de embedding, usada para lookup inverso no dicionário de embeddings."""
	return hashlib.sha1(vector.astype(np.float32, copy=False).tobytes()).hexdigest()


def _save_embedding_dict(path: Path, field: str, vocab: dict[str, int], embedding_weights: np.ndarray) -> None:
	"""Serializa o vocabulário e os pesos do embedding (incluindo mapeamentos bidirecional e por vetor) em um arquivo JSON."""
	index_to_category = {int(idx): category for category, idx in vocab.items()}
	category_to_vector: dict[str, list[float]] = {}
	vector_to_category: dict[str, str] = {}

	for idx, vector in enumerate(embedding_weights):
		category = index_to_category.get(idx, OOV_TOKEN)
		vector_list = [float(x) for x in vector.tolist()]
		category_to_vector[category] = vector_list
		vector_to_category[_vector_key(vector)] = category

	payload = {
		"meta": {
			"field": field,
			"embedding_dim": int(embedding_weights.shape[1]),
			"total_categories": int(len(vocab)),
			"oov_token": OOV_TOKEN,
			"auto_token": AUTO_TOKEN,
			"created_at": datetime.now().isoformat(timespec="seconds"),
		},
		"category_to_index": vocab,
		"index_to_category": {str(idx): category for category, idx in vocab.items()},
		"category_to_vector": category_to_vector,
		"vector_to_category": vector_to_category,
	}

	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as fp:
		json.dump(payload, fp, ensure_ascii=True, indent=2)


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
	return dict_pair_df


def _enrich_with_reference_stats(
	result_df: pd.DataFrame,
	dict_pair_df: pd.DataFrame,
	global_avg: float,
	global_median: float,
) -> pd.DataFrame:
	"""Enriquece o DataFrame de resultados com estatísticas de referência IQR (avg e median), com fallback par → global."""
	assert not dict_pair_df.duplicated(subset=["destino", "area_depto"]).any(), "Duplicatas em dict_iqr nivel par"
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


def _build_global_reference_stats(train_df: pd.DataFrame) -> tuple[float, float]:
	"""Calcula media e mediana globais para fallback de referencias monetarias."""
	base_col = "mont_mi_w" if "mont_mi_w" in train_df.columns else "mont_mi"
	series = pd.to_numeric(train_df[base_col], errors="coerce").dropna()
	if series.empty:
		return 0.0, 0.0
	return float(series.mean()), float(series.median())


def _persist_model(
	model: TcnAutoencoder,
	feature_names: list[str],
	threshold: float,
	cfg: Any,
	train_history: dict[str, Any],
) -> None:
	"""Persiste o modelo treinado e os metadados de execucao."""
	MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

	torch.save({"state_dict": model.state_dict()}, TCN_AUTOENCODER_MODEL_PATH)

	meta = {
		"model_type": "TcnAutoencoder",
		"created_at": datetime.now().isoformat(timespec="seconds"),
		"input_files": {
			"train": str(PANEL_TRAIN_PATH),
			"test": str(PANEL_TEST_PATH),
			"score": str(PANEL_SCORE_PATH),
			"dict_iqr": str(DICT_IQR_PATH),
			"tcn_scaler": str(TCN_SCALER_PATH),
			"dict_account": str(DICT_ACCOUNT_TCN_AUTOENCODER_PATH),
			"dict_unit": str(DICT_UNIT_TCN_AUTOENCODER_PATH),
		},
		"output_files": {
			"model": str(TCN_AUTOENCODER_MODEL_PATH),
			"meta": str(TCN_AUTOENCODER_META_PATH),
			"csv": str(TCN_AUTOENCODER_OUTPUT_CSV_PATH),
			"parquet": str(TCN_AUTOENCODER_OUTPUT_PARQUET_PATH),
		},
		"config": asdict(cfg),
		"scalar_dim": int(model.scalar_dim),
		"embedding_dim": int(model.embedding_dim),
		"input_dim": int(model.input_dim),
		"output_dim": int(model.output_dim),
		"sequence_length": int(model.sequence_length),
		"bottleneck_channels": int(model.bottleneck_channels),
		"bottleneck_time": int(model.bottleneck_time),
		"feature_names": feature_names,
		"threshold": float(threshold),
		"threshold_source": "quantil de reconstruction error em painel_test",
		"train": train_history,
	}

	with open(TCN_AUTOENCODER_META_PATH, "w", encoding="utf-8") as fp:
		json.dump(meta, fp, ensure_ascii=True, indent=2)


def _save_outputs(df: pd.DataFrame) -> None:
	"""Salva os resultados finais em parquet e csv."""
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	table = pa.Table.from_pandas(df, preserve_index=False)
	pq.write_table(table, TCN_AUTOENCODER_OUTPUT_PARQUET_PATH, compression="snappy")

	csv_df = df.copy()
	if "data_lancto" in csv_df.columns:
		csv_df["data_lancto"] = pd.to_datetime(csv_df["data_lancto"], errors="coerce")

	fixed_format_columns = {
		"mont_mi",
		"avg",
		"median",
		"atipico_degree",
	}
	shap_columns = [col for col in csv_df.columns if col.lower().startswith("shap")]
	columns_to_format = [
		col for col in csv_df.columns if col in fixed_format_columns or col in shap_columns
	]

	for col in columns_to_format:
		csv_df[col] = _format_brl_series(csv_df[col])

	csv_df.to_csv(
		TCN_AUTOENCODER_OUTPUT_CSV_PATH,
		sep=";",
		encoding="utf-8",
		index=False,
		date_format="%d/%m/%Y",
	)


def _seed_everything(seed: int) -> None:
	"""Configura o estado de aleatoriedade de todas as bibliotecas utilizadas (Python, NumPy legado, NumPy default_rng, PyTorch) com a semente fornecida."""
	global _RNG
	_RNG = np.random.default_rng(seed)
	random.seed(seed)
	np.random.seed(seed)   # gerador legado — mantido por compatibilidade com bibliotecas
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


# Instância de RNG no nível de módulo; reconfigurada por _seed_everything antes de qualquer amostragem.
_RNG: np.random.Generator = np.random.default_rng()


if __name__ == "__main__":
	main()


