from __future__ import annotations

import getpass
import json
import socket
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from config import (
    AUTO_TOKEN,
    FEATURE_ABS_CLIP,
    IK_ANALYZE_EMBEDDING_SCALAR_FEATURES,
    IK_TRAIN_EMBEDDING_CUMVAR_MIN,
    IK_TRAIN_EMBEDDING_KNN_QUALITY_NEIGHBORS,
    IK_TRAIN_EMBEDDING_KNN_QUALITY_SAMPLE,
    IK_TRAIN_EMBEDDING_OVERLAP_MIN,
    EMBEDDING_DIM_IK,
    IK_MIN_LANCAMENTOS,
    IK_N_ESTIMATORS,
    IK_PSI,
    IK_RANDOM_STATE,
    OOV_CUT_AREA_DEPTO,
    OOV_TOKEN,
)
from helpers import get_general_logger, log_execution_event
from paths import (
    DICT_DESTINO_IK_PATH   as IK_DESTINO_DICT_PATH,
    DICT_AREA_DEPTO_IK_PATH as IK_AREA_DEPTO_DICT_PATH,
    IK_META_PATH,
    MODELS_DIR,
    PANEL_TRAIN_PATH,
)

__version__ = "2.0.0"

SCALAR_FEATURES = [
    *IK_ANALYZE_EMBEDDING_SCALAR_FEATURES,
]

# ---------------------------------------------------------------------------
# Pipeline principal — 8 etapas
# ---------------------------------------------------------------------------

def main() -> None:
    """
    train_embedding_ik.py
    Gera os dicionários IK (Isolation Kernel) para area_depto e destino.
    - area_depto: embeddings IK diretos com corte OOV_CUT_AREA_DEPTO (15 lançamentos).
    - destino: média ponderada dos embeddings de area_depto relacionados no treino,
      com dicionário bidirecional area_depto↔destino e registro de contribuições.
    Substitui dict_account_autoencoder.json e dict_unit_autoencoder.json
    para os detectores IF, EIF, kNN e LOF.
    AE e TCN-AE continuam usando os dicts do autoencoder — não são afetados.
    """
    logger = get_general_logger(__file__)
    step_start_global = datetime.now()
    result = "ok"
    total_steps = 8

    ids_area: list[str] = []
    ids_destino: list[str] = []

    try:
        with tqdm(total=total_steps, desc="Pipeline IK Embeddings", unit="etapa") as pbar:
            # [1/8] Validar inputs
            step_start = datetime.now()
            if not PANEL_TRAIN_PATH.exists():
                raise FileNotFoundError(f"Arquivo não encontrado: {PANEL_TRAIN_PATH}")
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"1/{total_steps} - validar inputs",
                start_time=step_start,
                end_time=step_end,
                result="inputs_ok",
            )
            pbar.set_postfix_str("inputs_ok")
            pbar.update(1)

            # [2/8] Carregar e preparar painel
            step_start = datetime.now()
            df = _load_panel()
            df = _prepare_reference_keys(df)
            n_lancamentos = len(df)
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"2/{total_steps} - carregar e preparar painel",
                start_time=step_start,
                end_time=step_end,
                result=f"n_lancamentos={n_lancamentos}",
            )
            pbar.set_postfix_str(f"n_lancamentos={n_lancamentos:,}")
            pbar.update(1)

            # [3/8] Calcular perfis de area_depto (corte OOV_CUT_AREA_DEPTO)
            step_start = datetime.now()
            profiles_area, ids_area, excl_area = _compute_entity_profiles(
                df, "area_depto", SCALAR_FEATURES, IK_MIN_LANCAMENTOS
            )
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"3/{total_steps} - calcular perfis de area_depto",
                start_time=step_start,
                end_time=step_end,
                result=(
                    f"areas_incluidas={len(ids_area)}; areas_excluidas={len(excl_area)}; "
                    f"corte=OOV_CUT_AREA_DEPTO={OOV_CUT_AREA_DEPTO}"
                ),
            )
            pbar.set_postfix_str(f"areas={len(ids_area):,} excl={len(excl_area):,}")
            pbar.update(1)

            if len(ids_area) == 0:
                raise RuntimeError(
                    "Nenhuma area_depto elegível para embeddings IK. "
                    "Verifique OOV_CUT_AREA_DEPTO e o conteúdo do painel_train."
                )

            psi_eff = _resolve_psi(IK_PSI, len(ids_area))

            # [4/8] Construir feature map IK para area_depto
            step_start = datetime.now()
            fm_area, parts_area = _build_ik_feature_map(
                profiles_area, IK_N_ESTIMATORS, psi_eff, IK_RANDOM_STATE
            )
            deg_area = sum(1 for _, _, s in parts_area if int(s) == -1)
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"4/{total_steps} - construir feature map IK area_depto",
                start_time=step_start,
                end_time=step_end,
                result=f"deg_areas={deg_area}/{IK_N_ESTIMATORS}; psi_eff={psi_eff}",
            )
            pbar.set_postfix_str(f"deg_areas={deg_area}/{IK_N_ESTIMATORS}")
            pbar.update(1)

            if deg_area / IK_N_ESTIMATORS > 0.10:
                print("WARNING [areas]: >10% de partições degeneradas; perfis com baixa diversidade")

            # [5/8] SVD + centroide de area_depto
            step_start = datetime.now()
            embs_area, cumvar_area, _ = _fit_svd(fm_area, EMBEDDING_DIM_IK, IK_RANDOM_STATE)
            centroid_area = _compute_centroid(embs_area)
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"5/{total_steps} - SVD e centroide area_depto",
                start_time=step_start,
                end_time=step_end,
                result=f"cumvar_areas={cumvar_area:.6f}",
            )
            pbar.set_postfix_str(f"cumvar_areas={cumvar_area:.4f}")
            pbar.update(1)

            # [6/8] Validar qualidade dos embeddings de area_depto
            step_start = datetime.now()
            quality_area = _validate_embedding_quality(fm_area, embs_area, cumvar_area, "areas")
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"6/{total_steps} - validar qualidade embeddings area_depto",
                start_time=step_start,
                end_time=step_end,
                result=(
                    f"q_areas={quality_area['quality_ok']}; "
                    f"overlap_areas={quality_area['knn_overlap_at_10']}"
                ),
            )
            pbar.set_postfix_str(f"q_areas={quality_area['quality_ok']}")
            pbar.update(1)

            # [7/8] Calcular embeddings de destino via média ponderada de area_depto
            step_start = datetime.now()
            (
                embs_destino,
                ids_destino,
                n_fallback,
                contributions,
                destino_to_areas,
                area_to_destinos,
            ) = _compute_destino_embeddings_weighted(
                df=df,
                area_ids=ids_area,
                embs_area=embs_area,
                centroid_area=centroid_area,
            )
            quality_destino = _validate_destino_quality(
                n_destinos=len(ids_destino), n_fallback=n_fallback, label="destinos"
            )
            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"7/{total_steps} - calcular embeddings destino por media ponderada",
                start_time=step_start,
                end_time=step_end,
                result=(
                    f"destinos={len(ids_destino)}; fallback_centroide={n_fallback}; "
                    f"areas_com_destinos={len(area_to_destinos)}"
                ),
            )
            pbar.set_postfix_str(
                f"destinos={len(ids_destino):,} fallback={n_fallback:,}"
            )
            pbar.update(1)

            # [8/8] Persistir dicts e meta
            step_start = datetime.now()
            _save_dict_area_depto(
                embeddings=embs_area,
                entity_ids=ids_area,
                centroid=centroid_area,
                embedding_dim=EMBEDDING_DIM_IK,
                quality=quality_area,
                n_excluded=len(excl_area),
                output_path=IK_AREA_DEPTO_DICT_PATH,
            )

            _save_dict_destino(
                embeddings=embs_destino,
                entity_ids=ids_destino,
                centroid=centroid_area,
                embedding_dim=EMBEDDING_DIM_IK,
                quality=quality_destino,
                n_fallback=n_fallback,
                contributions=contributions,
                destino_to_areas=destino_to_areas,
                area_to_destinos=area_to_destinos,
                output_path=IK_DESTINO_DICT_PATH,
            )

            _save_meta(
                quality_destino=quality_destino,
                quality_area=quality_area,
                n_destino=len(ids_destino),
                n_destino_fallback=n_fallback,
                n_area=len(ids_area),
                n_area_excl=len(excl_area),
                n_lancamentos=n_lancamentos,
            )

            step_end = datetime.now()
            log_execution_event(
                logger,
                executed_file=__file__,
                process_step=f"8/{total_steps} - persistir dicionarios e metadados",
                start_time=step_start,
                end_time=step_end,
                result=(
                    f"dict_destino={IK_DESTINO_DICT_PATH.name}; "
                    f"dict_area={IK_AREA_DEPTO_DICT_PATH.name}; "
                    f"meta={IK_META_PATH.name}"
                ),
            )
            pbar.set_postfix_str(
                f"salvos={IK_DESTINO_DICT_PATH.name},{IK_AREA_DEPTO_DICT_PATH.name}"
            )
            pbar.update(1)

        print(
            "Concluído | "
            f"destinos={len(ids_destino)} ({EMBEDDING_DIM_IK}d via média ponderada), "
            f"areas={len(ids_area)} ({EMBEDDING_DIM_IK}d IK) | "
            "próximo: re-treinar IF, EIF, kNN e LOF com dicts IK"
        )
    except Exception as exc:
        result = f"erro: {type(exc).__name__}: {exc}"
        raise
    finally:
        step_end_global = datetime.now()
        if result != "ok":
            result = f"{result} | traceback={traceback.format_exc()}"
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step="train_embedding_ik - pipeline completo",
            start_time=step_start_global,
            end_time=step_end_global,
            result=result,
        )


def _resolve_psi(psi_value: float | int, n_entities: int) -> int:
    """Converte IK_PSI para tamanho de amostra inteiro e válido.

    Regras:
    - psi >= 1: interpretado como valor absoluto.
    - 0 < psi < 1: interpretado como fração de n_entities.
    - psi <= 0: inválido.
    """
    psi_float = float(psi_value)
    if psi_float <= 0:
        raise ValueError(f"IK_PSI deve ser > 0; recebido {psi_value}")
    if psi_float < 1.0:
        return max(1, int(round(psi_float * max(1, n_entities))))
    return int(round(psi_float))

    
# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _load_panel() -> pd.DataFrame:
    """Carrega o painel de treino utilizado para gerar embeddings IK."""
    if not PANEL_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Painel de treino não encontrado: {PANEL_TRAIN_PATH}")
    return pd.read_parquet(PANEL_TRAIN_PATH)


def _prepare_reference_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza chaves e colunas de referencia para uso consistente no pipeline."""
    out = df.copy()
    if "destino" not in out.columns:
        raise KeyError("Coluna obrigatória ausente no painel_train: 'destino'")
    out["destino"] = (
        out["destino"]
        .astype(object)
        .where(out["destino"].notna(), AUTO_TOKEN)
        .astype(str)
        .str.strip()
        .replace("", AUTO_TOKEN)
    )

    # area_depto — normalizar para AUTO quando vazio/nulo
    out["area_depto"] = (
        out["area_depto"]
        .astype(object)
        .where(out["area_depto"].notna(), AUTO_TOKEN)
        .astype(str)
        .str.strip()
        .replace("", AUTO_TOKEN)
    )

    # mont_mi_z — fallback para mont_mi_wz
    if "mont_mi_z" not in out.columns and "mont_mi_wz" in out.columns:
        out["mont_mi_z"] = pd.to_numeric(out["mont_mi_wz"], errors="coerce")

    for col in SCALAR_FEATURES:
        if col not in out.columns:
            raise KeyError(
                f"Coluna obrigatória ausente no painel_train: '{col}'. "
                "Verifique se o painel foi gerado com todas as features."
            )
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def _to_float32_feature(series: pd.Series, fill_value: float) -> np.ndarray:
    """Converte uma serie numerica para float32 com tratamento de nulos e infinitos."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    values = np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)
    return values.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Perfis de entidade
# ---------------------------------------------------------------------------

def _compute_entity_profiles(
    df: pd.DataFrame,
    group_col: str,
    scalar_features: list[str],
    min_lancamentos: int,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Agrega lançamentos por entidade em vetores de perfil de 15 features.

    perfil = [mean(f1..f7), std(f1..f7), log1p(n_lancamentos)]

    Entidades com n < min_lancamentos são excluídas do feature map de treino
    e receberão o centroide como fallback (igual ao OOV_TOKEN).

    Returns
    -------
    profiles     : np.ndarray (n_included, 15), float32
    included_ids : list[str]  — entidades com n >= min_lancamentos
    excluded_ids : list[str]  — entidades com n < min_lancamentos (apenas contagem usada externamente)
    """
    included_vectors: list[np.ndarray] = []
    included_ids: list[str] = []
    excluded_ids: list[str] = []

    for entity, grp in df.groupby(group_col, sort=False, dropna=False):
        entity_id = str(entity)
        n = len(grp)
        if n < int(min_lancamentos):
            excluded_ids.append(entity_id)
            continue

        # Montar matriz de features para este grupo
        X = np.column_stack([
            _to_float32_feature(grp[f], fill_value=0.0) for f in scalar_features
        ]).astype(np.float64)

        means = X.mean(axis=0)
        # std com ddof=0; para n<2 retorna 0.0 (informação real: baixa diversidade)
        stds = X.std(axis=0, ddof=0) if n >= 2 else np.zeros(len(scalar_features), dtype=np.float64)
        freq = np.array([np.log1p(float(n))], dtype=np.float64)

        profile = np.concatenate([means, stds, freq])
        profile = np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(profile, -float(FEATURE_ABS_CLIP), float(FEATURE_ABS_CLIP), out=profile)

        included_vectors.append(profile.astype(np.float32))
        included_ids.append(entity_id)

    if included_vectors:
        profiles = np.vstack(included_vectors).astype(np.float32)
    else:
        profiles = np.empty((0, len(scalar_features) * 2 + 1), dtype=np.float32)

    return profiles, included_ids, excluded_ids


# ---------------------------------------------------------------------------
# Embeddings de destino — média ponderada dos embeddings de area_depto
# ---------------------------------------------------------------------------

def _compute_destino_embeddings_weighted(
    df: pd.DataFrame,
    area_ids: list[str],
    embs_area: np.ndarray,
    centroid_area: np.ndarray,
) -> tuple[
    np.ndarray,
    list[str],
    int,
    dict[str, list[dict[str, Any]]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """Computa embeddings de destino como média ponderada dos embeddings de area_depto.

    Para cada destino no painel de treino:
    - Agrupa lançamentos por area_depto e conta n_lancamentos por par.
    - Considera apenas areas que possuem embedding IK direto (area_ids).
    - Peso de cada area = n_lancamentos_area / soma_total_de_lancamentos_com_areas_validas.
    - Embedding destino = soma ponderada dos vetores de area_depto correspondentes.
    - Destinos sem nenhuma area válida recebem o centroide como fallback (OOV).

    Registra no dict bidirecional:
    - destino_to_areas : destino → lista de area_depto contribuidoras
    - area_to_destinos : area_depto → lista de destinos relacionados

    Returns
    -------
    embeddings       : np.ndarray (n_destinos, embedding_dim), float32
    destino_ids      : list[str]
    n_fallback       : int — número de destinos que usaram centroide
    contributions    : dict[str, list[{"area_depto", "weight", "n_lancamentos"}]]
    destino_to_areas : dict[str, list[str]]
    area_to_destinos : dict[str, list[str]]
    """
    area_set = set(area_ids)
    area_index: dict[str, int] = {a: i for i, a in enumerate(area_ids)}
    embedding_dim = embs_area.shape[1] if embs_area.ndim == 2 else len(centroid_area)

    emb_vectors: list[np.ndarray] = []
    destino_ids: list[str] = []
    contributions: dict[str, list[dict[str, Any]]] = {}
    destino_to_areas: dict[str, list[str]] = {}
    area_to_destinos: dict[str, list[str]] = {a: [] for a in area_ids}
    n_fallback = 0

    for destino, grp in df.groupby("destino", sort=False, dropna=False):
        destino_id = str(destino)
        # Contagem de lançamentos por area_depto para este destino
        area_counts = grp["area_depto"].value_counts()

        valid_areas = [(str(area), int(cnt)) for area, cnt in area_counts.items() if area in area_set]

        if not valid_areas:
            # Fallback: centroide — nenhuma area_depto com embedding IK válido
            emb_vectors.append(centroid_area.copy())
            contributions[destino_id] = []
            destino_to_areas[destino_id] = []
            n_fallback += 1
        else:
            total_valid = sum(cnt for _, cnt in valid_areas)
            weighted = np.zeros(embedding_dim, dtype=np.float64)
            contribs: list[dict[str, Any]] = []
            areas_for_destino: list[str] = []

            for area, cnt in valid_areas:
                weight = cnt / total_valid
                idx = area_index[area]
                weighted += weight * embs_area[idx].astype(np.float64)
                contribs.append({
                    "area_depto": area,
                    "weight": round(weight, 6),
                    "n_lancamentos": cnt,
                })
                areas_for_destino.append(area)
                area_to_destinos[area].append(destino_id)

            # Ordenar por peso decrescente para legibilidade
            contribs.sort(key=lambda x: x["weight"], reverse=True)
            areas_for_destino = [c["area_depto"] for c in contribs]

            emb_vectors.append(weighted.astype(np.float32))
            contributions[destino_id] = contribs
            destino_to_areas[destino_id] = areas_for_destino

        destino_ids.append(destino_id)

    if emb_vectors:
        embeddings = np.vstack(emb_vectors).astype(np.float32)
    else:
        embeddings = np.empty((0, embedding_dim), dtype=np.float32)

    return (
        embeddings,
        destino_ids,
        n_fallback,
        contributions,
        destino_to_areas,
        area_to_destinos,
    )


def _validate_destino_quality(
    n_destinos: int,
    n_fallback: int,
    label: str,
) -> dict[str, Any]:
    """Avalia cobertura dos embeddings de destino por média ponderada de area_depto.

    Retorna dicionário com taxa de cobertura e indicador de qualidade.
    Qualidade é considerada OK se >= 70% dos destinos têm ao menos uma area válida.
    """
    coverage = (1.0 - n_fallback / max(n_destinos, 1))
    quality_ok = coverage >= 0.70

    if not quality_ok:
        print(
            f"  WARNING [{label}]: cobertura via areas={coverage:.4f} < 0.70 — "
            "muitos destinos usaram centroide como fallback."
        )
    else:
        print(f"  OK [{label}]: cobertura via areas={coverage:.4f}")

    return {
        "derivation": "weighted_average_area_depto",
        "n_destinos": int(n_destinos),
        "n_fallback_centroid": int(n_fallback),
        "coverage_via_areas": round(coverage, 6),
        "quality_ok": quality_ok,
    }


# ---------------------------------------------------------------------------
# Isolation Kernel Feature Map
# ---------------------------------------------------------------------------

def _build_ik_feature_map(
    profiles: np.ndarray,
    n_estimators: int,
    psi: int,
    random_state: int,
) -> tuple[np.ndarray, list[tuple[int, float, int]]]:
    """Constrói o feature map binário do Isolation Kernel.

    Para cada árvore t:
      1. Selecionar psi pontos de referência (com reposição se n_entities < psi)
      2. Sortear eixo e limiar dentro do range dos pontos de referência
      3. Determinar lado majoritário dos pontos de referência
      4. feature_map[:, t] = 1 se ponto está no mesmo lado, 0 caso contrário
      5. Partições degeneradas (hi == lo): feature_map[:, t] = 0.5 (sentinela ref_side=-1)

    Returns
    -------
    feature_map : np.ndarray (n_entities, n_estimators), float32
    partitions  : list of (axis, threshold, ref_side)
                  ref_side == -1 indica partição degenerada
    """
    n_entities, d_profile = profiles.shape
    if n_entities == 0:
        return np.empty((0, n_estimators), dtype=np.float32), []

    rng = np.random.default_rng(int(random_state))
    feature_map = np.empty((n_entities, n_estimators), dtype=np.float32)
    partitions: list[tuple[int, float, int]] = []

    psi_eff = max(1, int(psi))

    for t in range(n_estimators):
        # Amostragem com reposição quando n_entities < psi (robusto para áreas pequenas)
        replace = n_entities < psi_eff
        ref_idx = rng.choice(n_entities, size=psi_eff, replace=replace)
        ref = profiles[ref_idx, :]

        axis = int(rng.integers(0, d_profile))
        ref_axis = ref[:, axis]
        lo = float(np.min(ref_axis))
        hi = float(np.max(ref_axis))

        if hi == lo:
            # Partição degenerada: nenhuma informação direcional
            feature_map[:, t] = 0.5
            partitions.append((axis, lo, -1))
            continue

        threshold = float(rng.uniform(lo, hi))
        ref_side = int(float(np.mean(ref_axis <= threshold)) >= 0.5)
        side = (profiles[:, axis] <= threshold).astype(np.int8)
        feature_map[:, t] = (side == ref_side).astype(np.float32)
        partitions.append((axis, threshold, ref_side))

    return feature_map, partitions


# ---------------------------------------------------------------------------
# SVD + centroide
# ---------------------------------------------------------------------------

def _fit_svd(
    feature_map: np.ndarray,
    n_components: int,
    random_state: int,
) -> tuple[np.ndarray, float, TruncatedSVD]:
    """Comprime o feature map via SVD truncado.

    Returns
    -------
    embeddings : np.ndarray (n_entities, n_components), float32
    cumvar     : float — variância acumulada nas n_components componentes
    svd        : TruncatedSVD ajustado (para inspecionar singular values)
    """
    svd = TruncatedSVD(n_components=int(n_components), random_state=int(random_state))
    with warnings.catch_warnings():
        # Particoes degeneradas podem zerar variancia global e acionar RuntimeWarning interno.
        warnings.filterwarnings(
            "ignore",
            message=r".*(divide by zero|invalid value encountered in divide).*",
            category=RuntimeWarning,
            module=r"sklearn\.decomposition\._truncated_svd",
        )
        embeddings = svd.fit_transform(feature_map).astype(np.float32)
    explained = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)
    explained = np.nan_to_num(explained, nan=0.0, posinf=0.0, neginf=0.0)
    cumvar = float(np.sum(explained))
    return embeddings, cumvar, svd


def _compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Centroide dos embeddings — usado como fallback para OOV e entidades excluídas."""
    return embeddings.mean(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Validação de qualidade
# ---------------------------------------------------------------------------

def _knn_overlap_at_k(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    n_neighbors: int,
    sample_size: int,
    random_state: int,
) -> float:
    """kNN overlap@n_neighbors entre espaço original e comprimido."""
    n = feature_map.shape[0]
    if n <= 2:
        return 0.0

    rng = np.random.default_rng(int(random_state))
    n_sample = min(int(sample_size), n)
    idx_sample = rng.choice(n, size=n_sample, replace=False)
    X_orig = feature_map[idx_sample]
    X_emb  = embeddings[idx_sample]

    k_eff = min(int(n_neighbors), n_sample - 1)
    if k_eff < 1:
        return 0.0

    nn_orig = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
    nn_orig.fit(X_orig)
    idx_orig_all = np.asarray(nn_orig.kneighbors(X_orig, return_distance=False))
    idx_orig = idx_orig_all[:, 1:]

    nn_emb = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
    nn_emb.fit(X_emb)
    idx_emb_all = np.asarray(nn_emb.kneighbors(X_emb, return_distance=False))
    idx_emb = idx_emb_all[:, 1:]

    overlaps = [
        len(set(idx_orig[i].tolist()) & set(idx_emb[i].tolist())) / float(k_eff)
        for i in range(n_sample)
    ]
    return float(np.mean(overlaps))


def _validate_embedding_quality(
    feature_map: np.ndarray,
    embeddings: np.ndarray,
    cumvar: float,
    label: str,
) -> dict[str, Any]:
    """Avalia a qualidade dos embeddings por variancia explicada e preservacao de vizinhanca."""
    n = feature_map.shape[0]
    overlap = _knn_overlap_at_k(
        feature_map, embeddings,
        n_neighbors=IK_TRAIN_EMBEDDING_KNN_QUALITY_NEIGHBORS,
        sample_size=IK_TRAIN_EMBEDDING_KNN_QUALITY_SAMPLE,
        random_state=IK_RANDOM_STATE,
    )
    quality_ok = bool(cumvar >= IK_TRAIN_EMBEDDING_CUMVAR_MIN and overlap >= IK_TRAIN_EMBEDDING_OVERLAP_MIN)

    if cumvar < IK_TRAIN_EMBEDDING_CUMVAR_MIN:
        print(
            f"  WARNING [{label}]: cumvar={cumvar:.4f} < {IK_TRAIN_EMBEDDING_CUMVAR_MIN} — "
            "considere aumentar EMBEDDING_DIM_IK via set_embedding.py"
        )
    if overlap < IK_TRAIN_EMBEDDING_OVERLAP_MIN:
        print(
            f"  WARNING [{label}]: knn_overlap_at_10={overlap:.4f} < {IK_TRAIN_EMBEDDING_OVERLAP_MIN} — "
            "considere aumentar EMBEDDING_DIM_IK via set_embedding.py"
        )
    if quality_ok:
        print(f"  OK [{label}]: cumvar={cumvar:.4f}, knn_overlap_at_10={overlap:.4f}")

    return {
        "svd_explained_variance": round(cumvar, 6),
        "knn_overlap_at_10": round(overlap, 6),
        "quality_ok": quality_ok,
    }


# ---------------------------------------------------------------------------
# Serialização dos dicts
# ---------------------------------------------------------------------------

def _vec_to_list(v: np.ndarray) -> list[float]:
    """Serializa vetor float32 com 6 casas decimais."""
    return [round(float(x), 6) for x in v]


def _save_dict_area_depto(
    *,
    embeddings: np.ndarray,
    entity_ids: list[str],
    centroid: np.ndarray,
    embedding_dim: int,
    quality: dict[str, Any],
    n_excluded: int,
    output_path: Path,
) -> None:
    """Salva o dicionário IK de area_depto com embeddings diretos e metadados."""
    category_to_vector: dict[str, list[float]] = {}

    for entity_id, vec in zip(entity_ids, embeddings):
        category_to_vector[str(entity_id)] = _vec_to_list(vec)

    # Fallbacks — centroide representa ponto de menor surpresa no espaço IK
    centroid_list = _vec_to_list(centroid)
    category_to_vector[OOV_TOKEN]  = centroid_list
    category_to_vector[AUTO_TOKEN] = centroid_list

    payload = {
        "embedding_dim": int(embedding_dim),
        "embedding_type": "isolation_kernel",
        "category_to_vector": category_to_vector,
        "ik_meta": {
            "n_estimators": int(IK_N_ESTIMATORS),
            "psi": float(IK_PSI),
            "svd_components": int(embedding_dim),
            "svd_explained_variance": quality["svd_explained_variance"],
            "knn_overlap_at_10": quality["knn_overlap_at_10"],
            "quality_ok": bool(quality["quality_ok"]),
            "n_train_entities": int(len(entity_ids)),
            "n_excluded_rare": int(n_excluded),
            "min_lancamentos_threshold": int(IK_MIN_LANCAMENTOS),
            "oov_cut_area_depto": int(OOV_CUT_AREA_DEPTO),
            "profile_dim": 15,
            "profile_features": "mean_f0..f6, std_f0..f6, log1p_n",
            "random_state": int(IK_RANDOM_STATE),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _save_dict_destino(
    *,
    embeddings: np.ndarray,
    entity_ids: list[str],
    centroid: np.ndarray,
    embedding_dim: int,
    quality: dict[str, Any],
    n_fallback: int,
    contributions: dict[str, list[dict[str, Any]]],
    destino_to_areas: dict[str, list[str]],
    area_to_destinos: dict[str, list[str]],
    output_path: Path,
) -> None:
    """Salva o dicionário de embeddings de destino com média ponderada e mapeamento bidirecional.

    O dict inclui:
    - category_to_vector: destino → vetor embedding
    - area_depto_contributions: destino → lista de {area_depto, weight, n_lancamentos}
    - destino_to_areas: mapeamento destino → [area_depto, ...]
    - area_to_destinos: mapeamento inverso area_depto → [destino, ...]
    """
    category_to_vector: dict[str, list[float]] = {}

    # Destinos sem nenhuma area_depto válida (contributions == []) são OOV por definição:
    # não são incluídos em category_to_vector para que na inferência resolvam para OOV_TOKEN.
    for entity_id, vec in zip(entity_ids, embeddings):
        if contributions.get(str(entity_id)):  # lista não-vazia → tem ao menos uma area válida
            category_to_vector[str(entity_id)] = _vec_to_list(vec)

    centroid_list = _vec_to_list(centroid)
    category_to_vector[OOV_TOKEN]  = centroid_list
    category_to_vector[AUTO_TOKEN] = centroid_list

    payload = {
        "embedding_dim": int(embedding_dim),
        "embedding_type": "isolation_kernel_weighted_area",
        "category_to_vector": category_to_vector,
        "area_depto_contributions": contributions,
        "destino_to_areas": destino_to_areas,
        "area_to_destinos": area_to_destinos,
        "ik_meta": {
            "derivation": "weighted_average_area_depto",
            "n_train_destinos": int(len(entity_ids)),
            "n_fallback_centroid": int(n_fallback),
            "coverage_via_areas": quality["coverage_via_areas"],
            "quality_ok": bool(quality["quality_ok"]),
            "embedding_dim": int(embedding_dim),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=True, indent=2)


def _save_meta(
    *,
    quality_destino: dict[str, Any],
    quality_area: dict[str, Any],
    n_destino: int,
    n_destino_fallback: int,
    n_area: int,
    n_area_excl: int,
    n_lancamentos: int,
) -> None:
    """Salva o resumo consolidado do treinamento de embeddings IK."""
    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "EMBEDDING_DIM_IK": int(EMBEDDING_DIM_IK),
            "ik_n_estimators": int(IK_N_ESTIMATORS),
            "ik_psi": float(IK_PSI),
            "ik_random_state": int(IK_RANDOM_STATE),
            "ik_min_lancamentos": int(IK_MIN_LANCAMENTOS),
            "oov_cut_area_depto": int(OOV_CUT_AREA_DEPTO),
        },
        "painel_train_path": str(PANEL_TRAIN_PATH),
        "n_lancamentos_treino": int(n_lancamentos),
        "destino": {
            "n_included": int(n_destino),
            "n_fallback_centroid": int(n_destino_fallback),
            "coverage_via_areas": quality_destino["coverage_via_areas"],
            "quality_ok": bool(quality_destino["quality_ok"]),
            "output_path": str(IK_DESTINO_DICT_PATH),
        },
        "area_depto": {
            "n_included": int(n_area),
            "n_excluded_rare": int(n_area_excl),
            "svd_explained_variance": quality_area["svd_explained_variance"],
            "knn_overlap_at_10": quality_area["knn_overlap_at_10"],
            "quality_ok": bool(quality_area["quality_ok"]),
            "output_path": str(IK_AREA_DEPTO_DICT_PATH),
        },
        "execution_context": {
            "hostname": socket.gethostname(),
            "user": getpass.getuser(),
            "cwd": str(Path.cwd()),
            "python_version": sys.version,
            "script_version": __version__,
        },
        "next_step": (
            "Re-treinar IF, EIF, kNN e LOF apontando para os novos dicts IK: "
            "IK_DESTINO_DICT_PATH e IK_AREA_DEPTO_DICT_PATH em paths.py."
        ),
    }

    IK_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(IK_META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=True, indent=2)


if __name__ == "__main__":
    main()

