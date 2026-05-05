from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from tqdm import tqdm

from helpers import get_general_logger, log_execution_event
from paths import DICT_AREA_DEPTO_IK_PATH, DICT_DESTINO_IK_PATH, OUTPUT_DIR, PANEL_TRAIN_PATH

# ---------------------------------------------------------------------------
# Constantes de visualizacao
# ---------------------------------------------------------------------------
OUTPUT_HTML = OUTPUT_DIR / "relationship_map.html"

_COLORSCALE_MONTANTE = "Viridis"
_N_BINS = 15        # bins de cor para arestas de montante
_PCA_COMPONENTS = 3  # dimensoes do espaco de projecao

_T_AREA = "area_depto"
_T_DESTINO = "destino"
_T_RADICAL = "radical"

LOGGER = get_general_logger(__file__)


def main() -> None:
    """Executa o fluxo principal deste modulo.

    Gera mapa de relacionamentos area_depto x destino como HTML 3D interativo.
    Posiciona area_depto e destino conforme projecao PCA-3D dos seus vetores IK.
    Radicais sao posicionados no centroide das suas areas. Exibe arestas de
    montante absoluto (Viridis). Inclui filtros JS por radical, area_depto,
    destino e montante minimo em reais.
    """
    logger = get_general_logger(__file__)
    total_steps = 7

    with tqdm(total=total_steps, desc="Pipeline relationship_map", unit="etapa") as pbar:

        step_start = datetime.now()
        df = _load_panel()
        n_areas = df["area_depto"].nunique()
        n_destinos = df["destino"].nunique()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"1/{total_steps} - carregar painel de treino",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"registros={len(df)}; areas={n_areas}; destinos={n_destinos}",
        )
        pbar.set_postfix_str(f"painel={len(df):,} linhas")
        pbar.update(1)

        step_start = datetime.now()
        montante_df = _compute_montante(df)
        del df
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"2/{total_steps} - calcular montante agregado",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"pares_area_destino={len(montante_df)}",
        )
        pbar.set_postfix_str(f"pares={len(montante_df):,}")
        pbar.update(1)

        step_start = datetime.now()
        contributions = _load_destino_contributions()
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"3/{total_steps} - carregar contribuicoes embedding IK",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"destinos_com_contribuicoes={len(contributions)}",
        )
        pbar.set_postfix_str(f"destinos_contrib={len(contributions):,}")
        pbar.update(1)

        step_start = datetime.now()
        all_areas = montante_df["area_depto"].unique().tolist()
        radical_map: dict[str, str] = {a: _get_radical(str(a)) for a in all_areas}
        n_radicais = len(set(radical_map.values()))
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"4/{total_steps} - extrair radicais de area_depto",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"areas={len(all_areas)}; radicais={n_radicais}",
        )
        pbar.set_postfix_str(f"radicais={n_radicais}")
        pbar.update(1)

        step_start = datetime.now()
        pos3d = _compute_positions_3d(
            montante_df=montante_df,
            radical_map=radical_map,
        )
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"5/{total_steps} - calcular posicoes 3D via PCA",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"nos_posicionados={len(pos3d)}",
        )
        pbar.set_postfix_str(f"pos3d={len(pos3d):,}")
        pbar.update(1)

        step_start = datetime.now()
        graph_data = _build_graph_data(
            montante_df=montante_df,
            contributions=contributions,
            radical_map=radical_map,
            pos3d=pos3d,
        )
        n_edges = len(graph_data["edges"])
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"6/{total_steps} - construir dados do grafo",
            start_time=step_start,
            end_time=datetime.now(),
            result=(
                f"nos_area={len(graph_data['nodes_area'])}; "
                f"nos_dest={len(graph_data['nodes_dest'])}; "
                f"arestas={n_edges}"
            ),
        )
        pbar.set_postfix_str(f"arestas={n_edges:,}")
        pbar.update(1)

        step_start = datetime.now()
        _render_figure_3d(graph_data=graph_data, radical_map=radical_map)
        log_execution_event(
            logger,
            executed_file=__file__,
            process_step=f"7/{total_steps} - renderizar e salvar HTML 3D",
            start_time=step_start,
            end_time=datetime.now(),
            result=f"html_salvo={OUTPUT_HTML.name}",
        )
        pbar.set_postfix_str(f"salvo={OUTPUT_HTML.name}")
        pbar.update(1)


# ---------------------------------------------------------------------------
# Funcoes auxiliares - dados
# ---------------------------------------------------------------------------

def _load_panel() -> pd.DataFrame:
    """Carrega o painel de treino com colunas de area_depto, destino e montante.

    Detecta automaticamente a coluna de montante disponivel na seguinte
    ordem de preferencia: mont_mi_w > mont_mi_wz > mont_mi. Aplica valores
    absolutos, remove nulos e registros com chaves vazias.

    Returns:
        DataFrame com colunas area_depto, destino e montante.

    Raises:
        FileNotFoundError: se o painel de treino nao existir.
        KeyError: se nenhuma coluna de montante for encontrada.
    """
    if not PANEL_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Painel de treino nao encontrado: {PANEL_TRAIN_PATH}")

    schema = pq.read_schema(PANEL_TRAIN_PATH)
    col_names: list[str] = schema.names

    for candidate in ("mont_mi_w", "mont_mi_wz", "mont_mi"):
        if candidate in col_names:
            mont_col = candidate
            break
    else:
        raise KeyError(
            f"Nenhuma coluna de montante encontrada em {PANEL_TRAIN_PATH}. "
            f"Colunas disponiveis: {col_names}"
        )

    df = pd.read_parquet(PANEL_TRAIN_PATH, columns=["area_depto", "destino", mont_col])
    df = df.rename(columns={mont_col: "montante"})
    df["montante"] = df["montante"].abs()
    df = df.dropna(subset=["area_depto", "destino"])
    df["area_depto"] = df["area_depto"].astype(str).str.strip()
    df["destino"] = df["destino"].astype(str).str.strip()
    df = df[(df["area_depto"] != "") & (df["destino"] != "")]
    return df


def _compute_montante(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega montante absoluto por (area_depto, destino).

    O montante e mantido em valores absolutos (R$) para permitir filtro
    de montante minimo pelo usuario.

    Args:
        df: DataFrame com colunas area_depto, destino e montante.

    Returns:
        DataFrame com colunas area_depto, destino e montante (soma absoluta).
    """
    return (
        df.groupby(["area_depto", "destino"], observed=True)["montante"]
        .sum()
        .reset_index()
    )


def _load_destino_contributions() -> dict[str, list[dict[str, Any]]]:
    """Carrega mapeamento de contribuicoes de area_depto por destino do dict IK.

    Le area_depto_contributions de dict_destino_ik.json. Se o arquivo nao
    existir, emite aviso e retorna dicionario vazio. As contribuicoes sao
    usadas apenas para exibicao no hover das arestas.

    Returns:
        Dicionario {destino: [{area_depto, weight, n_lancamentos}, ...]}.
    """
    if not DICT_DESTINO_IK_PATH.exists():
        print(f"  AVISO: {DICT_DESTINO_IK_PATH} nao encontrado - peso embedding omitido do hover.")
        return {}
    with open(DICT_DESTINO_IK_PATH, encoding="utf-8-sig") as fp:
        payload: dict[str, Any] = json.load(fp)
    return payload.get("area_depto_contributions", {})


def _get_radical(name: str) -> str:
    """Extrai o radical de um nome de area_depto.

    O radical e o texto antes do primeiro caractere '/' no nome. Se o nome
    nao contiver '/', o nome completo e retornado como radical.

    Args:
        name: nome da area_depto.

    Returns:
        Radical (str) da area_depto.
    """
    return name.split("/")[0].strip() or name


def _load_ik_vectors(path: Path, key_prefix: str) -> dict[str, np.ndarray]:
    """Carrega vetores IK de um arquivo de dicionario.

    Le category_to_vector do JSON e retorna um dicionario com chaves
    prefixadas por key_prefix para evitar colisoes entre area e destino.

    Args:
        path: caminho do arquivo JSON de dicionario IK.
        key_prefix: prefixo a adicionar na chave (ex: 'A:' ou 'D:').

    Returns:
        Dicionario {prefixo+chave: array numpy de floats}.
    """
    if not path.exists():
        print(f"  AVISO: {path} nao encontrado - layout por PCA omitido.")
        return {}
    with open(path, encoding="utf-8-sig") as fp:
        payload: dict[str, Any] = json.load(fp)
    ctv: dict[str, list[float]] = payload.get("category_to_vector", {})
    return {f"{key_prefix}{k}": np.array(v, dtype=np.float32) for k, v in ctv.items()}


# ---------------------------------------------------------------------------
# Funcoes auxiliares - posicoes 3D
# ---------------------------------------------------------------------------

def _compute_positions_3d(
    montante_df: pd.DataFrame,
    radical_map: dict[str, str],
) -> dict[str, np.ndarray]:
    """Calcula posicoes 3D de todos os nos via PCA sobre vetores IK.

    Carrega vetores IK de area_depto e destino, concatena, aplica PCA com 3
    componentes e retorna as posicoes projetadas. Nos sem vetor IK recebem
    posicao aleatoria com semente fixa. Radicais sao posicionados no
    centroide das suas areas.

    Args:
        montante_df: DataFrame com colunas area_depto e destino.
        radical_map: mapeamento area_depto -> radical.

    Returns:
        Dicionario {node_id: array([x, y, z])}.
    """
    all_areas = montante_df["area_depto"].unique().tolist()
    all_destinos = montante_df["destino"].unique().tolist()

    area_vecs = _load_ik_vectors(DICT_AREA_DEPTO_IK_PATH, "A:")
    dest_vecs = _load_ik_vectors(DICT_DESTINO_IK_PATH, "D:")

    area_keys_needed = {f"A:{a}" for a in all_areas}
    dest_keys_needed = {f"D:{d}" for d in all_destinos}

    all_vecs: dict[str, np.ndarray] = {}
    all_vecs.update({k: v for k, v in area_vecs.items() if k in area_keys_needed})
    all_vecs.update({k: v for k, v in dest_vecs.items() if k in dest_keys_needed})

    rng = np.random.default_rng(42)
    pos3d: dict[str, np.ndarray] = {}

    if all_vecs:
        keys = list(all_vecs.keys())
        matrix = np.stack([all_vecs[k] for k in keys])
        n_components = min(_PCA_COMPONENTS, matrix.shape[0], matrix.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        coords = pca.fit_transform(matrix).astype(np.float32)

        for col in range(coords.shape[1]):
            col_range = float(coords[:, col].max() - coords[:, col].min())
            if col_range > 0:
                coords[:, col] = 2.0 * (coords[:, col] - coords[:, col].min()) / col_range - 1.0

        for i, node_id in enumerate(keys):
            vec = np.zeros(3, dtype=np.float32)
            vec[:coords.shape[1]] = coords[i]
            pos3d[node_id] = vec

    for a in all_areas:
        node_id = f"A:{a}"
        if node_id not in pos3d:
            pos3d[node_id] = rng.uniform(-1, 1, 3).astype(np.float32)
    for d in all_destinos:
        node_id = f"D:{d}"
        if node_id not in pos3d:
            pos3d[node_id] = rng.uniform(-1, 1, 3).astype(np.float32)

    radical_members: dict[str, list[np.ndarray]] = {}
    for area, rad in radical_map.items():
        a_node = f"A:{area}"
        if a_node in pos3d:
            radical_members.setdefault(rad, []).append(pos3d[a_node])
    for rad, member_vecs in radical_members.items():
        pos3d[f"R:{rad}"] = np.mean(member_vecs, axis=0).astype(np.float32)

    return pos3d


# ---------------------------------------------------------------------------
# Funcoes auxiliares - dados do grafo
# ---------------------------------------------------------------------------

def _build_graph_data(
    montante_df: pd.DataFrame,
    contributions: dict[str, list[dict[str, Any]]],
    radical_map: dict[str, str],
    pos3d: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Constroi dicionario com todos os dados necessarios para a renderizacao 3D.

    Monta listas de nos (area_depto, destino, radical) e arestas (montante)
    com suas posicoes 3D, cores, hovers e metadados para os filtros JS.

    Args:
        montante_df: DataFrame com colunas area_depto, destino e montante.
        contributions: mapeamento destino -> [{area_depto, weight, ...}].
        radical_map: mapeamento area_depto -> radical.
        pos3d: mapeamento node_id -> array([x, y, z]).

    Returns:
        Dicionario com chaves nodes_area, nodes_dest, nodes_radical e edges.
    """
    palette = pc.qualitative.Plotly + pc.qualitative.D3 + pc.qualitative.G10
    radicals = sorted(set(radical_map.values()))
    radical_colors: dict[str, str] = {
        r: palette[i % len(palette)] for i, r in enumerate(radicals)
    }

    emb_weight: dict[tuple[str, str], float] = {}
    for destino_id, contribs in contributions.items():
        for c in contribs:
            emb_weight[(str(c["area_depto"]), str(destino_id))] = float(c["weight"])

    nodes_area: list[dict[str, Any]] = []
    for area, rad in radical_map.items():
        node_id = f"A:{area}"
        if node_id not in pos3d:
            continue
        x, y, z = (float(v) for v in pos3d[node_id])
        nodes_area.append({
            "id": node_id, "label": area, "radical": rad,
            "color": radical_colors.get(rad, "#888888"),
            "x": x, "y": y, "z": z,
        })

    all_destinos = montante_df["destino"].unique().tolist()
    nodes_dest: list[dict[str, Any]] = []
    for dest in all_destinos:
        node_id = f"D:{dest}"
        if node_id not in pos3d:
            continue
        x, y, z = (float(v) for v in pos3d[node_id])
        nodes_dest.append({"id": node_id, "label": str(dest), "x": x, "y": y, "z": z})

    nodes_radical: list[dict[str, Any]] = []
    for rad in radicals:
        node_id = f"R:{rad}"
        if node_id not in pos3d:
            continue
        x, y, z = (float(v) for v in pos3d[node_id])
        nodes_radical.append({
            "id": node_id, "label": rad,
            "color": radical_colors.get(rad, "#888888"),
            "x": x, "y": y, "z": z,
        })

    edges: list[dict[str, Any]] = []
    for row in montante_df.itertuples(index=False):
        area = str(row.area_depto)  # type: ignore[attr-defined]
        dest = str(row.destino)     # type: ignore[attr-defined]
        montante = float(row.montante)  # type: ignore[attr-defined]
        a_node, d_node = f"A:{area}", f"D:{dest}"
        if a_node not in pos3d or d_node not in pos3d:
            continue
        emb_w = emb_weight.get((area, dest))
        edges.append({
            "src": a_node, "dst": d_node,
            "area": area, "destino": dest,
            "radical": radical_map.get(area, area),
            "montante": montante,
            "emb_weight": emb_w,
            "x0": float(pos3d[a_node][0]), "y0": float(pos3d[a_node][1]),
            "z0": float(pos3d[a_node][2]),
            "x1": float(pos3d[d_node][0]), "y1": float(pos3d[d_node][1]),
            "z1": float(pos3d[d_node][2]),
        })

    return {
        "nodes_area": nodes_area,
        "nodes_dest": nodes_dest,
        "nodes_radical": nodes_radical,
        "edges": edges,
        "radical_colors": radical_colors,
    }


# ---------------------------------------------------------------------------
# Renderizacao 3D
# ---------------------------------------------------------------------------

def _make_edge_traces_3d(
    edges: list[dict[str, Any]],
    n_bins: int = _N_BINS,
) -> list[go.Scatter3d]:
    """Cria traces 3D de arestas de montante com bins de cor Viridis.

    Divide as arestas em n_bins por valor de montante. Cada bin gera um
    go.Scatter3d com linhas da mesma cor e espessura proporcional ao peso.

    Args:
        edges: lista de dicionarios com campos x0/y0/z0/x1/y1/z1 e montante.
        n_bins: numero de bins de cor.

    Returns:
        Lista de go.Scatter3d representando arestas coloridas.
    """
    if not edges:
        return []

    weights = np.array([e["montante"] for e in edges], dtype=np.float64)
    w_min, w_max = float(weights.min()), float(weights.max())
    weights_norm = (weights - w_min) / (w_max - w_min) if w_max > w_min else np.full_like(weights, 0.5)

    bin_breaks = np.linspace(0.0, 1.0 + 1e-9, n_bins + 1)
    bin_indices = np.clip(np.digitize(weights_norm, bin_breaks) - 1, 0, n_bins - 1)

    bin_midpoints = [(i + 0.5) / n_bins for i in range(n_bins)]
    bin_colors: list[str] = [str(c) for c in pc.sample_colorscale(_COLORSCALE_MONTANTE, bin_midpoints)]

    traces: list[go.Scatter3d] = []
    for bin_i in range(n_bins):
        mask = np.where(bin_indices == bin_i)[0]
        if len(mask) == 0:
            continue
        x_coords: list[float | None] = []
        y_coords: list[float | None] = []
        z_coords: list[float | None] = []
        for idx in mask:
            e = edges[idx]
            x_coords += [e["x0"], e["x1"], None]
            y_coords += [e["y0"], e["y1"], None]
            z_coords += [e["z0"], e["z1"], None]

        color_val = (bin_i + 0.5) / n_bins
        traces.append(go.Scatter3d(
            x=x_coords, y=y_coords, z=z_coords,
            mode="lines",
            line={"color": bin_colors[bin_i], "width": 1.0 + 5.0 * color_val},
            opacity=0.45,
            name="Montante (R$)",
            legendgroup="montante",
            showlegend=(bin_i == n_bins - 1),
            hoverinfo="skip",
        ))

    return traces


def _render_figure_3d(
    graph_data: dict[str, Any],
    radical_map: dict[str, str],
) -> None:
    """Monta figura Plotly 3D com filtros JS e salva como HTML standalone.

    Serializa os dados completos do grafo em JSON embutido no HTML e injeta
    JavaScript que re-renderiza a figura ao aplicar os filtros de radical,
    area_depto, destino e montante minimo. Salva em OUTPUT_HTML.

    Args:
        graph_data: dicionario produzido por _build_graph_data.
        radical_map: mapeamento area_depto -> radical (nao utilizado diretamente,
            mantido para consistencia de assinatura com versoes anteriores).
    """
    nodes_area    = graph_data["nodes_area"]
    nodes_dest    = graph_data["nodes_dest"]
    nodes_radical = graph_data["nodes_radical"]
    edges         = graph_data["edges"]
    radical_colors: dict[str, str] = graph_data["radical_colors"]
    radicals = sorted(radical_colors.keys())

    traces: list[Any] = []
    traces += _make_edge_traces_3d(edges)

    if nodes_dest:
        traces.append(go.Scatter3d(
            x=[n["x"] for n in nodes_dest], y=[n["y"] for n in nodes_dest],
            z=[n["z"] for n in nodes_dest],
            mode="markers",
            marker={"size": 3, "color": "#4C78A8", "symbol": "diamond",
                    "opacity": 0.75, "line": {"width": 0.3, "color": "white"}},
            text=[n["label"] for n in nodes_dest],
            name="destino",
            hovertext=[f"<b>destino</b>: {n['label']}" for n in nodes_dest],
            hoverinfo="text",
        ))

    if nodes_area:
        traces.append(go.Scatter3d(
            x=[n["x"] for n in nodes_area], y=[n["y"] for n in nodes_area],
            z=[n["z"] for n in nodes_area],
            mode="markers+text",
            marker={"size": 9, "color": [n["color"] for n in nodes_area],
                    "opacity": 0.95, "line": {"width": 1, "color": "rgba(255,255,255,0.5)"}},
            text=[n["label"] for n in nodes_area],
            textfont={"size": 7, "color": "rgba(230,230,230,0.9)"},
            name="area_depto",
            hovertext=[
                f"<b>area_depto</b>: {n['label']}<br>Radical: {n['radical']}"
                for n in nodes_area
            ],
            hoverinfo="text",
        ))

    if nodes_radical:
        traces.append(go.Scatter3d(
            x=[n["x"] for n in nodes_radical], y=[n["y"] for n in nodes_radical],
            z=[n["z"] for n in nodes_radical],
            mode="markers+text",
            marker={"size": 14, "color": [n["color"] for n in nodes_radical],
                    "symbol": "diamond", "opacity": 1.0,
                    "line": {"width": 1.5, "color": "white"}},
            text=[n["label"] for n in nodes_radical],
            textfont={"size": 9, "color": "white"},
            name="Radical",
            hovertext=[f"<b>Radical</b>: {n['label']}" for n in nodes_radical],
            hoverinfo="text",
        ))

    n_nodes = len(nodes_area) + len(nodes_dest) + len(nodes_radical)

    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title={
                "text": (
                    f"Mapa de Relacionamentos 3D: area_depto x destino"
                    f"<br><sup>{n_nodes:,} nos . {len(edges):,} arestas . "
                    "linha solida = montante R$</sup>"
                ),
                "font": {"size": 15, "color": "white"},
            },
            showlegend=True,
            paper_bgcolor="#0f0f1a",
            scene={
                "xaxis": {"showgrid": False, "zeroline": False, "showticklabels": False,
                          "backgroundcolor": "#0f0f1a", "title": ""},
                "yaxis": {"showgrid": False, "zeroline": False, "showticklabels": False,
                          "backgroundcolor": "#0f0f1a", "title": ""},
                "zaxis": {"showgrid": False, "zeroline": False, "showticklabels": False,
                          "backgroundcolor": "#0f0f1a", "title": ""},
                "bgcolor": "#0f0f1a",
            },
            legend={"font": {"color": "white", "size": 10},
                    "bgcolor": "rgba(0,0,0,0.5)", "x": 0.01, "y": 0.99},
            font={"color": "white"},
            margin={"l": 0, "r": 0, "t": 90, "b": 0},
            height=920,
        ),
    )

    graph_json = json.dumps({
        "nodes_area":    nodes_area,
        "nodes_dest":    nodes_dest,
        "nodes_radical": nodes_radical,
        "edges":         edges,
        "radical_colors": radical_colors,
    }, ensure_ascii=False)

    all_areas_sorted = sorted({n["label"] for n in nodes_area})
    all_dests_sorted = sorted({n["label"] for n in nodes_dest})

    filter_html = _build_filter_html(
        radicals=radicals,
        all_areas=all_areas_sorted,
        all_dests=all_dests_sorted,
        radical_colors=radical_colors,
    )
    filter_js = _build_filter_js()

    plotly_div = fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id="graph3d",
        config={"responsive": True},
    )

    html_content = (
        "<!DOCTYPE html>\n"
        '<html lang="pt-br">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        "<title>Mapa de Relacionamentos 3D</title>\n"
        "<style>\n"
        "  body { background:#0f0f1a; color:#e0e0e0; font-family:sans-serif; margin:0; padding:0; }\n"
        "  #controls {\n"
        "    display:flex; flex-wrap:wrap; gap:12px; align-items:flex-end;\n"
        "    padding:12px 18px; background:rgba(255,255,255,0.05);\n"
        "    border-bottom:1px solid rgba(255,255,255,0.1);\n"
        "  }\n"
        "  .ctrl-group { display:flex; flex-direction:column; gap:4px; }\n"
        "  label { font-size:11px; color:#aaa; }\n"
        "  select, input[type=number] {\n"
        "    background:#1a1a2e; color:#e0e0e0; border:1px solid rgba(255,255,255,0.2);\n"
        "    border-radius:4px; padding:4px 8px; font-size:12px; min-width:160px;\n"
        "  }\n"
        "  select[multiple] { min-height:72px; }\n"
        "  button {\n"
        "    background:#3a7bd5; color:white; border:none; border-radius:4px;\n"
        "    padding:6px 16px; font-size:12px; cursor:pointer; align-self:flex-end;\n"
        "  }\n"
        "  button:hover { background:#2a5cb5; }\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        + filter_html + "\n"
        + plotly_div + "\n"
        "<script>\nconst _GRAPH_DATA = " + graph_json + ";\n"
        + filter_js + "\n"
        "</script>\n"
        "</body>\n"
        "</html>"
    )

    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html_content, encoding="utf-8")
    print(f"  HTML salvo em: {OUTPUT_HTML}")


def _build_filter_html(
    radicals: list[str],
    all_areas: list[str],
    all_dests: list[str],
    radical_colors: dict[str, str],
) -> str:
    """Constroi o bloco HTML dos controles de filtro da pagina.

    Args:
        radicals: lista ordenada de radicais disponiveis.
        all_areas: lista ordenada de area_depto disponiveis.
        all_dests: lista ordenada de destinos disponiveis.
        radical_colors: mapeamento radical -> cor hex.

    Returns:
        String HTML com o bloco de controles de filtro.
    """
    radical_opts = "\n".join(
        f'      <option value="{r}" style="color:{radical_colors.get(r, "#fff")}">{r}</option>'
        for r in radicals
    )
    area_opts = "\n".join(f'      <option value="{a}">{a}</option>' for a in all_areas)
    dest_opts = "\n".join(f'      <option value="{d}">{d}</option>' for d in all_dests)

    return (
        '<div id="controls">\n'
        '  <div class="ctrl-group">\n'
        '    <label>Radical (Ctrl+clique para multiplos)</label>\n'
        '    <select id="sel-radical" multiple size="5">\n'
        '      <option value="__ALL__" selected>-- todos --</option>\n'
        '      <option value="__NONE__">-- nenhum --</option>\n'
        + radical_opts + "\n"
        "    </select>\n"
        "  </div>\n"
        '  <div class="ctrl-group">\n'
        "    <label>area_depto (Ctrl+clique para multiplos)</label>\n"
        '    <select id="sel-area" multiple size="5">\n'
        '      <option value="__ALL__" selected>-- todas --</option>\n'
        '      <option value="__NONE__">-- nenhuma --</option>\n'
        + area_opts + "\n"
        "    </select>\n"
        "  </div>\n"
        '  <div class="ctrl-group">\n'
        "    <label>Destino (Ctrl+clique para multiplos)</label>\n"
        '    <select id="sel-dest" multiple size="5">\n'
        '      <option value="__ALL__" selected>-- todos --</option>\n'
        '      <option value="__NONE__">-- nenhum --</option>\n'
        + dest_opts + "\n"
        "    </select>\n"
        "  </div>\n"
        '  <div class="ctrl-group">\n'
        "    <label>Montante minimo (R$ MI)</label>\n"
        '    <input id="inp-montante" type="number" value="0" min="0" step="0.1" style="min-width:130px">\n'
        "  </div>\n"
        '  <button onclick="applyFilters()">Aplicar filtros</button>\n'
        '  <button onclick="resetFilters()">Limpar filtros</button>\n'
        "</div>"
    )


def _build_filter_js() -> str:
    """Retorna o bloco JavaScript que reimplementa os filtros sobre os dados do grafo.

    O JS le _GRAPH_DATA, aplica os filtros selecionados e atualiza os traces
    da figura Plotly via Plotly.react sem reconstruir o DOM.

    Returns:
        String com o codigo JS de filtro.
    """
    return r"""
function _selValues(id) {
  const sel = document.getElementById(id);
  const vals = Array.from(sel.selectedOptions).map(o => o.value);
  if (vals.includes('__ALL__') || vals.length === 0) return null;
  if (vals.includes('__NONE__')) return '__NONE__';
  return new Set(vals);
}

function _viridis(t) {
  const stops = [
    [68,1,84],[72,40,120],[62,83,160],[49,120,175],
    [38,153,181],[31,184,167],[102,205,131],[174,220,90],[253,231,37]
  ];
  t = Math.max(0, Math.min(1, t));
  const idx = t * (stops.length - 1);
  const lo = Math.floor(idx), hi = Math.min(lo + 1, stops.length - 1);
  const f = idx - lo;
  const r = Math.round(stops[lo][0] + f * (stops[hi][0] - stops[lo][0]));
  const g = Math.round(stops[lo][1] + f * (stops[hi][1] - stops[lo][1]));
  const b = Math.round(stops[lo][2] + f * (stops[hi][2] - stops[lo][2]));
  return 'rgb(' + r + ',' + g + ',' + b + ')';
}

function applyFilters() {
  const filtRadical = _selValues('sel-radical');
  const filtArea    = _selValues('sel-area');
  const filtDest    = _selValues('sel-dest');
  const minMontante = parseFloat(document.getElementById('inp-montante').value) || 0;

  // NONE em area ou destino remove todas as arestas (sem endpoint visivel)
  const showAreas    = filtArea    !== '__NONE__';
  const showDests    = filtDest    !== '__NONE__';
  const showRadicals = filtRadical !== '__NONE__';

  const { nodes_area, nodes_dest, nodes_radical, edges } = _GRAPH_DATA;

  const filtEdges = (!showAreas || !showDests) ? [] : edges.filter(e => {
    if (showRadicals && filtRadical && !filtRadical.has(e.radical)) return false;
    if (filtArea    instanceof Set && !filtArea.has(e.area))        return false;
    if (filtDest    instanceof Set && !filtDest.has(e.destino))     return false;
    if (e.montante < minMontante) return false;
    return true;
  });

  const visAreas    = new Set(filtEdges.map(e => e.area));
  const visDests    = new Set(filtEdges.map(e => e.destino));
  const visRadicals = new Set(filtEdges.map(e => e.radical));

  const N_BINS = 15;
  let wMin = Infinity, wMax = -Infinity;
  filtEdges.forEach(e => { wMin = Math.min(wMin, e.montante); wMax = Math.max(wMax, e.montante); });
  const wRange = wMax > wMin ? wMax - wMin : 1;

  const binBufs = Array.from({length: N_BINS}, () => ({x:[], y:[], z:[]}));
  filtEdges.forEach(e => {
    const t = (e.montante - wMin) / wRange;
    const bi = Math.min(Math.floor(t * N_BINS), N_BINS - 1);
    binBufs[bi].x.push(e.x0, e.x1, null);
    binBufs[bi].y.push(e.y0, e.y1, null);
    binBufs[bi].z.push(e.z0, e.z1, null);
  });

  const edgeTraces = binBufs.map((b, bi) => {
    const t = (bi + 0.5) / N_BINS;
    return {
      type:'scatter3d', mode:'lines',
      x:b.x, y:b.y, z:b.z,
      line:{color:_viridis(t), width: 1 + 5*t},
      opacity:0.45, name:'Montante (R$)', legendgroup:'montante',
      showlegend:(bi === N_BINS - 1), hoverinfo:'skip'
    };
  }).filter(t => t.x.length > 0);

  const fDests = showDests ? nodes_dest.filter(n => visDests.has(n.label)) : [];
  const destT = fDests.length ? [{
    type:'scatter3d', mode:'markers',
    x:fDests.map(n=>n.x), y:fDests.map(n=>n.y), z:fDests.map(n=>n.z),
    marker:{size:3, color:'#4C78A8', symbol:'diamond', opacity:0.75,
            line:{width:0.3, color:'white'}},
    text:fDests.map(n=>n.label), name:'destino',
    hovertext:fDests.map(n=>'<b>destino</b>: '+n.label), hoverinfo:'text'
  }] : [];

  const fAreas = showAreas ? nodes_area.filter(n => visAreas.has(n.label)) : [];
  const areaT = fAreas.length ? [{
    type:'scatter3d', mode:'markers+text',
    x:fAreas.map(n=>n.x), y:fAreas.map(n=>n.y), z:fAreas.map(n=>n.z),
    marker:{size:9, color:fAreas.map(n=>n.color), opacity:0.95,
            line:{width:1, color:'rgba(255,255,255,0.5)'}},
    text:fAreas.map(n=>n.label), textfont:{size:7, color:'rgba(230,230,230,0.9)'},
    name:'area_depto',
    hovertext:fAreas.map(n=>'<b>area_depto</b>: '+n.label+'<br>Radical: '+n.radical),
    hoverinfo:'text'
  }] : [];

  const fRads = showRadicals ? nodes_radical.filter(n => visRadicals.has(n.label)) : [];
  const radT = fRads.length ? [{
    type:'scatter3d', mode:'markers+text',
    x:fRads.map(n=>n.x), y:fRads.map(n=>n.y), z:fRads.map(n=>n.z),
    marker:{size:14, color:fRads.map(n=>n.color), symbol:'diamond', opacity:1.0,
            line:{width:1.5, color:'white'}},
    text:fRads.map(n=>n.label), textfont:{size:9, color:'white'},
    name:'Radical',
    hovertext:fRads.map(n=>'<b>Radical</b>: '+n.label), hoverinfo:'text'
  }] : [];

  const gd = document.getElementById('graph3d');
  Plotly.react(gd, [...edgeTraces, ...destT, ...areaT, ...radT], gd.layout);
}

function resetFilters() {
  ['sel-radical','sel-area','sel-dest'].forEach(id => {
    const sel = document.getElementById(id);
    Array.from(sel.options).forEach(o => { o.selected = o.value === '__ALL__'; });
  });
  document.getElementById('inp-montante').value = '0';
  applyFilters();
}
"""


if __name__ == "__main__":
    main()