from __future__ import annotations

import argparse
import importlib
import math
from typing import Any

import pandas as pd

from helpers import get_general_logger, _format_brl_series
from outcome_reader import (
    ENSEMBLE_MODELS,
    OUTPUT_DIR,
    _find_latest_model_output,
    _load_output_rows_and_no_doc_counts,
    _load_score_baseline,
    _sorted_models_by_source_file,
)

_CONFIG_MODEL_CONST: dict[str, str | None] = {
    "iqr":               None,
    "isoforest":         "ISOFOR_CONTAMINATION",
    "lof":               "LOF_CONTAMINATION",
    "autoencoder":       None,
    "tcnautoencoder":    None,
    "ecod":              "ECOD_CONTAMINATION",
    "hbos":              "HBOS_CONTAMINATION",
    "copod":             "COPOD_CONTAMINATION",
    "benfordregression": "BENFORDREGRESSION_CONTAMINATION",
    "kdeadaptive":       "KDEADAPTIVE_CONTAMINATION",
    "eif":               "EIF_CONTAMINATION",
    "knn":               "KNN_CONTAMINATION",
    "fastabod":          "FABOD_CONTAMINATION",
    "mcd":               "MCD_CONTAMINATION",
    "gmm":               "GMM_CONTAMINATION",
}


def main() -> None:
    """Executa o fluxo principal deste modulo."""
    logger = get_general_logger(__file__)
    parser = argparse.ArgumentParser(
        description=(
            "Calcula metricas de confiabilidade por modelo (unicidade, P(FP|Alerta), Wi_Score) "
            "e salva output/probabilidades.csv."
        )
    )
    parser.add_argument(
        "--only-prints",
        action="store_true",
        default=False,
        help="Exibe apenas os prints sem salvar arquivos.",
    )
    parser.add_argument(
        "--phi",
        type=float,
        default=0.25,
        help="Fator de conversao P(E|A) para calibragem cega do k (padrao: 0.25).",
    )
    parser.add_argument(
        "--min-voters",
        type=int,
        default=5,
        help="Numero minimo de modelos votantes no k cego (padrao: 5).",
    )
    args = parser.parse_args()

    # ── Baseline ────────────────────────────────────────────────────────────────
    total_score_rows, no_doc_total_counts, _score_df = _load_score_baseline()
    total_unique_no_doc = int(len(no_doc_total_counts))

    # ── Config ──────────────────────────────────────────────────────────────────
    config_contamination = _load_config_contamination()

    models = _sorted_models_by_source_file(ENSEMBLE_MODELS)
    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    atypical_vote_by_model: dict[str, pd.Series] = {}
    raw: list[dict[str, Any]] = []

    missing_outputs: list[str] = []

    # ── 1a passagem: estatisticas por modelo + cobertura acumulada por voto ─────
    for spec in models:
        try:
            output_path = _find_latest_model_output(spec.model_name)
            atypical_rows, model_no_doc_counts, _ = _load_output_rows_and_no_doc_counts(output_path)
        except FileNotFoundError:
            output_path = None
            atypical_rows = 0
            model_no_doc_counts = pd.Series(dtype="int64")
            missing_outputs.append(spec.model_name)

        atyp_pct = atypical_rows / total_score_rows if total_score_rows > 0 else 0.0
        unique_no_doc = int(len(model_no_doc_counts))
        unique_no_doc_pct = unique_no_doc / total_unique_no_doc if total_unique_no_doc > 0 else 0.0

        aligned = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        atypical_vote = aligned.gt(0)
        atypical_vote_by_model[spec.model_name] = atypical_vote
        coverage_by_model = coverage_by_model.add(
            atypical_vote.astype("int16"), fill_value=0
        ).astype("int16")

        cfg_contam = config_contamination.get(spec.model_name)
        from_config = cfg_contam is not None
        contamination = cfg_contam if from_config else atyp_pct

        raw.append(
            {
                "model":            spec.model_name,
                "output_file":      output_path.name if output_path is not None else "(ausente)",
                "atypical_rows":    atypical_rows,
                "atyp_pct":         atyp_pct,
                "unique_no_doc":    unique_no_doc,
                "unique_no_doc_pct":unique_no_doc_pct,
                "contamination":    contamination,
                "from_config":      from_config,
            }
        )

    # ── Métricas globais ─────────────────────────────────────────────────────────
    pct_k2 = (
        float((coverage_by_model >= 2).sum()) / total_unique_no_doc
        if total_unique_no_doc > 0
        else 0.0
    )
    c_real = sum(d["contamination"] for d in raw) / len(raw) if raw else 0.0

    # ── 2ª passagem: unicidade / P(FP) / Wi / Peso ──────────────────────────────
    for d in raw:
        fa = atypical_vote_by_model[d["model"]]
        total_alerts = int(fa.sum())
        exclusive = int((fa & (coverage_by_model == 1)).sum())

        d["unicidade"] = exclusive / total_alerts if total_alerts > 0 else 0.0
        d["pfp"] = max(0.0, 1.0 - c_real / d["atyp_pct"]) if d["atyp_pct"] > 1e-12 else 1.0
        d["wi_score"] = (
            min(1.0, pct_k2 / d["unique_no_doc_pct"])
            if d["unique_no_doc_pct"] > 1e-12
            else 0.0
        )
        d["peso_k"] = 1.0 - d["wi_score"]

    # ── k para confiança ────────────────────────────────────────────────────────
    wi_list = [d["wi_score"] for d in raw]
    k_99   = _compute_k_for_confidence(wi_list, 0.01)
    k_9999 = _compute_k_for_confidence(wi_list, 0.0001)

    phi = _clamp01(float(args.phi))
    min_voters = max(1, int(args.min_voters))
    positive_p_err = [d["peso_k"] for d in raw if d["peso_k"] > 0.0]
    has_positive_weight = len(positive_p_err) > 0
    avg_p_err = sum(positive_p_err) / len(positive_p_err) if has_positive_weight else 0.0
    k_blind_99 = _compute_dynamic_blind_k(avg_p_err, phi, 0.01, min_voters)
    k_blind_9999 = _compute_dynamic_blind_k(avg_p_err, phi, 0.0001, min_voters)

    # ── Print ────────────────────────────────────────────────────────────────────
    COL: dict[str, int] = {
        "modelo":        20,
        "reg atipicos":  14,
        "%":              9,
        "no_docs":       12,
        "% no_docs":     10,
        "contamination": 14,
        "unicidade":     10,
        "P(FP|Alerta)":  13,
        "Wi_Score":      10,
        "Peso em K":     10,
    }
    total_width = sum(COL.values()) + 3 * len(COL) + 1

    display_rows: list[dict[str, str]] = []
    for d in raw:
        contam_str = f"{d['contamination']:.4f}" + ("" if d["from_config"] else "*")
        display_rows.append(
            {
                "modelo":        d["model"],
                "reg atipicos":  f"{int(d['atypical_rows']):,}",
                "%":             f"{d['atyp_pct'] * 100:.4f}%",
                "no_docs":       f"{int(d['unique_no_doc']):,}",
                "% no_docs":     f"{d['unique_no_doc_pct'] * 100:.2f}%",
                "contamination": contam_str,
                "unicidade":     f"{d['unicidade'] * 100:.2f}%",
                "P(FP|Alerta)":  f"{d['pfp'] * 100:.2f}%",
                "Wi_Score":      f"{d['wi_score'] * 100:.2f}%",
                "Peso em K":     f"{d['peso_k'] * 100:.2f}%",
            }
        )

    print("=" * total_width)
    print("PROBABILIDADES - METRICAS DE CONFIABILIDADE POR MODELO")
    print("=" * total_width)
    print(
        f"Total de registros no PAINEL_FIT : {total_score_rows:,}  |  "
        f"Total de no_doc unicos: {total_unique_no_doc:,}  |  "
        f"C_real (media contaminacoes): {c_real * 100:.4f}%  |  "
        f"pct_k2: {pct_k2 * 100:.4f}%"
    )
    print(f"Modelos listados: {len(raw):,}/{len(models):,}")
    if missing_outputs:
        logger.warning("Saidas ausentes (usados zeros): %s", ", ".join(sorted(missing_outputs)))
    print("* Contamination nao configurado: valor assumido = % de atipicos do modelo")
    print("* Wi_Score e a chance estimada do modelo estar correto; Peso em K e a chance estimada de estar errado")
    print()

    _print_table(display_rows, COL)

    print()
    if has_positive_weight:
        print(
            f"k cego (phi={phi:.2f}, min_voters={min_voters}) para 99%    = {k_blind_99:2d} modelo(s)  "
            f"[log(0.01/phi)/log(P_err_medio)]"
        )
        print(
            f"k cego (phi={phi:.2f}, min_voters={min_voters}) para 99.99% = {k_blind_9999:2d} modelo(s)  "
            f"[log(0.0001/phi)/log(P_err_medio)]"
        )
    else:
        logger.warning("k cego nao aplicavel: nenhum modelo com Peso em K > 0 para calibragem dinamica")

    # ── Salvar CSV ───────────────────────────────────────────────────────────────
    if not args.only_prints:
        csv_rows = []
        for d in raw:
            contam_str = f"{d['contamination']:.6f}" + ("" if d["from_config"] else "*")
            csv_rows.append(
                {
                    "modelo":          d["model"],
                    "reg_atipicos":    int(d["atypical_rows"]),
                    "pct_atipicos":    round(d["atyp_pct"] * 100, 6),
                    "no_docs_atipicos":int(d["unique_no_doc"]),
                    "pct_no_docs":     round(d["unique_no_doc_pct"] * 100, 4),
                    "contamination":   contam_str,
                    "unicidade":       round(d["unicidade"] * 100, 4),
                    "p_fp_alerta":     round(d["pfp"] * 100, 4),
                    "wi_score_pct":    round(d["wi_score"] * 100, 4),
                    "peso_em_k_pct":   round(d["peso_k"] * 100, 4),
                }
            )

        df = pd.DataFrame(csv_rows)
        for col in [
            "pct_atipicos",
            "pct_no_docs",
            "unicidade",
            "p_fp_alerta",
            "wi_score_pct",
            "peso_em_k_pct",
        ]:
            if col in df.columns:
                df[col] = _format_brl_series(df[col])
        out_path = OUTPUT_DIR / "probabilidades.csv"
        df.to_csv(out_path, sep=";", encoding="utf-8", index=False)

        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write("\n")
            fh.write(
                f"NOTA;C_real (media contaminacoes) = {c_real * 100:.4f}%"
                f" | pct_k2 = {pct_k2 * 100:.4f}%\n"
            )
            fh.write(f"NOTA;k para confianca 99%    = {k_99} modelo(s)\n")
            fh.write(f"NOTA;k para confianca 99.99% = {k_9999} modelo(s)\n")
            if has_positive_weight:
                fh.write(
                    f"NOTA;P_err_medio (somente modelos com Peso em K > 0) = {avg_p_err * 100:.4f}% | phi = {phi:.4f} | min_voters = {min_voters}\n"
                )
                fh.write(
                    f"NOTA;k cego para confianca 99%    = {k_blind_99} modelo(s)\n"
                )
                fh.write(
                    f"NOTA;k cego para confianca 99.99% = {k_blind_9999} modelo(s)\n"
                )
            else:
                fh.write(
                    "NOTA;k cego nao aplicavel: nenhum modelo com Peso em K > 0 para calibragem dinamica\n"
                )
            fh.write(
                "NOTA;* Contamination nao configurado: valor assumido = % atipicos do modelo\n"
            )
            fh.write(
                "NOTA;Wi_Score e a chance estimada do modelo estar correto; Peso em K e a chance estimada de estar errado\n"
            )

        print()
        print(f"Salvo em: {out_path}")
# ── Helpers ──────────────────────────────────────────────────────────────────


def _load_config_contamination() -> dict[str, float | None]:
    """Retorna {model_name: contamination} lendo constantes do modulo config.py."""
    result: dict[str, float | None] = {spec.model_name: None for spec in ENSEMBLE_MODELS}

    config_module = importlib.import_module("config")
    for spec in ENSEMBLE_MODELS:
        const_name = _CONFIG_MODEL_CONST.get(spec.model_name)
        if const_name is None:
            result[spec.model_name] = None
            continue
        raw = getattr(config_module, const_name, None)
        if isinstance(raw, bool) or raw is None:
            result[spec.model_name] = None
            continue
        if isinstance(raw, int | float):
            result[spec.model_name] = float(raw)

    return result


def _compute_k_for_confidence(wi_scores: list[float], threshold: float) -> int:
    """Calcula o menor `k` que reduz a probabilidade de erro abaixo de `threshold`.

    Ordena os escores `wi` (interpretados como probabilidade de acerto de cada
    votante) em ordem decrescente e acumula `product = prod(1 - wi)`, parando
    quando `product < threshold`. Equivale a quantos votantes do topo precisam
    concordar para garantir confianca >= `1 - threshold` sob independencia.

    Args:
        wi_scores: Lista de escores `wi` em [0, 1] (um por modelo/voto).
        threshold: Limiar superior tolerado para a probabilidade conjunta de erro.

    Returns:
        Inteiro `k` >= 1 com o numero minimo de votantes; quando nenhum subset
        atinge o threshold, retorna `len(wi_scores)`.
    """
    sorted_wi = sorted(wi_scores, reverse=True)
    product = 1.0
    for k, wi in enumerate(sorted_wi, 1):
        product *= max(0.0, 1.0 - wi)
        if product < threshold:
            return k
    return len(sorted_wi)


def _clamp01(value: float) -> float:
    """Restringe `value` ao intervalo fechado [0, 1].

    Util para sanitizar probabilidades vindas de fontes externas (config,
    serializacao JSON) antes de operacoes que exigem dominio probabilistico
    valido. Converte para `float` antes do clip para tolerar `int`/`Decimal`.

    Args:
        value: Valor numerico a ser confinado.

    Returns:
        `float` em [0.0, 1.0].
    """
    return min(1.0, max(0.0, float(value)))


def _compute_dynamic_blind_k(avg_p_err: float, phi: float, target_error: float, min_voters: int) -> int:
    """Calcula `k` dinamico no regime cego (sem rotulos) usando taxa de erro media.

    Resolve `phi * p_err^k <= target_error` para o menor `k` inteiro, onde
    `p_err` e a taxa media de erro dos votantes e `phi` modula o impacto da
    saida positiva. Aplica salvaguardas: piso de votantes, clamp em [0, 1]
    para `p_err`/`phi`, e fallback para `min_voters` quando o calculo nao e
    finito (e.g. `p_err == 0` ou divisao por zero em `log`).

    Args:
        avg_p_err: Estimativa media de erro dos votantes (em [0, 1]).
        phi: Fator de modulacao do alvo de erro (em [0, 1]).
        target_error: Limite superior desejado para a probabilidade de erro.
        min_voters: Piso minimo de votantes a retornar.

    Returns:
        Inteiro `k` >= `min_voters`.
    """
    p_err = _clamp01(avg_p_err)
    phi = _clamp01(phi)
    min_voters = max(1, int(min_voters))
    if p_err <= 0.0:
        return min_voters
    if p_err >= 1.0:
        return min_voters

    numerator = target_error / max(phi, 1e-12)
    if numerator <= 0.0:
        return min_voters

    raw_k = math.log(numerator) / math.log(p_err)
    if not math.isfinite(raw_k):
        return min_voters
    return max(min_voters, int(math.ceil(raw_k)))


def _print_table(rows: list[dict[str, str]], col_widths: dict[str, int]) -> None:
    """Executa print table."""
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths.values()) + "+"
    hdr = "| " + " | ".join(k.center(w) for k, w in col_widths.items()) + " |"
    print(sep)
    print(hdr)
    print(sep.replace("-", "="))
    for row in rows:
        cells = []
        for col, w in col_widths.items():
            val = row.get(col, "")
            cells.append(val.ljust(w) if col == "modelo" else val.rjust(w))
        print("| " + " | ".join(cells) + " |")
    print(sep)


if __name__ == "__main__":
    main()

