"""
Fusión de Rangos Recíprocos (RRF — Reciprocal Rank Fusion) y métricas
de priorización para el pipeline de cumplimiento normativo.

Implementa:
  - RRF (Ecuación 12 de la tesis): combina severity_g_eval,
    faithfulness y context_coverage.
  - Curvas de Ganancia Acumulada (G@k%) por regla.
  - Curva de Lift (Lift@k%) por regla.
  - AUROC sobre puntuaciones de severidad.

Fuente metodológica:
  Uribe Cano, M.S. (2026). Universidad EAFIT. §3.8.3 y §5.5.
  Cormack et al. (2009). RRF. ACM SIGIR.

Dependencias:
  pip install pandas>=2.2.0 numpy>=1.26.0 scikit-learn>=1.4.0
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


# ===========================================================================
# 1. Fusión de Rangos Recíprocos (RRF)
# Ecuación 12: RRF(i) = Σ_{m=1}^{M} 1 / (k + r_m(i))
# ===========================================================================

def compute_rrf_scores(
    scores_dict: dict[str, Sequence[float]],
    k: int = 60,
    ascending: list[bool] | None = None,
) -> np.ndarray:
    """
    Calcula puntuaciones RRF a partir de múltiples señales de ranking.

    Parámetros
    ----------
    scores_dict : dict {nombre_métrica: lista_de_puntuaciones}.
                  En la tesis se usan:
                    "severity_g_eval"         (mayor = más severo = mejor rankeado)
                    "ragas_faithfulness"      (mayor = mejor)
                    "ragas_context_coverage"  (mayor = mejor)
    k           : constante de suavizado (k=60, estándar de Cormack et al.).
    ascending   : lista de bool por métrica. False = mayor puntaje = mejor rango.
                  Por defecto todos descendentes (mayor = rango 1).

    Retorna
    -------
    Array con puntuación RRF para cada observación. Mayor = mayor prioridad.
    """
    metric_names = list(scores_dict.keys())
    M = len(metric_names)
    n = len(list(scores_dict.values())[0])

    if ascending is None:
        ascending = [False] * M  # por defecto: mayor score = mejor rango

    rrf = np.zeros(n)

    for m_idx, (name, scores) in enumerate(scores_dict.items()):
        scores_arr = np.array(scores, dtype=float)

        # Manejar NaN: llevar al peor rango
        nan_mask = np.isnan(scores_arr)
        scores_arr[nan_mask] = -np.inf if not ascending[m_idx] else np.inf

        # Asignar rangos (rango 1 = mejor)
        asc = ascending[m_idx]
        order = np.argsort(scores_arr) if asc else np.argsort(-scores_arr)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, n + 1)

        # Contribución RRF del clasificador m
        rrf += 1.0 / (k + ranks)

    return rrf


def rank_by_rrf(
    df: pd.DataFrame,
    score_cols: list[str],
    k: int = 60,
    ascending: list[bool] | None = None,
) -> pd.DataFrame:
    """
    Añade columna 'rrf_score' y 'rrf_rank' al DataFrame.

    Parámetros
    ----------
    df         : DataFrame con columnas de puntuaciones y metadatos.
    score_cols : lista de columnas a fusionar (e.g., ["severity_score",
                 "faithfulness", "context_coverage"]).
    k          : constante RRF.

    Retorna
    -------
    DataFrame ordenado por rrf_rank (1 = mayor prioridad).
    """
    scores_dict = {col: df[col].values for col in score_cols}
    rrf_scores = compute_rrf_scores(scores_dict, k=k, ascending=ascending)
    df = df.copy()
    df["rrf_score"] = rrf_scores
    df["rrf_rank"] = df["rrf_score"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("rrf_rank").reset_index(drop=True)


# ===========================================================================
# 2. Métricas de priorización: Ganancia Acumulada y Lift
# ===========================================================================

def compute_gain_at_k(
    y_true: Sequence[int],
    rrf_scores: Sequence[float],
    top_pct: float = 0.10,
) -> float:
    """
    Calcula G@k% — fracción de infracciones reales capturadas en el
    primer k% del ranking RRF.

    G@k% = |infracciones en top-k%| / |total infracciones|

    Parámetros
    ----------
    y_true    : etiquetas verdaderas (1=infracción).
    rrf_scores: puntuaciones RRF (mayor = mayor prioridad).
    top_pct   : fracción del ranking a inspeccionar (0.10 = 10%).

    Retorna
    -------
    G@k% ∈ [0, 1].
    """
    y_true = np.array(y_true)
    rrf_scores = np.array(rrf_scores)
    n = len(y_true)
    top_k = max(1, int(np.ceil(n * top_pct)))

    # Ordenar por RRF descendente
    order = np.argsort(-rrf_scores)
    top_labels = y_true[order[:top_k]]

    total_infractions = y_true.sum()
    if total_infractions == 0:
        return 0.0

    return top_labels.sum() / total_infractions


def compute_lift_at_k(
    y_true: Sequence[int],
    rrf_scores: Sequence[float],
    top_pct: float = 0.10,
) -> float:
    """
    Calcula Lift@k% = (G@k%) / top_pct.

    Un lift de 5.86 significa que el ranking es ~5.86× mejor que aleatorio.
    Resultado reportado en la tesis: Lift@10% = 5.86X (§5.5).
    """
    g_at_k = compute_gain_at_k(y_true, rrf_scores, top_pct)
    return g_at_k / top_pct if top_pct > 0 else 0.0


def compute_gain_curve(
    y_true: Sequence[int],
    rrf_scores: Sequence[float],
    n_points: int = 50,
) -> pd.DataFrame:
    """
    Genera la curva de ganancia acumulada completa para visualización.

    Retorna
    -------
    DataFrame con columnas: pct_inspected, gain, lift, random_gain.
    """
    y_true = np.array(y_true)
    rrf_scores = np.array(rrf_scores)
    n = len(y_true)
    total_pos = y_true.sum()

    order = np.argsort(-rrf_scores)
    y_sorted = y_true[order]

    pcts = np.linspace(0, 1, n_points + 1)
    records = []
    for pct in pcts:
        top_k = max(1, int(np.ceil(n * pct))) if pct > 0 else 0
        gain = y_sorted[:top_k].sum() / total_pos if total_pos > 0 else 0.0
        lift = gain / pct if pct > 0 else 0.0
        records.append({
            "pct_inspected": pct,
            "gain":          gain,
            "lift":          lift,
            "random_gain":   pct,   # línea aleatoria: diagonal
        })

    return pd.DataFrame(records)


def compute_prioritization_metrics_by_rule(
    df: pd.DataFrame,
    rule_col: str = "rule_id",
    true_col: str = "label",
    rrf_col: str = "rrf_score",
    severity_col: str = "severity_score",
    review_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """
    Calcula G@10%, G@20% y AUROC por regla, replicando la Tabla 6 de la tesis.

    Parámetros
    ----------
    df                 : DataFrame con columnas de resultados.
    review_thresholds  : umbrales de revisión en fracción (defecto [0.10, 0.20]).

    Retorna
    -------
    DataFrame equivalente a la Tabla 6.
    """
    if review_thresholds is None:
        review_thresholds = [0.10, 0.20]

    rules = sorted(df[rule_col].unique())
    rows = []

    for rule in rules:
        mask = df[rule_col] == rule
        sub = df[mask]
        y_true = sub[true_col].values
        rrf_scores = sub[rrf_col].values

        row = {
            "Regla": rule,
            "Infracciones": int(y_true.sum()),
        }

        for pct in review_thresholds:
            gain = compute_gain_at_k(y_true, rrf_scores, pct)
            row[f"G@{int(pct*100)}%"] = f"{gain*100:.1f}%"

        # AUROC sobre puntuaciones de severidad
        if severity_col in sub.columns:
            sev = sub[severity_col].values
            valid = ~np.isnan(sev)
            if valid.sum() > 0 and y_true[valid].sum() > 0:
                try:
                    auroc = roc_auc_score(y_true[valid], sev[valid])
                except ValueError:
                    auroc = float("nan")
            else:
                auroc = float("nan")
            row["AUROC"] = auroc
        else:
            row["AUROC"] = float("nan")

        rows.append(row)

    # Agregado global
    y_all = df[true_col].values
    rrf_all = df[rrf_col].values
    row_all = {"Regla": "TODAS", "Infracciones": int(y_all.sum())}
    for pct in review_thresholds:
        gain = compute_gain_at_k(y_all, rrf_all, pct)
        row_all[f"G@{int(pct*100)}%"] = f"{gain*100:.1f}%"
    if severity_col in df.columns:
        sev_all = df[severity_col].values
        valid_all = ~np.isnan(sev_all)
        try:
            row_all["AUROC"] = roc_auc_score(y_all[valid_all], sev_all[valid_all])
        except ValueError:
            row_all["AUROC"] = float("nan")
    rows.append(row_all)

    return pd.DataFrame(rows)


# ===========================================================================
# EJECUCIÓN DE EJEMPLO
# ===========================================================================

if __name__ == "__main__":
    configure_logging()
    np.random.seed(42)
    n = 643
    rules = [f"R{i}" for i in range(1, 11)]

    # Datos sintéticos (no corresponden a clientes reales)
    records = []
    for rule in rules:
        prev = 0.17
        y_true = np.random.binomial(1, prev, n)
        # Simular puntuaciones correlacionadas con la etiqueta real
        severity = np.where(
            y_true == 1,
            np.random.uniform(3.0, 5.0, n),
            np.random.uniform(1.0, 3.0, n),
        )
        faithfulness = np.where(
            y_true == 1,
            np.random.uniform(0.7, 1.0, n),
            np.random.uniform(0.4, 0.9, n),
        )
        context_coverage = np.where(
            y_true == 1,
            np.random.uniform(0.7, 1.0, n),
            np.random.uniform(0.5, 0.95, n),
        )
        for yt, sev, faith, cc in zip(y_true, severity, faithfulness, context_coverage):
            records.append({
                "rule_id": rule,
                "label": int(yt),
                "severity_score": sev,
                "faithfulness": faith,
                "context_coverage": cc,
            })

    df = pd.DataFrame(records)

    # Calcular RRF
    score_cols = ["severity_score", "faithfulness", "context_coverage"]
    df_ranked = rank_by_rrf(df, score_cols=score_cols, k=60)

    # Métricas de priorización por regla
    metrics_df = compute_prioritization_metrics_by_rule(
        df_ranked,
        rule_col="rule_id",
        true_col="label",
        rrf_col="rrf_score",
        severity_col="severity_score",
    )

    logger.info("=== Métricas de priorización RRF por regla ===")
    logger.info("%s", metrics_df.to_string(index=False))

    # Curva de ganancia agregada
    y_all = df_ranked["label"].values
    rrf_all = df_ranked["rrf_score"].values
    gain_curve = compute_gain_curve(y_all, rrf_all)
    g10 = compute_gain_at_k(y_all, rrf_all, 0.10)
    g20 = compute_gain_at_k(y_all, rrf_all, 0.20)
    lift10 = compute_lift_at_k(y_all, rrf_all, 0.10)
    logger.info(
        "G@10%% = %.1f%%  |  G@20%% = %.1f%%  |  Lift@10%% = %.2fX",
        g10 * 100,
        g20 * 100,
        lift10,
    )
    logger.info("(Resultados reportados en la tesis: G@10%%=58.6%%, G@20%%=99.2%%, Lift@10%%=5.86X)")
