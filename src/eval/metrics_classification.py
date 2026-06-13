"""
Métricas de clasificación binaria para detección de infracciones
regulatorias, desagregadas por regla (R1–R10) y en agregado.

Métricas implementadas (§4.5 y Tabla 5 de la tesis):
  - Precision, Recall, F1-macro, Accuracy
  - Specificity (True Negative Rate)
  - Balanced Accuracy
  - AUROC (sobre puntuaciones continuas de severidad G-Eval)
  - Cohen's Kappa (consistencia intra-anotador, Ecuaciones 14–17)

Fuente metodológica:
  Uribe Cano, M.S. (2026). Universidad EAFIT.

Dependencias:
  pip install scikit-learn>=1.4.0 pandas>=2.2.0 numpy>=1.26.0
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

from src.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


# ===========================================================================
# 1. Métricas de clasificación por regla y en agregado
# ===========================================================================

def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
    rule_id: str = "ALL",
    pos_label: int = 1,
) -> dict:
    """
    Calcula el conjunto completo de métricas de clasificación binaria.

    Parámetros
    ----------
    y_true   : etiquetas verdaderas (1=infracción, 0=no infracción).
    y_pred   : predicciones binarias del sistema.
    y_score  : puntuaciones continuas (severidad G-Eval) para AUROC.
               Si None, AUROC no se calcula.
    rule_id  : identificador de la regla (e.g., "R1", "ALL").
    pos_label: clase positiva (infracción = 1).

    Retorna
    -------
    Dict con todas las métricas reportadas en Tabla 5 de la tesis.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)     # Sensibilidad / TPR
    f1_macro  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    accuracy  = accuracy_score(y_true, y_pred)
    bal_acc   = balanced_accuracy_score(y_true, y_pred)

    # Especificidad = TNR = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Infracciones totales en el conjunto
    n_infractions = int(y_true.sum())
    n_total = len(y_true)

    result = {
        "rule_id":        rule_id,
        "n_total":        n_total,
        "n_infractions":  n_infractions,
        "prevalence":     n_infractions / n_total if n_total > 0 else 0.0,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "precision":      precision,
        "recall":         recall,
        "specificity":    specificity,
        "f1_macro":       f1_macro,
        "accuracy":       accuracy,
        "balanced_accuracy": bal_acc,
    }

    if y_score is not None:
        y_score = np.array(y_score)
        try:
            auroc = roc_auc_score(y_true, y_score)
        except ValueError:
            auroc = float("nan")
        result["auroc"] = auroc

    return result


def compute_metrics_by_rule(
    df: pd.DataFrame,
    rule_col: str = "rule_id",
    true_col: str = "label",
    pred_col: str = "verdict_binary",
    score_col: str | None = "severity_score",
) -> pd.DataFrame:
    """
    Calcula métricas de clasificación por regla y en agregado,
    replicando la estructura de la Tabla 5 de la tesis.

    Parámetros
    ----------
    df       : DataFrame con columnas [rule_id, label, verdict_binary,
                                        severity_score (opcional)].
    rule_col : columna con el identificador de regla (R1–R10).
    true_col : columna con la etiqueta verdadera (1/0).
    pred_col : columna con el veredicto binario del sistema (1/0).
    score_col: columna con puntuación continua para AUROC. Puede ser None.

    Retorna
    -------
    DataFrame con una fila por regla + fila "TODAS" (agregado macro).
    """
    rules = sorted(df[rule_col].unique())
    rows = []

    for rule in rules:
        mask = df[rule_col] == rule
        y_true = df.loc[mask, true_col].values
        y_pred = df.loc[mask, pred_col].values
        y_score = df.loc[mask, score_col].values if score_col else None
        row = compute_classification_metrics(y_true, y_pred, y_score, rule_id=rule)
        rows.append(row)

    # Agregado sobre todas las reglas (macro)
    y_true_all = df[true_col].values
    y_pred_all = df[pred_col].values
    y_score_all = df[score_col].values if score_col else None
    row_all = compute_classification_metrics(
        y_true_all, y_pred_all, y_score_all, rule_id="TODAS"
    )
    rows.append(row_all)

    result_df = pd.DataFrame(rows)
    col_order = [
        "rule_id", "n_infractions", "f1_macro", "accuracy",
        "precision", "recall", "specificity", "balanced_accuracy",
    ]
    if score_col:
        col_order.append("auroc")
    existing = [c for c in col_order if c in result_df.columns]
    return result_df[existing + [c for c in result_df.columns if c not in existing]]


# ===========================================================================
# 2. Cohen's Kappa — consistencia intra-anotador (Ecuaciones 14–17)
# ===========================================================================

def compute_cohen_kappa(
    y_round1: Sequence[int],
    y_round2: Sequence[int],
    bootstrap_n: int = 1000,
    ci_level: float = 0.95,
    random_state: int | None = None,
) -> dict:
    """
    Calcula el coeficiente κ de Cohen para dos rondas de anotación binaria.

    Ecuaciones de la tesis:
      Contingencia (Ec. 14):  matriz 2×2  [a b; c d]
      P_o (Ec. 15):           (a + d) / N
      P_e (Ec. 16):           [(a+b)(a+c) + (c+d)(b+d)] / N²
      κ   (Ec. 17):           (P_o - P_e) / (1 - P_e)

    Parámetros
    ----------
    y_round1    : etiquetas de la primera ronda de anotación.
    y_round2    : etiquetas de la segunda ronda (mismo especialista).
    bootstrap_n : número de muestras bootstrap para el IC.
    ci_level    : nivel de confianza del intervalo (defecto: 0.95).
    random_state: semilla para reproducibilidad del bootstrap.

    Retorna
    -------
    Dict con kappa, observed_agreement, expected_agreement,
    contingency_table, bootstrap_ci.
    """
    y1 = np.array(y_round1)
    y2 = np.array(y_round2)
    assert y1.shape == y2.shape, "Las dos rondas deben tener el mismo tamaño."
    N = len(y1)

    # Contingencia (Ec. 14)
    a = int(np.sum((y1 == 1) & (y2 == 1)))  # infracción en ambas rondas
    b = int(np.sum((y1 == 1) & (y2 == 0)))  # discordancia
    c = int(np.sum((y1 == 0) & (y2 == 1)))  # discordancia
    d = int(np.sum((y1 == 0) & (y2 == 0)))  # no infracción en ambas

    # Acuerdo observado P_o (Ec. 15)
    P_o = (a + d) / N

    # Acuerdo esperado por azar P_e (Ec. 16)
    P_e = ((a + b) * (a + c) + (c + d) * (b + d)) / (N ** 2)

    # κ de Cohen (Ec. 17)
    kappa = (P_o - P_e) / (1 - P_e) if (1 - P_e) != 0 else 0.0

    # Bootstrap IC
    rng = np.random.default_rng(random_state)
    kappa_samples = []
    for _ in range(bootstrap_n):
        idx = rng.integers(0, N, size=N)
        y1_b, y2_b = y1[idx], y2[idx]
        a_b = int(np.sum((y1_b == 1) & (y2_b == 1)))
        b_b = int(np.sum((y1_b == 1) & (y2_b == 0)))
        c_b = int(np.sum((y1_b == 0) & (y2_b == 1)))
        d_b = int(np.sum((y1_b == 0) & (y2_b == 0)))
        N_b = len(y1_b)
        P_o_b = (a_b + d_b) / N_b
        P_e_b = ((a_b + b_b) * (a_b + c_b) + (c_b + d_b) * (b_b + d_b)) / (N_b ** 2)
        k_b = (P_o_b - P_e_b) / (1 - P_e_b) if (1 - P_e_b) != 0 else 0.0
        kappa_samples.append(k_b)

    alpha = 1 - ci_level
    ci_low  = float(np.percentile(kappa_samples, 100 * alpha / 2))
    ci_high = float(np.percentile(kappa_samples, 100 * (1 - alpha / 2)))

    return {
        "kappa":               kappa,
        "observed_agreement":  P_o,
        "expected_agreement":  P_e,
        "contingency_table":   {"a": a, "b": b, "c": c, "d": d, "N": N},
        "bootstrap_ci":        (ci_low, ci_high),
        "ci_level":            ci_level,
        "bootstrap_n":         bootstrap_n,
    }


def compute_kappa_by_rule(
    df: pd.DataFrame,
    rule_col: str = "rule_id",
    round1_col: str = "label_round1",
    round2_col: str = "label_round2",
    bootstrap_n: int = 1000,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """
    Calcula κ de Cohen por regla y en agregado (Tabla 7 de la tesis).

    Parámetros
    ----------
    df          : DataFrame con columnas [rule_id, label_round1, label_round2].
    rule_col    : columna con identificador de regla.
    round1_col  : columna con etiquetas primera ronda.
    round2_col  : columna con etiquetas segunda ronda.

    Retorna
    -------
    DataFrame con pares, positivos, negativos, acuerdo observado y κ por regla.
    """
    rows = []
    for rule in sorted(df[rule_col].unique()):
        mask = df[rule_col] == rule
        sub = df[mask]
        result = compute_cohen_kappa(
            sub[round1_col].values, sub[round2_col].values,
            bootstrap_n=bootstrap_n, random_state=random_state,
        )
        rows.append({
            "Regla":             rule,
            "Pares":             result["contingency_table"]["N"],
            "Positivos":         result["contingency_table"]["a"] + result["contingency_table"]["b"],
            "Negativos":         result["contingency_table"]["c"] + result["contingency_table"]["d"],
            "Acuerdo observado": result["observed_agreement"],
            "κ":                 result["kappa"],
            "IC_95_low":         result["bootstrap_ci"][0],
            "IC_95_high":        result["bootstrap_ci"][1],
        })

    # Agregado global
    result_global = compute_cohen_kappa(
        df[round1_col].values, df[round2_col].values,
        bootstrap_n=bootstrap_n, random_state=random_state,
    )
    rows.append({
        "Regla":             "Global",
        "Pares":             result_global["contingency_table"]["N"],
        "Positivos":         result_global["contingency_table"]["a"] + result_global["contingency_table"]["b"],
        "Negativos":         result_global["contingency_table"]["c"] + result_global["contingency_table"]["d"],
        "Acuerdo observado": result_global["observed_agreement"],
        "κ":                 result_global["kappa"],
        "IC_95_low":         result_global["bootstrap_ci"][0],
        "IC_95_high":        result_global["bootstrap_ci"][1],
    })

    return pd.DataFrame(rows)


# ===========================================================================
# EJECUCIÓN DE EJEMPLO
# ===========================================================================

if __name__ == "__main__":
    configure_logging()
    np.random.seed(42)
    n = 643
    n_rules = 10
    rules = [f"R{i}" for i in range(1, n_rules + 1)]

    # Datos sintéticos (no corresponden a clientes reales)
    records = []
    for rule in rules:
        prev = 0.17  # prevalencia ~17%
        y_true = np.random.binomial(1, prev, n).tolist()
        y_pred = [1 if (t == 1 and np.random.rand() < 0.90) or
                       (t == 0 and np.random.rand() < 0.05) else 0
                  for t in y_true]
        score = [np.random.uniform(3.5, 5.0) if t == 1
                 else np.random.uniform(1.0, 2.5)
                 for t in y_true]
        for yt, yp, ys in zip(y_true, y_pred, score):
            records.append({"rule_id": rule, "label": yt,
                             "verdict_binary": yp, "severity_score": ys})

    df = pd.DataFrame(records)
    metrics_df = compute_metrics_by_rule(df)
    logger.info("=== Métricas de clasificación por regla ===")
    cols = ["rule_id", "n_infractions", "f1_macro", "recall",
            "precision", "specificity", "balanced_accuracy"]
    logger.info("%s", metrics_df[[c for c in cols if c in metrics_df.columns]].to_string(index=False))

    # --- Cohen's Kappa ---
    y1 = np.random.binomial(1, 0.17, 500)
    y2 = np.where(np.random.rand(500) < 0.05, 1 - y1, y1)  # ~5% discordancia
    kappa_result = compute_cohen_kappa(y1, y2, random_state=42)
    logger.info("=== Cohen's κ (global) ===")
    logger.info(
        "  κ = %.3f  P_o = %.3f  IC 95%% = [%.3f, %.3f]",
        kappa_result["kappa"],
        kappa_result["observed_agreement"],
        kappa_result["bootstrap_ci"][0],
        kappa_result["bootstrap_ci"][1],
    )
