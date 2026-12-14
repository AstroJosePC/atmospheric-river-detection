"""Probabilistic and categorical verification in the style used by EMC/WPC.

Probabilistic: ROC AUC, Brier score BS, and two Brier skill scores:
BSS_test = 1 - BS / [ybar(1 - ybar)] against the test sample's own climatology
(a reference no forecaster knows in advance), and BSS_ref = 1 - BS / BS_ref
against the climatology forecast fit on the training split (the operational
reference). Under a train/test base-rate shift the two differ, and the gap
measures how much skill is lost to miscalibration rather than discrimination.
Categorical (2 x 2 contingency table at a calibrated threshold p*):
POD (hit rate), FAR (false alarm ratio), POFD (false detection rate),
CSI (threat score), ETS (equitable threat score, CSI corrected for hits expected
by chance), frequency bias, F1 and accuracy.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def brier_scores(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    bs = float(brier_score_loss(y, p)) if len(y) else float("nan")
    ybar = float(y.mean())
    bs_clim = ybar * (1.0 - ybar)
    return {"brier": bs, "brier_clim": bs_clim, "bss": 1.0 - _div(bs, bs_clim)}


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")


def choose_threshold(y: np.ndarray, p: np.ndarray, method: str = "youden") -> float:
    """Probability cutoff maximizing Youden's J (TPR - FPR) or F1 on (y, p)."""
    if len(np.unique(y)) < 2:
        return 0.5
    if method == "f1":
        prec, rec, thr = precision_recall_curve(y, p)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        return float(thr[int(np.argmax(f1))])
    fpr, tpr, thr = roc_curve(y, p)
    finite = np.isfinite(thr)
    j = (tpr - fpr)[finite]
    return float(thr[finite][int(np.argmax(j))])


def contingency(y: np.ndarray, yhat: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(yhat).astype(bool)
    tp = int((y & yhat).sum())
    fp = int((~y & yhat).sum())
    fn = int((y & ~yhat).sum())
    tn = int((~y & ~yhat).sum())
    hits_random = (tp + fp) * (tp + fn) / max(tp + fp + fn + tn, 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pod": _div(tp, tp + fn),
        "far": _div(fp, tp + fp),
        "pofd": _div(fp, fp + tn),
        "csi": _div(tp, tp + fp + fn),
        "ets": _div(tp - hits_random, tp + fp + fn - hits_random),
        "freq_bias": _div(tp + fp, tp + fn),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "accuracy": _div(tp + tn, tp + tn + fp + fn),
    }


def evaluate(name: str, y_test: np.ndarray, p_test: np.ndarray, threshold: float,
             score_test: np.ndarray | None = None, p_ref: np.ndarray | None = None) -> dict:
    """Full verification record for one model on the test split.

    p_ref: reference forecast (train climatology) for BSS_ref; omitted -> NaN.
    """
    score = p_test if score_test is None else score_test
    rec = {"model": name, "threshold": float(threshold), "auc": roc_auc(y_test, score),
           "n": int(len(y_test)), "base_rate": float(np.mean(y_test)) if len(y_test) else float("nan")}
    rec.update(brier_scores(y_test, p_test))
    bs_ref = float(brier_score_loss(y_test, p_ref)) if p_ref is not None and len(y_test) else float("nan")
    rec.update(bs_ref=bs_ref, bss_ref=1.0 - _div(rec["brier"], bs_ref))
    rec.update(contingency(y_test, np.asarray(p_test) >= threshold))
    return rec


TABLE_COLS = [("model", "Model", "{}"), ("auc", "AUC", "{:.3f}"), ("brier", "BS", "{:.4f}"),
              ("bss", "BSS_test", "{:+.3f}"), ("bss_ref", "BSS_ref", "{:+.3f}"),
              ("threshold", "p*", "{:.3f}"), ("pod", "POD", "{:.3f}"),
              ("far", "FAR", "{:.3f}"), ("csi", "CSI", "{:.3f}"), ("ets", "ETS", "{:.3f}"),
              ("f1", "F1", "{:.3f}"),
              ("freq_bias", "Bias", "{:.2f}"), ("tp", "TP", "{}"), ("fp", "FP", "{}"),
              ("fn", "FN", "{}"), ("tn", "TN", "{}")]
SEASON_COLS = [("season", "Season", "{}"), ("model", "Model", "{}"), ("n", "N", "{}"),
               ("base_rate", "Base", "{:.3f}"), ("auc", "AUC", "{:.3f}"),
               ("brier", "BS", "{:.4f}"), ("bss", "BSS_test", "{:+.3f}"),
               ("bss_ref", "BSS_ref", "{:+.3f}")]


def format_table(records: list, cols: list = TABLE_COLS) -> str:
    lines = ["| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "|".join([":---"] + [":---:"] * (len(cols) - 1)) + "|"]
    for r in records:
        cells = []
        for key, _, fmt in cols:
            v = r.get(key)
            cells.append("n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
