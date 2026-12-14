"""Reference forecasts the CNN must beat, all fit on the training split only.

1. Climatology: constant p = ybar_train.
2. Pixel fraction (the old labeling rule): the fraction of native-grid pixels in
   the patch with IVT >= 250. The raw fraction is the ranking score (AUC); a
   one-feature logistic regression maps it to a probability (Brier, reliability).
3. Logistic regression on three hand-engineered patch summaries: max IVT,
   mean IVT, and the eccentricity of the largest IVT >= 250 object in the patch.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_STRUCTURE = np.ones((3, 3), dtype=bool)


def largest_object_eccentricity(ivt_patch: np.ndarray, threshold: float) -> float:
    """Moment eccentricity (pixel space) of the largest IVT >= threshold object; 0 if none."""
    labels, n = ndimage.label(ivt_patch >= threshold, structure=_STRUCTURE)
    if n == 0:
        return 0.0
    sizes = np.bincount(labels.ravel())[1:]
    rows, cols = np.nonzero(labels == (np.argmax(sizes) + 1))
    if len(rows) < 2:
        return 0.0
    cov = np.cov(np.vstack([rows, cols]).astype(float), bias=True) + np.eye(2) / 12.0
    l2, l1 = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(0.0, 1.0 - l2 / l1)))


def patch_features(X_log: np.ndarray, threshold: float) -> np.ndarray:
    """(N, 3) features [max IVT, mean IVT, eccentricity] from log1p(IVT) patches."""
    ivt = np.expm1(X_log.astype(np.float64))
    ecc = np.array([largest_object_eccentricity(p, threshold) for p in ivt])
    return np.column_stack([ivt.max(axis=(1, 2)), ivt.mean(axis=(1, 2)), ecc])


class Climatology:
    name = "Climatology"

    def fit(self, data: dict):
        self.p = float(np.mean(data["y"]))
        return self

    def predict_proba(self, data: dict) -> np.ndarray:
        return np.full(len(data["y"]), self.p)

    def score(self, data: dict) -> np.ndarray:
        return self.predict_proba(data)


class PixelFraction:
    name = "Pixel-fraction rule"

    def fit(self, data: dict):
        self.lr = LogisticRegression().fit(data["naive_frac"][:, None], data["y"])
        return self

    def predict_proba(self, data: dict) -> np.ndarray:
        return self.lr.predict_proba(data["naive_frac"][:, None])[:, 1]

    def score(self, data: dict) -> np.ndarray:
        return data["naive_frac"].astype(np.float64)


class FeatureLogistic:
    name = "Logistic (max, mean, ecc)"

    def __init__(self, threshold: float):
        self.threshold = threshold

    def _features(self, data: dict) -> np.ndarray:
        if "_features" not in data:
            data["_features"] = patch_features(data["X"], self.threshold)
        return data["_features"]

    def fit(self, data: dict):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(self._features(data), data["y"])
        return self

    def predict_proba(self, data: dict) -> np.ndarray:
        return self.model.predict_proba(self._features(data))[:, 1]

    def score(self, data: dict) -> np.ndarray:
        return self.predict_proba(data)


def make_baselines(cfg) -> list:
    return [Climatology(), PixelFraction(), FeatureLogistic(cfg.ivt_threshold)]
