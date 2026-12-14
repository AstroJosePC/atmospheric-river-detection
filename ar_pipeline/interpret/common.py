"""Shared helpers: data and model loading, activation hooks, outcomes, JSON output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..models import SimpleCNN, get_device, gradient_device, set_seed
from ..patches import SPLITS, load_split, window_starts
from ..train import load_checkpoint
from .config import InterpretConfig

# Named points inside SimpleCNN (module paths for forward hooks)
LAYERS = {
    "conv1": "features.1", "pool1": "features.2",     # 16 channels, 64 -> 32
    "conv2": "features.4", "pool2": "features.5",     # 32 channels, 32 -> 16
    "conv3": "features.7", "pool3": "features.8",     # 64 channels, 16 -> 8
    "hidden_pre": "classifier.1",                     # dense layer before ReLU (64)
    "hidden": "classifier.2",                         # after ReLU (64)
}
CONV_LAYERS = ("conv1", "conv2", "conv3")
POOL_LAYERS = ("pool1", "pool2", "pool3")
OUTCOMES = ("hit", "miss", "false_alarm", "correct_negative")


# --- Data ------------------------------------------------------------------
_SPLIT_CACHE: dict = {}


def load_data(icfg: InterpretConfig, split: str) -> dict:
    """Processed split of the analysed variant (cached per process)."""
    path = icfg.processed_dir / f"{split}.npz"
    key = str(path.resolve())
    if key not in _SPLIT_CACHE:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run 02_process_physics.py for this variant")
        _SPLIT_CACHE[key] = load_split(path)
    return _SPLIT_CACHE[key]


def train_data(icfg: InterpretConfig, split: str = "train") -> dict:
    """Train/val come from the primary processed data (identical in both variants)."""
    path = icfg.pipeline().processed_dir / f"{split}.npz"
    key = str(path.resolve())
    if key not in _SPLIT_CACHE:
        _SPLIT_CACHE[key] = load_split(path)
    return _SPLIT_CACHE[key]


def patch_positions(cfg, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Patch position index 0..(rows*cols - 1), north-west to south-east."""
    n, w, s, e = cfg.area
    ny = (int(round((n - s) / 0.25)) + 1) // cfg.coarsen_factor
    nx = (int(round((e - w) / 0.25)) + 1) // cfg.coarsen_factor
    rows = window_starts(ny, cfg.patch_size, cfg.stride)
    cols = window_starts(nx, cfg.patch_size, cfg.stride)
    r = np.searchsorted(rows, np.asarray(i))
    c = np.searchsorted(cols, np.asarray(j))
    assert np.all(np.asarray(rows)[np.clip(r, 0, len(rows) - 1)] == i), "unexpected patch rows"
    assert np.all(np.asarray(cols)[np.clip(c, 0, len(cols) - 1)] == j), "unexpected patch columns"
    return (r * len(cols) + c).astype(np.int8)


def outcome_labels(y: np.ndarray, p: np.ndarray, threshold: float) -> np.ndarray:
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(p) >= threshold
    out = np.empty(len(y), dtype=object)
    out[y & yhat] = "hit"
    out[y & ~yhat] = "miss"
    out[~y & yhat] = "false_alarm"
    out[~y & ~yhat] = "correct_negative"
    return out


# --- Models ----------------------------------------------------------------
def load_model(icfg: InterpretConfig, seed: int, device="cpu") -> tuple:
    """(SimpleCNN in eval mode, checkpoint dict) for one seed."""
    return load_checkpoint(icfg.checkpoint(seed), device)


def standardize(X: np.ndarray, ckpt: dict) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float32) - ckpt["x_mean"]) / ckpt["x_std"]).astype(np.float32)


def random_model(patch_size: int, seed: int) -> nn.Module:
    """Untrained SimpleCNN with PyTorch's default initialization (control network)."""
    set_seed(10_000 + int(seed))
    return SimpleCNN(patch_size).eval()


def forward_device(icfg: InterpretConfig) -> torch.device:
    return get_device(icfg.device)


def grad_device(icfg: InterpretConfig, model: nn.Module, Z_sample: np.ndarray) -> torch.device:
    """Device for gradient work, verified against the CPU (see models.gradient_device)."""
    return gradient_device(get_device(icfg.device), model, Z_sample[:32])


class Hooks:
    """Capture outputs of named modules: with Hooks(model, ["conv3"]) as h: model(x); h.out."""

    def __init__(self, model: nn.Module, names, keep_grad: bool = False):
        self.model, self.names, self.keep_grad = model, list(names), keep_grad
        self.out: dict = {}
        self._handles = []

    def __enter__(self):
        modules = dict(self.model.named_modules())
        for name in self.names:
            path = LAYERS.get(name, name)

            def hook(_m, _i, output, name=name):
                if self.keep_grad:
                    output.retain_grad()
                self.out[name] = output
            self._handles.append(modules[path].register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()


@torch.no_grad()
def logits(model: nn.Module, Z: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    model = model.to(device).eval()
    out = []
    for k in range(0, len(Z), batch_size):
        xb = torch.as_tensor(Z[k:k + batch_size], dtype=torch.float32).unsqueeze(1).to(device)
        out.append(model(xb)[:, 0].cpu().double().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


@torch.no_grad()
def activations(model: nn.Module, Z: np.ndarray, names, device, batch_size: int = 512,
                reduce=None) -> dict:
    """{name: array} of layer outputs for standardized patches Z (N, H, W).

    reduce(name, tensor) -> tensor optionally shrinks each batch (e.g. global
    pooling) before it is moved to the CPU, to keep memory bounded.
    """
    model = model.to(device).eval()
    acc = {n: [] for n in names}
    for k in range(0, len(Z), batch_size):
        xb = torch.as_tensor(Z[k:k + batch_size], dtype=torch.float32).unsqueeze(1).to(device)
        with Hooks(model, names) as h:
            model(xb)
        for n in names:
            t = h.out[n]
            if reduce is not None:
                t = reduce(n, t)
            acc[n].append(t.float().cpu().numpy())
    return {n: np.concatenate(v) for n, v in acc.items()}


def pooled(name: str, t: torch.Tensor) -> torch.Tensor:
    """Global average and max pooling of conv maps; dense layers pass through."""
    if t.dim() == 4:
        return torch.cat([t.mean(dim=(2, 3)), t.amax(dim=(2, 3))], dim=1)
    return t


# --- Output ----------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(_jsonable(obj), indent=2))
    print(f"Saved {path}")


def read_json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def update_hypotheses(icfg: InterpretConfig, entries: dict) -> None:
    """Merge hypothesis verdicts into <out_root>/hypotheses.json."""
    path = icfg.out_root / "hypotheses.json"
    current = read_json(path) or {}
    current.update(entries)
    write_json(path, current)


def stratified_subset(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Up to n indices with every label value represented as evenly as possible."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == v) for v in pd.unique(labels)]
    per = max(1, n // max(len(groups), 1))
    pick = []
    for g in groups:
        pick.append(rng.choice(g, min(per, len(g)), replace=False))
    idx = np.concatenate(pick) if pick else np.zeros(0, int)
    if len(idx) < n:
        rest = np.setdiff1d(np.arange(len(labels)), idx)
        idx = np.concatenate([idx, rng.choice(rest, min(n - len(idx), len(rest)), replace=False)])
    return np.sort(idx[:n])


__all__ = ["SPLITS", "LAYERS", "CONV_LAYERS", "POOL_LAYERS", "OUTCOMES", "load_data", "train_data",
           "patch_positions", "outcome_labels", "load_model", "standardize", "random_model",
           "forward_device", "grad_device", "Hooks", "logits", "sigmoid", "activations", "pooled",
           "write_json", "read_json", "update_hypotheses", "stratified_subset"]
