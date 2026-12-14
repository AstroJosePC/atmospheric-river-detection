"""SimpleCNN and device/seed utilities shared by training and explainability."""

from __future__ import annotations

import copy
import random
import warnings

import numpy as np
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Three Conv-ReLU-MaxPool blocks and a small dense head.

    Outputs a logit; apply torch.sigmoid for P(AR | patch). Keeping the sigmoid
    out of the module lets training use the numerically stable BCEWithLogitsLoss.
    """

    def __init__(self, patch_size: int = 64, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        side = patch_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * side * side, 64), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class NormalizedModel(nn.Module):
    """Wrap a model so it takes raw log1p(IVT) and standardizes internally.

    Used for attribution: gradients and Input x Gradient are then expressed with
    respect to the physical input, whose zero is "no moisture transport".
    """

    def __init__(self, model: nn.Module, mean: float, std: float):
        super().__init__()
        self.model = model
        self.mean = float(mean)
        self.std = float(std)

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device,
                  batch_size: int = 256) -> np.ndarray:
    """Sigmoid probabilities for an (N, H, W) array of already-standardized inputs."""
    model = model.to(device).eval()
    out = []
    for k in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[k:k + batch_size], dtype=torch.float32).unsqueeze(1).to(device)
        out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def input_gradients(model: nn.Module, X: np.ndarray, device) -> np.ndarray:
    """d(sum of outputs)/dX for an (N, H, W) batch, returned on the CPU."""
    model = model.to(device).eval()
    x = torch.as_tensor(X, dtype=torch.float32).unsqueeze(1).to(device).requires_grad_(True)
    model(x).sum().backward()
    return x.grad.detach().cpu().numpy()[:, 0].astype(np.float64)


def gradient_device(device, model: nn.Module, X_sample: np.ndarray, rtol: float = 1e-3,
                    grad_fn=None) -> torch.device:
    """Return `device` if its input gradients match the CPU's, else the CPU.

    Batched input gradients on Apple MPS came back NaN for all but every 16th
    sample in the first 13-winter stage-04 run, so every gradient-based method
    checks the device against the CPU on a small batch before trusting it.
    `grad_fn(model, X, device)` defaults to `input_gradients` (overridable for
    the self-check).
    """
    device = torch.device(device)
    if device.type == "cpu":
        return device
    grad_fn = grad_fn or input_gradients
    ref = grad_fn(copy.deepcopy(model).cpu(), X_sample, torch.device("cpu"))
    try:
        got = grad_fn(copy.deepcopy(model), X_sample, device)
    except Exception as exc:  # unsupported op on the device
        warnings.warn(f"Gradients failed on {device} ({exc}); using the CPU")
        return torch.device("cpu")
    scale = max(float(np.abs(ref).max()), 1e-12)
    ok = np.isfinite(got).all() and float(np.abs(got - ref).max()) <= rtol * scale
    if not ok:
        bad = int((~np.isfinite(got)).any(axis=(1, 2)).sum())
        off = int((np.abs(got - ref) > rtol * scale).any(axis=(1, 2)).sum())
        warnings.warn(f"Input gradients on {device} disagree with the CPU ({off} of "
                      f"{len(X_sample)} samples differ, {bad} non-finite); using the CPU for attribution")
        return torch.device("cpu")
    return device


def self_check_gradient_device() -> None:
    """A device whose gradients are corrupted must fall back to the CPU."""
    torch.manual_seed(0)
    model = SimpleCNN(16)
    X = np.random.default_rng(0).normal(size=(8, 16, 16))

    def corrupted(m, x, dev):
        g = input_gradients(m, x, torch.device("cpu"))
        g[1:] = np.nan
        return g

    fake = torch.device("meta")
    assert gradient_device(fake, model, X, grad_fn=corrupted).type == "cpu"
    assert gradient_device("cpu", model, X).type == "cpu"
    ok = lambda m, x, dev: input_gradients(m, x, torch.device("cpu"))
    assert gradient_device(fake, model, X, grad_fn=ok).type == "meta"
