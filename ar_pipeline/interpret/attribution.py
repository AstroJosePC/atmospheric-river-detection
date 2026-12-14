"""Phase 4 attribution methods. Every map is (N, 64, 64), float64, on the patch grid.

All methods explain the logit of a bare SimpleCNN fed standardized input
z = (log1p(IVT) - mu) / sigma, except SmoothGrad, the vanilla gradient and
Input x Gradient, which reuse stage 04 (`saliency.attribution`) on the physical
input log1p(IVT) so their reference "zero" is no moisture transport.

* occlusion:       logit drop when a window is replaced by the training
                   climatology for that patch position and month (not zeros,
                   which would be a strong, unphysical "dry air" signal).
* ig_climatology / ig_low_ivt: Integrated Gradients from the climatological
                   field and from a uniform low-IVT field.
* lrp:             Zennit EpsilonPlusFlat (flat rule at conv1, so zero-valued
                   inputs still receive relevance; z+ in the conv blocks;
                   epsilon in the dense head), initial relevance = the logit.
* gradcam:         Grad-CAM on the block-3 pool output (8 x 8), upsampled.
* crp:             Concept Relevance Propagation (zennit-crp) conditioned on
                   one block-3 channel.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models import NormalizedModel
from ..saliency import attribution as stage04_attribution
from .common import Hooks, logits, train_data
from .config import InterpretConfig

SIGNED = {"occlusion", "ig_climatology", "ig_low_ivt", "lrp", "crp"}


# --- Reference fields -------------------------------------------------------
def climatology_X(icfg: InterpretConfig) -> dict:
    """Mean training log1p(IVT) patch per (position, month); position mean as fallback."""
    from .concepts import load_concepts
    tr = train_data(icfg, "train")
    con = load_concepts(icfg)
    ct = con[con["split"] == "train"].sort_values("row")
    pos, month = ct["pos"].to_numpy(int), ct["month"].to_numpy(int)
    out = {}
    for p in np.unique(pos):
        sel = pos == p
        out[(int(p), 0)] = tr["X"][sel].mean(axis=0)
        for m in np.unique(month[sel]):
            out[(int(p), int(m))] = tr["X"][sel & (month == m)].mean(axis=0)
    return out


def fill_fields(clim: dict, pos: np.ndarray, month: np.ndarray) -> np.ndarray:
    return np.stack([clim.get((int(p), int(m)), clim[(int(p), 0)]) for p, m in zip(pos, month)])


# --- Methods ----------------------------------------------------------------
def _grads(model, z: torch.Tensor) -> torch.Tensor:
    z = z.detach().clone().requires_grad_(True)
    model(z).sum().backward()
    return z.grad.detach()


def occlusion(model, Z: np.ndarray, Zfill: np.ndarray, window: int, stride: int, device,
              batch_size: int = 512) -> np.ndarray:
    N, P, _ = Z.shape
    base = logits(model, Z, device, batch_size)
    acc = np.zeros((N, P, P))
    cnt = np.zeros((P, P))
    starts = list(range(0, P - window + 1, stride))
    for r in starts:
        for c in starts:
            Zo = Z.copy()
            Zo[:, r:r + window, c:c + window] = Zfill[:, r:r + window, c:c + window]
            drop = base - logits(model, Zo, device, batch_size)
            acc[:, r:r + window, c:c + window] += drop[:, None, None]
            cnt[r:r + window, c:c + window] += 1
    return acc / np.maximum(cnt, 1)


def integrated_gradients(model, Z: np.ndarray, Zbase: np.ndarray, steps: int, device,
                         batch_size: int = 256) -> tuple:
    """(maps, completeness relative error per patch)."""
    model = model.to(device).eval()
    maps = []
    alphas = (np.arange(steps) + 0.5) / steps
    for k in range(0, len(Z), batch_size):
        x = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1)
        b = torch.as_tensor(Zbase[k:k + batch_size]).unsqueeze(1)
        g = torch.zeros_like(x)
        for a in alphas:
            g += _grads(model, (b + float(a) * (x - b)).to(device)).cpu()
        maps.append(((x - b) * g / steps)[:, 0].double().numpy())
    maps = np.concatenate(maps)
    delta = logits(model, Z, device) - logits(model, Zbase, device)
    err = np.abs(maps.sum(axis=(1, 2)) - delta) / np.maximum(np.abs(delta), 1e-2)
    return maps, err


def lrp(model, Z: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    from zennit.attribution import Gradient
    from zennit.composites import EpsilonPlusFlat
    model = model.to(device).eval()
    maps = []
    with Gradient(model=model, composite=EpsilonPlusFlat()) as attributor:
        for k in range(0, len(Z), batch_size):
            x = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1).to(device)
            _, rel = attributor(x, lambda out: out)
            maps.append(rel[:, 0].detach().cpu().double().numpy())
    return np.concatenate(maps)


def gradcam(model, Z: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    model = model.to(device).eval()
    P = Z.shape[-1]
    maps = []
    for k in range(0, len(Z), batch_size):
        x = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1).to(device)
        with Hooks(model, ["pool3"], keep_grad=True) as h:
            model(x).sum().backward()
        A = h.out["pool3"]
        w = A.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(P, P), mode="bilinear", align_corners=False)
        maps.append(cam[:, 0].detach().cpu().double().numpy())
        model.zero_grad(set_to_none=True)
    return np.concatenate(maps)


def crp(model, Z: np.ndarray, channel: int, device, layer: str = "features.6",
        batch_size: int = 128) -> np.ndarray:
    from crp.attribution import CondAttribution
    from zennit.composites import EpsilonPlusFlat
    model = model.to(device).eval()
    attr = CondAttribution(model, no_param_grad=True)
    comp = EpsilonPlusFlat()
    maps = []
    for k in range(0, len(Z), batch_size):
        x = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1).to(device).requires_grad_(True)
        res = attr(x, [{layer: [int(channel)], "y": [0]}], comp)
        maps.append(res.heatmap.detach().cpu().double().numpy())
    return np.concatenate(maps)


def compute(method: str, model, ckpt: dict, X: np.ndarray, Zfill: np.ndarray, icfg: InterpretConfig,
            device, seed: int = 0) -> np.ndarray:
    """One attribution method for raw log1p(IVT) patches X (fill = climatology in z units)."""
    Z = ((X - ckpt["x_mean"]) / ckpt["x_std"]).astype(np.float32)
    if method == "occlusion":
        return occlusion(model, Z, Zfill, icfg.occlusion_window, icfg.occlusion_stride, device,
                         icfg.batch_size)
    if method == "ig_climatology":
        return integrated_gradients(model, Z, Zfill, icfg.ig_steps, device)[0]
    if method == "ig_low_ivt":
        low = np.full_like(Z, (np.log1p(icfg.ig_low_ivt) - ckpt["x_mean"]) / ckpt["x_std"])
        return integrated_gradients(model, Z, low, icfg.ig_steps, device)[0]
    if method == "lrp":
        return lrp(model, Z, device)
    if method == "gradcam":
        return gradcam(model, Z, device)
    if method in ("smoothgrad", "gradient", "input_x_gradient"):
        wrapped = NormalizedModel(model, ckpt["x_mean"], ckpt["x_std"]).to(device)
        return stage04_attribution(wrapped, X.astype(np.float32), device, method,
                                   n_samples=icfg.smoothgrad_samples, noise_level=icfg.smoothgrad_noise,
                                   seed=seed)
    raise ValueError(method)


def self_check() -> None:
    """IG completeness, LRP finiteness, occlusion/Grad-CAM shapes on a toy network."""
    from ..models import SimpleCNN
    torch.manual_seed(0)
    model = SimpleCNN(16).eval()
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(6, 16, 16)).astype(np.float32)
    base = np.zeros_like(Z)
    _, err = integrated_gradients(model, Z, base, 256, torch.device("cpu"))
    assert np.median(err) < 0.01, f"IG completeness error {np.median(err):.3f}"
    R = lrp(model, Z, torch.device("cpu"))
    assert R.shape == Z.shape and np.isfinite(R).all()
    O = occlusion(model, Z, base, 4, 2, torch.device("cpu"))
    G = gradcam(model, Z, torch.device("cpu"))
    assert O.shape == G.shape == Z.shape and np.isfinite(O).all() and (G >= 0).all()
    C = crp(model, Z, 3, torch.device("cpu"))
    assert C.shape == Z.shape and np.isfinite(C).all()
