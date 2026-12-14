"""Stage 04: attribution maps and their quantitative physical focus.

* Vanilla gradient |dlogit/dX| (kept to show the MaxPool checkerboard speckle).
* SmoothGrad: mean |gradient| over N noisy copies X + N(0, sigma^2), with
  sigma = noise_level * (max(X) - min(X)) per patch (Smilkov et al. 2017).
* Input x Gradient: |X * dlogit/dX| with X = log1p(IVT), so the reference
  input is "no moisture transport".
* Saliency Concentration Ratio over positive test patches:
      SCR = [sum_{M_AR} S / sum S] / [area(M_AR) / area(patch)]
  SCR = 1 means no preference for the AR; SCR >> 1 means sensitivity sits on it.
* Model-randomization check (Adebayo et al. 2018): the same maps from an
  untrained SimpleCNN, plus the Spearman rank correlation between the trained
  and random SmoothGrad maps (high correlation means the map reflects input
  structure rather than learned weights).
"""

from __future__ import annotations

import json

import numpy as np
import torch
from scipy.stats import spearmanr

from . import plotting
from .config import PipelineConfig
from .models import NormalizedModel, SimpleCNN, get_device, gradient_device, predict_proba, set_seed
from .patches import load_split
from .train import load_checkpoint


def _grad(model, x: torch.Tensor) -> torch.Tensor:
    x = x.detach().clone().requires_grad_(True)
    model(x).sum().backward()
    return x.grad.detach()


def attribution(model, X: np.ndarray, device, method: str, n_samples: int = 25,
                noise_level: float = 0.15, batch_size: int = 64, seed: int = 0) -> np.ndarray:
    """(N, H, W) non-negative attribution maps for raw log1p(IVT) patches X."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    maps = []
    for k in range(0, len(X), batch_size):
        x = torch.as_tensor(X[k:k + batch_size], dtype=torch.float32).unsqueeze(1)
        if method == "smoothgrad":
            span = (x.amax(dim=(1, 2, 3), keepdim=True) - x.amin(dim=(1, 2, 3), keepdim=True))
            sigma = noise_level * span.clamp_min(1e-6)
            acc = torch.zeros_like(x)
            for _ in range(n_samples):
                noisy = x + sigma * torch.randn(x.shape, generator=gen)
                acc += _grad(model, noisy.to(device)).abs().cpu()
            m = acc / n_samples
        elif method == "gradient":
            m = _grad(model, x.to(device)).abs().cpu()
        elif method == "input_x_gradient":
            m = (x * _grad(model, x.to(device)).cpu()).abs()
        else:
            raise ValueError(method)
        maps.append(m[:, 0].numpy())
    return np.concatenate(maps).astype(np.float64)


def saliency_concentration_ratio(S: np.ndarray, M: np.ndarray) -> np.ndarray:
    """SCR per patch for maps S (N, H, W) and AR-mask fractions M (N, H, W) in [0, 1]."""
    total = S.sum(axis=(1, 2))
    inside = (S * M).sum(axis=(1, 2))
    area = M.mean(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        scr = (inside / total) / area
    scr[(total <= 0) | (area <= 0)] = np.nan
    return scr


def _summary(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
            "frac_gt_1": float((x > 1).mean())}


def run_explain(cfg: PipelineConfig) -> dict:
    device = get_device(cfg.device)
    model, ckpt = load_checkpoint(cfg.checkpoint_path, device)
    trained = NormalizedModel(model, ckpt["x_mean"], ckpt["x_std"]).to(device)

    set_seed(cfg.seed + 1)
    random_net = SimpleCNN(ckpt["patch_size"]).to(device).eval()
    randomized = NormalizedModel(random_net, ckpt["x_mean"], ckpt["x_std"]).to(device)

    split = "test"
    d = load_split(cfg.processed_dir / "test.npz")
    if d["y"].sum() == 0:
        print("WARNING: no positive test patches; using validation positives")
        split = "val"
        d = load_split(cfg.processed_dir / "val.npz")
    pos = d["y"] == 1
    if not pos.any():
        raise ValueError("No positive patches available for saliency analysis")
    idx = np.flatnonzero(pos)
    n_pos = len(idx)
    if n_pos > cfg.max_saliency_patches:
        rng = np.random.default_rng(cfg.seed)
        idx = np.sort(rng.choice(idx, cfg.max_saliency_patches, replace=False))
    X, M = d["X"][idx], d["M"][idx]
    device = gradient_device(device, trained, X[:32])
    trained, randomized = trained.to(device), randomized.to(device)
    print(f"Attribution on {len(X)} of {n_pos} positive {split} patches ({device})")

    kw = dict(n_samples=cfg.smoothgrad_samples, noise_level=cfg.smoothgrad_noise, seed=cfg.seed)
    maps = {
        "gradient": attribution(trained, X, device, "gradient"),
        "smoothgrad": attribution(trained, X, device, "smoothgrad", **kw),
        "input_x_gradient": attribution(trained, X, device, "input_x_gradient"),
        "smoothgrad_random": attribution(randomized, X, device, "smoothgrad", **kw),
        "input_x_gradient_random": attribution(randomized, X, device, "input_x_gradient"),
    }
    for k, v in maps.items():
        assert np.isfinite(v).all(), f"{k}: {int((~np.isfinite(v)).any(axis=(1, 2)).sum())} non-finite maps"
    scr = {k: saliency_concentration_ratio(v, M) for k, v in maps.items()}
    finite = np.isfinite(scr["smoothgrad"]).mean()
    assert finite >= 0.99, f"only {finite:.1%} of SmoothGrad SCR values are finite"
    # A constant map (e.g. a saturated or dead network output) has no rank
    # correlation; record NaN, which _summary drops, instead of warning
    rank_corr = np.array([spearmanr(a.ravel(), b.ravel())[0] if np.ptp(a) > 0 and np.ptp(b) > 0
                          else np.nan
                          for a, b in zip(maps["smoothgrad"], maps["smoothgrad_random"])])

    result = {
        "split": split,
        "n_positive_patches": int(len(X)),
        "n_positive_patches_total": int(n_pos),
        "smoothgrad_samples": cfg.smoothgrad_samples,
        "smoothgrad_noise": cfg.smoothgrad_noise,
        "scr": {k: _summary(v) for k, v in scr.items()},
        "spearman_trained_vs_random_smoothgrad": _summary(rank_corr),
    }
    (cfg.results_dir / "saliency_metrics.json").write_text(json.dumps(result, indent=2))
    np.savez(cfg.results_dir / "saliency_scr.npz", **{f"scr_{k}": v for k, v in scr.items()},
             spearman=rank_corr)

    # Example patches spread across the CNN's confidence range
    with torch.no_grad():
        p = predict_proba(model, (X - ckpt["x_mean"]) / ckpt["x_std"], device)
    order = np.argsort(p)[::-1]
    n_ex = min(cfg.n_saliency_examples, len(X))
    pick = order[np.linspace(0, len(order) - 1, n_ex).astype(int)]
    plotting.plot_saliency_examples(X[pick], M[pick], {k: v[pick] for k, v in maps.items()},
                                    p[pick], cfg.figures_dir / "fig_saliency_examples.png")
    plotting.plot_scr_distribution(scr, cfg.figures_dir / "fig_saliency_scr.png")

    print("SCR (mean / median / fraction > 1):")
    for k, s in result["scr"].items():
        if s.get("n"):
            print(f"  {k:24s} {s['mean']:6.2f} / {s['median']:6.2f} / {s['frac_gt_1']:.2f}")
    sp = result["spearman_trained_vs_random_smoothgrad"]
    if sp.get("n"):
        print(f"Spearman(trained, random) SmoothGrad: median {sp['median']:.2f}")
    print(f"Saved saliency metrics to {cfg.results_dir}, figures to {cfg.figures_dir}")
    return result
