"""Stage 03: train SimpleCNN, fit baselines, calibrate thresholds, verify on test.

Design choices:
* BCEWithLogitsLoss without pos_weight, so CNN probabilities stay calibrated for
  the reliability diagram; class imbalance is handled by choosing p* on the
  validation split instead of by reweighting the loss.
* Early stopping on validation loss; the test split is touched only once, after
  every model and threshold is frozen.
* Every model's test probabilities go to one file that 05_generate_plots.py
  reads, so tables and figures always describe the same holdout set.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import metrics
from .baselines import make_baselines
from .config import PipelineConfig
from .models import SimpleCNN, get_device, predict_proba, set_seed
from .patches import SPLITS, load_split, season_labels

MODEL_KEYS = {
    "Climatology": "climatology",
    "Pixel-fraction rule": "pixel_fraction",
    "Logistic (max, mean, ecc)": "logistic",
    "SimpleCNN": "cnn",
}


def load_splits(cfg: PipelineConfig) -> dict:
    data = {}
    for s in SPLITS:
        path = cfg.processed_dir / f"{s}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 02_process_physics.py first.")
        data[s] = load_split(path)
    return data


def _loader(X, y, batch_size, shuffle, seed):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32).unsqueeze(1),
                       torch.as_tensor(y, dtype=torch.float32).unsqueeze(1))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen, num_workers=0)


def train_cnn(Xtr, ytr, Xva, yva, cfg: PipelineConfig, device) -> tuple:
    """Train with early stopping on validation loss. Returns (model, history)."""
    set_seed(cfg.seed)
    model = SimpleCNN(cfg.patch_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    train_loader = _loader(Xtr, ytr, cfg.batch_size, True, cfg.seed)
    val_loader = _loader(Xva, yva, cfg.batch_size, False, cfg.seed)

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        tr = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr += loss.item() * len(xb)
        tr /= len(train_loader.dataset)

        model.eval()
        va = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va += criterion(model(xb), yb).item() * len(xb)
        va /= len(val_loader.dataset)

        history["epoch"].append(epoch)
        history["train_loss"].append(float(tr))
        history["val_loss"].append(float(va))
        flag = ""
        if va < best_loss - 1e-6:
            best_loss, best_epoch, bad = va, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = " *"
        else:
            bad += 1
        print(f"Epoch {epoch:3d}/{cfg.epochs} | train {tr:.4f} | val {va:.4f} | "
              f"{time.time() - t0:.1f}s{flag}")
        if bad >= cfg.patience:
            print(f"Early stopping: no val improvement for {cfg.patience} epochs")
            break

    if best_state is None:
        raise RuntimeError("Validation loss never became finite; training diverged")
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = float(best_loss)
    return model, history


def save_checkpoint(path, model, cfg, mean, std, history) -> None:
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "patch_size": int(cfg.patch_size),
        "x_mean": float(mean),
        "x_std": float(std),
        "history": history,
        "config": cfg.to_dict(),
    }, path)


def load_checkpoint(path, device="cpu") -> tuple:
    """Return (model, checkpoint dict). Safe with torch.load(weights_only=True)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = SimpleCNN(ckpt["patch_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def run_training(cfg: PipelineConfig) -> dict:
    data = load_splits(cfg)
    for s in SPLITS:
        d = data[s]
        print(f"{s:5s}: {len(d['y']):6d} patches, base rate {d['y'].mean():.3f}")
    assert data["train"]["X"].shape[1:] == (cfg.patch_size, cfg.patch_size), \
        "patch_size in config does not match processed data; re-run 02"

    # --- Baselines --------------------------------------------------------
    probs = {s: {} for s in SPLITS}
    scores = {s: {} for s in SPLITS}
    for b in make_baselines(cfg):
        b.fit(data["train"])
        for s in SPLITS:
            probs[s][b.name] = b.predict_proba(data[s])
            scores[s][b.name] = b.score(data[s])
        print(f"Fitted baseline: {b.name}")

    # --- SimpleCNN --------------------------------------------------------
    device = get_device(cfg.device)
    print(f"Training SimpleCNN on {device}")
    mean = float(data["train"]["X"].mean())
    std = float(data["train"]["X"].std()) or 1.0
    norm = {s: (data[s]["X"] - mean) / std for s in SPLITS}
    model, history = train_cnn(norm["train"], data["train"]["y"], norm["val"], data["val"]["y"],
                               cfg, device)
    save_checkpoint(cfg.checkpoint_path, model, cfg, mean, std, history)
    print(f"Saved {cfg.checkpoint_path} (best epoch {history['best_epoch']})")
    for s in SPLITS:
        p = predict_proba(model, norm[s], device)
        probs[s]["SimpleCNN"] = p
        scores[s]["SimpleCNN"] = p

    # --- Thresholds on validation, verification on test -------------------
    y_val, y_test = data["val"]["y"], data["test"]["y"]
    threshold_split = "val"
    if len(np.unique(y_val)) < 2:
        print("WARNING: validation split has one class; choosing p* on the training split")
        threshold_split = "train"
    y_thr = data[threshold_split]["y"]

    # BSS_ref reference: the climatology forecast fit on train
    p_ref = probs["test"]["Climatology"]
    records, thresholds = [], {}
    for name in MODEL_KEYS:
        thr = metrics.choose_threshold(y_thr, probs[threshold_split][name], cfg.threshold_method)
        thresholds[name] = thr
        records.append(metrics.evaluate(name, y_test, probs["test"][name], thr, scores["test"][name],
                                        p_ref=p_ref))

    # The old labeling rule applied literally: deterministic 0/1 at 10% coverage
    rule = (data["test"]["naive_frac"] >= cfg.naive_coverage).astype(float)
    legacy = metrics.evaluate("Pixel-fraction >= 10% (legacy rule, 0/1)", y_test, rule, 0.5,
                              data["test"]["naive_frac"], p_ref=p_ref)
    records.append(legacy)

    # Same thresholds, verified separately for each test cool season
    seasons = season_labels(data["test"]["time"])
    by_season = []
    for season in sorted(set(seasons)):
        sel = seasons == season
        for name in MODEL_KEYS:
            rec = metrics.evaluate(name, y_test[sel], probs["test"][name][sel], thresholds[name],
                                   scores["test"][name][sel], p_ref=p_ref[sel])
            by_season.append({"season": season, **rec})

    for r in records:
        for k, v in r.items():
            if isinstance(v, float) and k in ("brier", "auc"):
                assert np.isnan(v) or 0.0 <= v <= 1.0, f"{r['model']} {k}={v} out of range"

    # --- Save -------------------------------------------------------------
    out = {"y_test": y_test, "y_val": y_val, "time": data["test"]["time"],
           "lat": data["test"]["lat"], "lon": data["test"]["lon"],
           "naive_frac": data["test"]["naive_frac"]}
    for name, key in MODEL_KEYS.items():
        out[f"p_{key}"] = probs["test"][name]
        out[f"s_{key}"] = scores["test"][name]
        out[f"pval_{key}"] = probs["val"][name]
        out[f"thr_{key}"] = np.float64(thresholds[name])
    np.savez(cfg.results_dir / "test_predictions.npz", **out)

    summary = {
        "threshold_method": cfg.threshold_method,
        "threshold_split": threshold_split,
        "base_rate": {s: float(data[s]["y"].mean()) for s in SPLITS},
        "n_patches": {s: int(len(data[s]["y"])) for s in SPLITS},
        "device": str(device),
        "best_epoch": history["best_epoch"],
        "test": records,
        "test_by_season": by_season,
    }
    (cfg.results_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    table = metrics.format_table(records)
    season_table = metrics.format_table(by_season, metrics.SEASON_COLS)
    rates = ", ".join(f"{s} {data[s]['y'].mean():.3f}" for s in SPLITS)
    (cfg.results_dir / "metrics_table.md").write_text(
        f"Test split: {len(y_test)} patches. Base rates: {rates}. "
        f"p* chosen on {threshold_split} by {cfg.threshold_method}. "
        "BSS_test uses the test-sample climatology as reference; BSS_ref uses the "
        "climatology forecast fit on train.\n\n"
        f"{table}\n\n### By test season\n\n{season_table}\n")
    print("\n" + table)
    print("\nBy test season\n" + season_table)
    print(f"\nSaved metrics and predictions to {cfg.results_dir}")
    return summary
