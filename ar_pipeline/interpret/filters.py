"""Phase 1: read the first convolutional layer exactly.

Conv1 acts on z = (log1p(IVT) - mu) / sigma and is followed by a ReLU. On a
locally uniform field the pre-activation of filter k is (sum w_k) z + b_k, so a
filter with sum w_k > 0 switches on above

    z* = -b_k / sum w_k,   u* = mu + sigma z*,   IVT* = expm1(u*)

and one with sum w_k < 0 switches on *below* IVT* (a dryness detector). Each
3x3 kernel is split into its level part (mean) and a zero-sum spatial part; the
spatial part is matched against steerable edge, ridge and spot templates.
Geographic angles: degrees counter-clockwise from east, with patch row 0 at the
northern edge (latitude descends down the rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .. import metrics
from ..baselines import FeatureLogistic
from . import plots
from .common import load_model, update_hypotheses, write_json
from .config import InterpretConfig

_DY, _DX = np.mgrid[1:-2:-1, -1:2]          # dy positive north, dx positive east (3x3)
ANGLE_STEP = 5


def _unit(t: np.ndarray) -> np.ndarray:
    t = t - t.mean()
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


def templates() -> dict:
    """{family: (angles, (n_angles, 3, 3) zero-mean unit-norm templates)}."""
    g = np.exp(-(_DX ** 2 + _DY ** 2) / 2.0)
    out = {}
    ang = np.arange(0, 360, ANGLE_STEP)
    # Edge: IVT increases toward direction theta
    out["edge"] = (ang, np.stack([_unit((_DX * np.cos(np.deg2rad(a)) + _DY * np.sin(np.deg2rad(a))) * g)
                                  for a in ang]))
    ang_r = np.arange(0, 180, ANGLE_STEP)
    # Ridge: bright line running along direction phi (profile across it is 1 - t^2)
    ridge = []
    for a in ang_r:
        nx, ny = -np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a))
        t = _DX * nx + _DY * ny
        ridge.append(_unit((1.0 - t ** 2) * g))
    out["ridge"] = (ang_r, np.stack(ridge))
    r2 = _DX ** 2 + _DY ** 2
    out["spot"] = (np.array([0]), _unit((1.0 - r2 / 2.0) * g)[None])
    return out


def classify_spatial(w0: np.ndarray, tmpl: dict) -> dict:
    """Best-matching family, polarity and orientation of a zero-sum 3x3 kernel."""
    n = np.linalg.norm(w0)
    if n == 0:
        return {"family": "none", "corr": 0.0, "orientation_deg": float("nan"), "polarity": ""}
    v = w0.ravel() / n
    best = {"corr": -1.0}
    for fam, (angles, T) in tmpl.items():
        c = T.reshape(len(T), -1) @ v
        k = int(np.argmax(np.abs(c)))
        if abs(c[k]) > best["corr"]:
            if fam == "edge":
                ang = angles[k] if c[k] > 0 else (angles[k] + 180) % 360
                pol = "rising"
            else:
                ang = angles[k]
                pol = "bright" if c[k] > 0 else "dark"
            best = {"family": fam, "corr": float(abs(c[k])), "orientation_deg": float(ang), "polarity": pol}
    if best["family"] == "spot":
        best["orientation_deg"] = float("nan")
    return best


def filter_table(model, ckpt: dict, icfg: InterpretConfig, seed: int) -> pd.DataFrame:
    W = model.features[0].weight.detach().cpu().numpy()[:, 0].astype(np.float64)
    b = model.features[0].bias.detach().cpu().numpy().astype(np.float64)
    mu, sigma = float(ckpt["x_mean"]), float(ckpt["x_std"])
    tmpl = templates()
    rows = []
    for k in range(W.shape[0]):
        w = W[k]
        sw = float(w.sum())
        level_index = abs(sw) / float(np.abs(w).sum())
        kind = ("level" if level_index >= icfg.level_index_level else
                "mixed" if level_index >= icfg.level_index_mixed else "spatial")
        if sw != 0:
            z_star = -b[k] / sw
            u_star = mu + sigma * z_star
            ivt_star = float(np.expm1(u_star)) if u_star > np.log1p(0) else 0.0
        else:
            z_star = u_star = ivt_star = float("nan")
        sp = classify_spatial(w - w.mean(), tmpl)
        rows.append({"seed": seed, "filter": k, "sum_w": sw, "bias": float(b[k]),
                     "level_index": level_index, "kind": kind,
                     "z_star": float(z_star), "u_star": float(u_star), "ivt_star": ivt_star,
                     "polarity_level": "on_above" if sw > 0 else "on_below",
                     "always_on_uniform": bool(sw > 0 and ivt_star == 0.0),
                     "spatial_family": sp["family"], "spatial_corr": sp["corr"],
                     "spatial_orientation_deg": sp["orientation_deg"], "spatial_polarity": sp["polarity"],
                     "spatial_norm": float(np.linalg.norm(w - w.mean()))})
    return pd.DataFrame(rows)


# --- Idealized drives -------------------------------------------------------
def _conv1_center(model, ivt_fields: np.ndarray, ckpt: dict) -> np.ndarray:
    """ReLU(conv1) response at the centre pixel for (N, H, W) IVT fields -> (N, 16)."""
    z = (np.log1p(np.clip(ivt_fields, 0, None)) - ckpt["x_mean"]) / ckpt["x_std"]
    x = torch.as_tensor(z, dtype=torch.float32).unsqueeze(1)
    conv = model.features[0].cpu()
    with torch.no_grad():
        out = F.relu(conv(x))
    c = ivt_fields.shape[-1] // 2
    return out[:, :, c, c].double().numpy()


def drives(model, ckpt: dict, table: pd.DataFrame, size: int = 15) -> dict:
    """Uniform-level, step-edge and Gaussian-ridge responses; check against the closed form."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy = cx = size // 2
    dx, dy = xx - cx, -(yy - cy)
    levels = np.arange(0.0, 2001.0, 1.0)
    uni = _conv1_center(model, np.broadcast_to(levels[:, None, None], (len(levels), size, size)).copy(),
                        ckpt)
    checks = []
    for _, r in table.iterrows():
        k = int(r["filter"])
        on = uni[:, k] > 0
        if r["sum_w"] > 0 and 1.0 < r["ivt_star"] < 1999.0:
            emp = levels[np.argmax(on)] if on.any() else np.nan
            checks.append(abs(emp - r["ivt_star"]))
        elif r["sum_w"] < 0 and 1.0 < r["ivt_star"] < 1999.0:
            emp = levels[np.argmax(~on)] if (~on).any() else np.nan
            checks.append(abs(emp - r["ivt_star"]))
    if checks:
        assert np.nanmax(checks) <= 1.0 + 1e-6, f"closed-form IVT* off by {np.nanmax(checks):.2f}"

    angles = np.arange(0, 360, 15)
    edge = np.stack([np.where(dx * np.cos(np.deg2rad(a)) + dy * np.sin(np.deg2rad(a)) > 0, 500.0, 100.0)
                     for a in angles])
    edge_resp = _conv1_center(model, edge, ckpt)                       # (n_angles, 16)
    r_angles = np.arange(0, 180, 15)
    halfwidths = np.array([1.0, 2.0, 3.0, 4.0, 6.0])                    # deg (0.5 deg pixels)
    ridge_resp = np.zeros((len(halfwidths), len(r_angles), table.shape[0]))
    for h, hw in enumerate(halfwidths):
        sig = (hw / 0.5) / np.sqrt(2 * np.log(2))
        fields = []
        for a in r_angles:
            t = -dx * np.sin(np.deg2rad(a)) + dy * np.cos(np.deg2rad(a))
            fields.append(100.0 + 400.0 * np.exp(-0.5 * (t / sig) ** 2))
        ridge_resp[h] = _conv1_center(model, np.stack(fields), ckpt)

    agree = []
    for _, r in table.iterrows():
        k = int(r["filter"])
        if r["spatial_family"] == "edge" and edge_resp[:, k].max() > edge_resp[:, k].min():
            pref = angles[int(np.argmax(edge_resp[:, k]))]
            d = abs((pref - r["spatial_orientation_deg"] + 180) % 360 - 180)
            agree.append({"filter": k, "family": "edge", "template_deg": r["spatial_orientation_deg"],
                          "drive_deg": float(pref), "diff_deg": float(d), "agree": bool(d <= 30)})
        elif r["spatial_family"] == "ridge":
            resp = ridge_resp[0, :, k] if r["spatial_polarity"] == "bright" else -ridge_resp[0, :, k]
            if np.ptp(resp) > 0:
                pref = r_angles[int(np.argmax(resp))]
                d = abs((pref - r["spatial_orientation_deg"] + 90) % 180 - 90)
                agree.append({"filter": k, "family": "ridge", "template_deg": r["spatial_orientation_deg"],
                              "drive_deg": float(pref), "diff_deg": float(d), "agree": bool(d <= 30)})
    return {"levels": levels, "uniform_response": uni, "edge_angles": angles, "edge_response": edge_resp,
            "ridge_angles": r_angles, "ridge_halfwidths_deg": halfwidths, "ridge_response": ridge_resp,
            "closed_form_max_error": float(np.nanmax(checks)) if checks else float("nan"),
            "orientation_agreement": agree}


# --- Logistic comparison ----------------------------------------------------
def logistic_boundary(icfg: InterpretConfig) -> dict | None:
    """Implied IVT decision boundary of the logistic baseline at its p* (needs train/val)."""
    cfg = icfg.pipeline()
    paths = [cfg.processed_dir / f"{s}.npz" for s in ("train", "val")]
    if not all(p.exists() for p in paths):
        print("NOTE: processed train/val not found; skipping the logistic comparison")
        return None
    from .common import train_data
    tr, va = train_data(icfg, "train"), train_data(icfg, "val")
    lg = FeatureLogistic(cfg.ivt_threshold).fit(tr)
    thr = metrics.choose_threshold(va["y"], lg.predict_proba(va), cfg.threshold_method)
    feats = tr["_features"]
    ecc_pos = float(np.median(feats[tr["y"] == 1, 2])) if (tr["y"] == 1).any() else 0.0
    model = lg.model
    vmax = np.linspace(0, 1500, 301)
    vmean = np.linspace(0, 800, 161)
    G1, G2 = np.meshgrid(vmax, vmean)
    grid = np.column_stack([G1.ravel(), G2.ravel(), np.full(G1.size, ecc_pos)])
    P = model.predict_proba(grid)[:, 1].reshape(G1.shape)
    uni = np.linspace(0, 2000, 2001)
    pu = model.predict_proba(np.column_stack([uni, uni, np.zeros_like(uni)]))[:, 1]
    cross = float(uni[np.argmax(pu >= thr)]) if (pu >= thr).any() else float("nan")
    return {"threshold": float(thr), "ecc_median_positive": ecc_pos, "uniform_field_crossing_ivt": cross,
            "grid_max": vmax, "grid_mean": vmean, "prob": P,
            "coef_standardized": model[-1].coef_.ravel().tolist(),
            "features": ["max_ivt", "mean_ivt", "eccentricity"]}


# --- Hypothesis H1 -----------------------------------------------------------
def h1_verdict(table: pd.DataFrame, icfg: InterpretConfig) -> dict:
    lo_s, hi_s = icfg.h1_support_band
    lo_f, hi_f = icfg.h1_falsify_band
    per_seed = {}
    for seed, g in table.groupby("seed"):
        sel = g[(g["level_index"] >= icfg.level_index_mixed) & (g["sum_w"] > 0) & (g["ivt_star"] > 0)]
        med = float(sel["ivt_star"].median()) if len(sel) else float("nan")
        # Descriptive only (not part of the criterion): dryness detectors switch on BELOW IVT*
        below = g[(g["level_index"] >= icfg.level_index_mixed) & (g["sum_w"] < 0) & (g["ivt_star"] > 0)]
        both = pd.concat([sel, below])
        per_seed[int(seed)] = {"n_level_on_above": int(len(sel)), "median_ivt_star": med,
                               "ivt_star": sel["ivt_star"].round(1).tolist(),
                               "n_level_on_below": int(len(below)),
                               "median_ivt_star_on_below": float(below["ivt_star"].median())
                               if len(below) else float("nan"),
                               "ivt_star_on_below": below["ivt_star"].round(1).tolist(),
                               "n_any_polarity_in_support_band": int(both["ivt_star"].between(lo_s, hi_s).sum()),
                               "support": bool(lo_s <= med <= hi_s),
                               "falsify": bool(np.isfinite(med) and not lo_f <= med <= hi_f)}
    n = len(per_seed)
    need = min(icfg.min_seeds_agree, n)
    n_sup = sum(v["support"] for v in per_seed.values())
    n_fal = sum(v["falsify"] for v in per_seed.values())
    verdict = "supported" if n_sup >= need else "falsified" if n_fal >= need else "inconclusive"
    return {"hypothesis": "H1: layer-1 level filters have effective IVT thresholds near 250",
            "criterion": f"median IVT* of level-sensitive (L >= {icfg.level_index_mixed}), sum w > 0 "
                         f"filters in [{lo_s}, {hi_s}] supports; outside [{lo_f}, {hi_f}] falsifies; "
                         f"needs {need} of {n} seeds",
            "per_seed": per_seed, "n_support": n_sup, "n_falsify": n_fal, "verdict": verdict}


def run_filters(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(1)
    seeds = icfg.available_seeds()
    tables, drive_primary = [], None
    for seed in seeds:
        model, ckpt = load_model(icfg, seed, "cpu")
        t = filter_table(model, ckpt, icfg, seed)
        dr = drives(model, ckpt, t)
        agree = dr["orientation_agreement"]
        t["closed_form_max_error"] = dr["closed_form_max_error"]
        tables.append(t)
        print(f"Seed {seed}: kinds {t['kind'].value_counts().to_dict()}, "
              f"orientation agreement {sum(a['agree'] for a in agree)}/{len(agree)}")
        if int(seed) == int(icfg.primary_seed):
            drive_primary = (model, ckpt, t, dr)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "filters.csv", index=False)

    model, ckpt, t0, dr = drive_primary
    plots.plot_filters(model, t0, out / "fig_filters.png")
    plots.plot_ivt_star_hist(table, icfg, out / "fig_ivt_star_hist.png")
    plots.plot_filter_drives(t0, dr, out / "fig_filter_drives.png")
    lb = logistic_boundary(icfg)
    if lb is not None:
        plots.plot_logistic_boundary(lb, table, icfg, out / "fig_logistic_boundary.png")

    h1 = h1_verdict(table, icfg)
    summary = {
        "seeds": seeds,
        "kinds_by_seed": {int(s): g["kind"].value_counts().to_dict() for s, g in table.groupby("seed")},
        "families_by_seed": {int(s): g["spatial_family"].value_counts().to_dict()
                             for s, g in table.groupby("seed")},
        "dryness_detectors_by_seed": {int(s): int(((g["sum_w"] < 0) & (g["level_index"] >= icfg.level_index_mixed)).sum())
                                      for s, g in table.groupby("seed")},
        "primary": {"closed_form_max_error": dr["closed_form_max_error"],
                    "orientation_agreement": dr["orientation_agreement"],
                    "filters": t0.to_dict(orient="records")},
        "logistic": None if lb is None else {k: lb[k] for k in (
            "threshold", "ecc_median_positive", "uniform_field_crossing_ivt", "coef_standardized", "features")},
        "zero_padding_ivt": float(np.expm1(ckpt["x_mean"])),
        "H1": h1,
    }
    write_json(out / "summary.json", summary)
    update_hypotheses(icfg, {"H1": {k: h1[k] for k in ("hypothesis", "criterion", "verdict",
                                                      "n_support", "n_falsify")}})
    print(f"H1: {h1['verdict']} ({h1['n_support']} support, {h1['n_falsify']} falsify)")
    return summary
