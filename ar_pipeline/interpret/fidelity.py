"""Phase 4 fidelity checks, run before any attribution map is interpreted.

* Cascading model-parameter randomization (Adebayo et al. 2018): re-initialize
  layers from the head downward; a faithful map must decorrelate from the
  trained-model map (Spearman rank correlation of |map|).
* Deletion / insertion: replace the most-attributed pixels with the
  climatology fill (or insert them into the fill) and track P(AR); compare with
  a random pixel order. Run on patches the model calls AR.
* Cross-seed agreement (same patch, different seeds) and cross-method agreement.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from .attribution import SIGNED, compute
from .bootstrap import block_bootstrap
from .common import logits, sigmoid

CASCADE = ("classifier.4", "classifier.1", "features.6", "features.3", "features.0")


def rowwise_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman correlation per patch between (N, H, W) maps (NaN for constant maps)."""
    a = rankdata(A.reshape(len(A), -1), axis=1)
    b = rankdata(B.reshape(len(B), -1), axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=1) / den
    r[den == 0] = np.nan
    return r


def cascade(method, model, ckpt, X, Zfill, icfg, device, ref_map) -> list:
    """Median Spearman(|trained map|, |map|) after randomizing each successive stage."""
    m = copy.deepcopy(model).cpu()
    mods = dict(m.named_modules())
    out = []
    for k, name in enumerate(CASCADE):
        torch.manual_seed(5000 + k)
        mods[name].reset_parameters()
        maps = compute(method, m, ckpt, X, Zfill, icfg, device)
        r = rowwise_spearman(np.abs(ref_map), np.abs(maps))
        out.append({"stage": name, "median_spearman": float(np.nanmedian(r)),
                    "frac_finite": float(np.isfinite(r).mean())})
    return out


def deletion_insertion(model, Z: np.ndarray, Zfill: np.ndarray, maps: np.ndarray, steps: int, device,
                       signed: bool, seed: int = 0, batch_size: int = 512) -> dict:
    """Per-patch AUC of P(AR) under deletion and insertion, for the map order and a random order."""
    N = len(Z)
    flat = maps.reshape(N, -1)
    score = flat if signed else np.abs(flat)
    order = np.argsort(-score, axis=1)
    rng = np.random.default_rng(seed)
    rand = np.argsort(rng.random(flat.shape), axis=1)
    fr = np.linspace(0, 1, steps + 1)
    n_pix = flat.shape[1]
    res = {}
    for tag, ordr in (("map", order), ("random", rand)):
        dele, ins = [], []
        for f in fr:
            k = int(round(f * n_pix))
            sel = np.zeros_like(flat, dtype=bool)
            np.put_along_axis(sel, ordr[:, :k], True, axis=1)
            sel = sel.reshape(Z.shape)
            dele.append(sigmoid(logits(model, np.where(sel, Zfill, Z).astype(np.float32), device, batch_size)))
            ins.append(sigmoid(logits(model, np.where(sel, Z, Zfill).astype(np.float32), device, batch_size)))
        res[f"del_{tag}"] = np.trapezoid(np.stack(dele, 1), fr, axis=1) if hasattr(np, "trapezoid") \
            else np.trapz(np.stack(dele, 1), fr, axis=1)
        res[f"ins_{tag}"] = np.trapezoid(np.stack(ins, 1), fr, axis=1) if hasattr(np, "trapezoid") \
            else np.trapz(np.stack(ins, 1), fr, axis=1)
    return res


def run_fidelity(methods: list, models: dict, ckpts: dict, primary: int, X: np.ndarray, fills: dict,
                 called: np.ndarray, times: np.ndarray, icfg, device) -> tuple:
    """Report card per method. models/ckpts/fills are keyed by seed (fills in z units)."""
    model, ckpt = models[primary], ckpts[primary]
    Zfill = fills[primary]
    Z = ((X - ckpt["x_mean"]) / ckpt["x_std"]).astype(np.float32)
    maps_primary, rows, cascades = {}, [], {}
    for method in methods:
        print(f"  fidelity: {method}")
        ref = compute(method, model, ckpt, X, Zfill, icfg, device, seed=primary)
        assert np.isfinite(ref).all(), f"{method}: non-finite attribution maps"
        maps_primary[method] = ref
        cas = cascade(method, model, ckpt, X, Zfill, icfg, device, ref)
        cascades[method] = cas
        di = deletion_insertion(model, Z[called], Zfill[called], ref[called], icfg.deletion_steps, device,
                                method in SIGNED, seed=primary)
        dgain = di["del_random"] - di["del_map"]
        igain = di["ins_map"] - di["ins_random"]
        tc = times[called]
        ci = block_bootstrap(tc, lambda idx: {"del_gain": dgain[idx].mean(), "ins_gain": igain[idx].mean()},
                             n_boot=max(icfg.n_boot // 4, 50), block=icfg.block, seed=primary,
                             ci_level=icfg.ci_level) if called.sum() >= 5 else \
            {"del_gain": {"est": np.nan, "lo": np.nan, "hi": np.nan},
             "ins_gain": {"est": np.nan, "lo": np.nan, "hi": np.nan}}
        seeds_r = []
        others = [s for s in models if s != primary]
        seed_maps = {primary: ref}
        for s in others:
            seed_maps[s] = compute(method, models[s], ckpts[s], X, fills[s], icfg, device, seed=s)
        keys = list(seed_maps)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                seeds_r.append(np.nanmedian(rowwise_spearman(np.abs(seed_maps[keys[a]]),
                                                             np.abs(seed_maps[keys[b]]))))
        cross_seed = float(np.median(seeds_r)) if seeds_r else np.nan
        final = cas[-1]["median_spearman"]
        pass_rand = bool(final < icfg.fid_random_spearman_max)
        pass_di = bool(ci["del_gain"]["lo"] > 0 and ci["ins_gain"]["lo"] > 0)
        pass_seed = bool(cross_seed >= icfg.fid_cross_seed_min) if seeds_r else None
        passed = pass_rand and pass_di and (pass_seed is not False)
        rows.append({"method": method, "rand_head_spearman": cas[0]["median_spearman"],
                     "rand_full_spearman": final, "pass_randomization": pass_rand,
                     "del_gain": ci["del_gain"]["est"], "del_gain_lo": ci["del_gain"]["lo"],
                     "del_gain_hi": ci["del_gain"]["hi"], "ins_gain": ci["ins_gain"]["est"],
                     "ins_gain_lo": ci["ins_gain"]["lo"], "ins_gain_hi": ci["ins_gain"]["hi"],
                     "pass_deletion_insertion": pass_di, "cross_seed_spearman": cross_seed,
                     "n_seeds": len(keys), "pass_cross_seed": pass_seed, "pass": passed})
    card = pd.DataFrame(rows)
    names = list(maps_primary)
    cm = np.full((len(names), len(names)), np.nan)
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            cm[a, b] = np.nanmedian(rowwise_spearman(np.abs(maps_primary[na]), np.abs(maps_primary[nb])))
    return card, cascades, pd.DataFrame(cm, index=names, columns=names), maps_primary


def report_markdown(card: pd.DataFrame, icfg) -> str:
    lines = ["Fidelity report card (pre-registered thresholds: median Spearman with the fully "
             f"randomized model < {icfg.fid_random_spearman_max}; deletion and insertion gains over a "
             f"random order with CI above 0; median cross-seed Spearman >= {icfg.fid_cross_seed_min}).", "",
             "| Method | ρ head-random | ρ full-random | Deletion gain [CI] | Insertion gain [CI] | "
             "ρ cross-seed | Pass |", "|:---|:---:|:---:|:---:|:---:|:---:|:---:|"]
    for _, r in card.iterrows():
        cs = "n/a" if not np.isfinite(r["cross_seed_spearman"]) else f"{r['cross_seed_spearman']:.2f}"
        lines.append(f"| {r['method']} | {r['rand_head_spearman']:.2f} | {r['rand_full_spearman']:.2f} | "
                     f"{r['del_gain']:.3f} [{r['del_gain_lo']:.3f}, {r['del_gain_hi']:.3f}] | "
                     f"{r['ins_gain']:.3f} [{r['ins_gain_lo']:.3f}, {r['ins_gain_hi']:.3f}] | {cs} | "
                     f"{'yes' if r['pass'] else 'no'} |")
    return "\n".join(lines) + "\n"
