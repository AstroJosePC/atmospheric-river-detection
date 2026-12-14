"""Phase 2b: the dense head (about 92% of SimpleCNN's weights).

The head is logit = w2 . ReLU(W1 a + b1) + b2 with a = the flattened 64 x 8 x 8
block-3 pool output. For a given input the set of active hidden units is
fixed, so the logit decomposes exactly over the 8 x 8 locations:

    logit = b2 + sum_{h active} w2_h b1_h + sum_{c,y,x} (sum_{h active} w2_h W1_{h,c,y,x}) a_{c,y,x}

The location sums give a per-patch spatial contribution map (north up, west left).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from .. import metrics
from . import plots
from .common import (activations, forward_device, load_data, load_model, logits,
                     sigmoid, standardize, write_json)
from .concepts import load_concepts
from .config import InterpretConfig

UNIT_CONCEPTS = ("ar_frac", "max_ivt", "mean_ivt", "frac_ge250", "frac_ge750", "parent_length_km",
                 "parent_aspect", "parent_inside_frac", "parent_centroid_lat", "inpatch_aspect",
                 "nearmiss_frac", "flank_contrast", "patch_land_frac", "pos", "month")


def head_weights(model) -> tuple:
    W1 = model.classifier[1].weight.detach().cpu().double().numpy()
    b1 = model.classifier[1].bias.detach().cpu().double().numpy()
    w2 = model.classifier[4].weight.detach().cpu().double().numpy()[0]
    b2 = float(model.classifier[4].bias.detach().cpu().double().numpy()[0])
    side = int(round(np.sqrt(W1.shape[1] / 64)))
    return W1.reshape(W1.shape[0], 64, side, side), b1, w2, b2


def spatial_weight_maps(model) -> dict:
    W1, _, w2, _ = head_weights(model)
    return {"weight_norm": np.sqrt((W1 ** 2).sum(axis=(0, 1))),
            "first_order": np.einsum("h,hcyx->yx", w2, W1)}


def contribution_maps(model, Z: np.ndarray, device, batch_size: int = 512) -> tuple:
    """(N, 8, 8) exact per-location logit contributions and (N,) constants."""
    W1, b1, w2, b2 = head_weights(model)
    H = W1.shape[0]
    Wf = W1.reshape(H, -1)
    a = activations(model, Z, ["pool3"], device, batch_size)["pool3"].astype(np.float64)
    N, C, s, _ = a.shape
    af = a.reshape(N, -1)
    pre = af @ Wf.T + b1
    active = pre > 0
    weff = (active * w2) @ Wf                                   # (N, C*s*s)
    contrib = (weff * af).reshape(N, C, s, s).sum(axis=1)
    const = b2 + (active * (w2 * b1)).sum(axis=1)
    lg = logits(model, Z, device, batch_size)
    err = np.abs(contrib.sum(axis=(1, 2)) + const - lg).max() if N else 0.0
    assert err < 1e-3, f"head decomposition does not reproduce the logit (max error {err:.2e})"
    return contrib, const


def location_shares(maps: np.ndarray) -> dict:
    """Share of |contribution| by quadrant and centre (4x4) vs outer ring of the 8x8 grid."""
    a = np.abs(maps)
    tot = a.sum(axis=(-2, -1))
    s = a.shape[-1]
    h = s // 2
    q = s // 4
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"NW": a[..., :h, :h].sum(axis=(-2, -1)) / tot, "NE": a[..., :h, h:].sum(axis=(-2, -1)) / tot,
               "SW": a[..., h:, :h].sum(axis=(-2, -1)) / tot, "SE": a[..., h:, h:].sum(axis=(-2, -1)) / tot,
               "centre": a[..., q:s - q, q:s - q].sum(axis=(-2, -1)) / tot}
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def ablate_units(model, Z: np.ndarray, y: np.ndarray, p_ref: np.ndarray, device, batch_size: int = 512):
    model = model.to(device).eval()
    module = model.classifier[2]
    base = sigmoid(logits(model, Z, device, batch_size))
    r0 = metrics.evaluate("", y, base, 0.5, p_ref=p_ref)
    rows = []
    for u in range(model.classifier[1].out_features):
        hnd = module.register_forward_hook(lambda _m, _i, o, u=u: o.index_fill(1, torch.tensor([u], device=o.device), 0.0))
        p = sigmoid(logits(model, Z, device, batch_size))
        hnd.remove()
        r = metrics.evaluate("", y, p, 0.5, p_ref=p_ref)
        rows.append({"unit": u, "delta_auc": r["auc"] - r0["auc"], "delta_bss_ref": r["bss_ref"] - r0["bss_ref"],
                     "mean_abs_dp": float(np.mean(np.abs(p - base))),
                     "w2": float(model.classifier[4].weight[0, u].item())})
    return pd.DataFrame(rows)


def unit_concept_correlations(hidden: np.ndarray, concepts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u in range(hidden.shape[1]):
        row = {"unit": u, "active_frac": float((hidden[:, u] > 0).mean())}
        for c in UNIT_CONCEPTS:
            v = concepts[c].to_numpy(dtype=float)
            ok = np.isfinite(v)
            if ok.sum() > 10 and np.ptp(hidden[ok, u]) > 0 and np.ptp(v[ok]) > 0:
                row[c] = float(spearmanr(hidden[ok, u], v[ok])[0])
            else:
                row[c] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_head(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(2)
    seeds = icfg.available_seeds()
    device = forward_device(icfg)
    train, test = load_data(icfg, "train"), load_data(icfg, "test")
    p_ref = np.full(len(test["y"]), float(train["y"].mean()))
    con = load_concepts(icfg)
    ct = con[con["split"] == "test"].sort_values("row")
    pq = icfg.phase_dir(0) / "predictions_seeds.parquet"
    pred = pd.read_parquet(pq) if pq.exists() else None
    if pred is not None:
        pred = pred[pred["split"] == "test"].sort_values("row")

    per_seed, abl_all, corr_all = {}, [], []
    primary = None
    for seed in seeds:
        model, ckpt = load_model(icfg, seed, "cpu")
        Z = standardize(test["X"], ckpt)
        sw = spatial_weight_maps(model)
        contrib, const = contribution_maps(model, Z, device, icfg.batch_size)
        if pred is not None and f"outcome_{seed}" in pred:
            outcome = pred[f"outcome_{seed}"].to_numpy()
        else:
            thr = metrics.choose_threshold(load_data(icfg, "val")["y"], sigmoid(logits(
                model, standardize(load_data(icfg, "val")["X"], ckpt), device)), "youden")
            from .common import outcome_labels
            outcome = outcome_labels(test["y"], sigmoid(contrib.sum(axis=(1, 2)) + const), thr)
        comps = {o: contrib[outcome == o].mean(axis=0) for o in np.unique(outcome)}
        shares = {o: location_shares(contrib[outcome == o]) for o in np.unique(outcome)}
        ab = ablate_units(model, Z, test["y"], p_ref, device, icfg.batch_size)
        ab.insert(0, "seed", seed)
        abl_all.append(ab)
        hidden = activations(model, Z, ["hidden"], device, icfg.batch_size)["hidden"]
        cc = unit_concept_correlations(hidden, ct)
        cc.insert(0, "seed", seed)
        corr_all.append(cc)
        per_seed[int(seed)] = {"weight_norm_shares": location_shares(sw["weight_norm"][None]),
                               "composite_shares": shares,
                               "dead_units_test": int((hidden.max(axis=0) <= 0).sum())}
        np.savez_compressed(out / f"head_maps_seed{seed}.npz", weight_norm=sw["weight_norm"],
                            first_order=sw["first_order"],
                            **{f"composite_{o}": m for o, m in comps.items()})
        if int(seed) == int(icfg.primary_seed):
            primary = (sw, comps, cc)
    abl = pd.concat(abl_all, ignore_index=True)
    abl.to_csv(out / "head_unit_ablation.csv", index=False)
    corr = pd.concat(corr_all, ignore_index=True)
    corr.to_csv(out / "head_unit_concepts.csv", index=False)
    sw, comps, cc = primary
    plots.plot_head_maps(sw, comps, out / "fig_head_maps.png")
    plots.plot_unit_concepts(cc, abl[abl["seed"] == icfg.primary_seed], UNIT_CONCEPTS,
                             out / "fig_head_unit_concepts.png")
    return {"per_seed": per_seed}


def run_phase2(icfg: InterpretConfig) -> dict:
    from .dissection import h2_verdict, run_dissection
    from .common import update_hypotheses
    d = run_dissection(icfg)
    h = run_head(icfg)
    table = d["table"]
    h2 = h2_verdict(table, icfg)
    counts = (table[table["labelled"]].groupby(["net", "layer", "best_concept"]).size()
              .rename("n").reset_index().to_dict(orient="records"))
    strict = (table[table["best_iou"] >= icfg.iou_floor_strict].groupby(["net", "layer"]).size()
              .rename("n").reset_index().to_dict(orient="records"))
    prim = f"seed{icfg.primary_seed}"
    pt = table[(table["net"] == prim) & (table["layer"] == "conv3")].set_index("channel")
    pa = d["ablation"][d["ablation"]["net"] == prim].set_index("channel")
    from scipy.stats import spearmanr as _sp
    imp_iou = float(_sp(-pa["delta_auc"], pt["best_iou"])[0]) if len(pa) > 2 else float("nan")
    n_lab = int(table[(table["kind"] == "trained")]["labelled"].sum())
    summary = {
        "iou_floor": icfg.iou_floor, "iou_floor_strict": icfg.iou_floor_strict,
        "labelled_counts": counts, "counts_strict_floor": strict,
        "conv3_importance_vs_iou_spearman_primary": imp_iou,
        "conv3_top_channels_primary": pa.assign(best_concept=pt["best_concept"], best_iou=pt["best_iou"])
        .sort_values("delta_auc").head(10).reset_index().to_dict(orient="records"),
        "head": h["per_seed"],
        "gate": {"n_labelled_trained": n_lab,
                 "note": "Few channels clear the IoU floor: weight the project toward Phases 3 and 5."
                 if n_lab < 3 * len(icfg.available_seeds()) else "Enough channels align with physical masks."},
        "H2": h2,
    }
    write_json(icfg.phase_dir(2) / "summary.json", summary)
    update_hypotheses(icfg, {"H2": {k: h2[k] for k in ("hypothesis", "criterion", "verdict",
                                                      "n_support", "n_falsify")}})
    print(f"H2: {h2['verdict']} ({h2['n_support']} support, {h2['n_falsify']} falsify)")
    return summary
