"""Phase 4 driver: fidelity first, then grade relevance against the label rule,
storm-relative composites, and CRP on the dry-flank channel.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

from . import plots
from .attribution import SIGNED, climatology_X, compute, crp, fill_fields
from .bootstrap import block_bootstrap
from .common import (grad_device, load_data, load_model, read_json, sigmoid, logits, standardize,
                     stratified_subset, update_hypotheses, write_json)
from .concepts import load_concepts, load_masks, region_masks
from .config import InterpretConfig
from .fidelity import report_markdown, run_fidelity

REGIONS = ("ar", "nearmiss", "ivt250_other", "flank", "elsewhere")
IVT_BINS = (0, 250, 500, 750, np.inf)
IVT_BIN_NAMES = ("<250", "250-500", "500-750", ">=750")


def exclusive_regions(X: np.ndarray, masks: dict, core_ivt: float) -> dict:
    """Mutually exclusive regions in priority order AR > near-miss > other IVT>=250 > flank > rest."""
    r = region_masks(X, masks, core_ivt)
    ar = r["ar"]
    nm = r["nearmiss"] & ~ar
    other = r["ivt250"] & ~ar & ~nm
    flank = r["flank"] & ~ar & ~nm & ~other
    rest = ~(ar | nm | other | flank)
    return {"ar": ar, "nearmiss": nm, "ivt250_other": other, "flank": flank, "elsewhere": rest}


def relevance_budget(maps: np.ndarray, regions: dict, signed: bool) -> pd.DataFrame:
    R = np.clip(maps, 0, None) if signed else np.abs(maps)
    tot = R.sum(axis=(1, 2))
    out = {}
    for k in REGIONS:
        m = regions[k]
        area = m.mean(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = (R * m).sum(axis=(1, 2)) / tot
            out[f"frac_{k}"] = np.where(tot > 0, frac, np.nan)
            out[f"area_{k}"] = area
            out[f"enrich_{k}"] = np.where(area > 0, out[f"frac_{k}"] / area, np.nan)
    return pd.DataFrame(out)


def storm_relative(maps: np.ndarray, X: np.ndarray, ar: np.ndarray, angle_deg: np.ndarray,
                   row_c: np.ndarray, col_c: np.ndarray, size: int = 96) -> dict:
    """Rotate each patch so the in-patch AR axis points along +x (east-ish) and centre it.

    Output frame: +x downstream along the axis (eastward half), +y poleward side.
    """
    N = len(maps)
    out = {k: np.full((N, size, size), np.nan) for k in ("rel", "ivt", "ar")}
    oc = (size - 1) / 2.0
    for n in range(N):
        th = np.deg2rad(angle_deg[n])
        c, s = np.cos(th), np.sin(th)
        # Output pixel (ro, co) has rotated-frame coordinates x' = co - oc, y' = oc - ro.
        # Rotating by th gives geographic x = c x' - s y', y = s x' + c y', and the
        # input pixel is row = rc - y, col = cc + x, i.e. [row, col] = A [ro, co] + off.
        A = np.array([[c, -s], [s, c]])
        off = np.array([row_c[n] + s * oc - c * oc, col_c[n] - c * oc - s * oc])
        R = np.clip(maps[n], 0, None)
        R = R / R.sum() if R.sum() > 0 else R
        for key, field in (("rel", R), ("ivt", np.expm1(X[n])), ("ar", ar[n].astype(float))):
            out[key][n] = ndimage.affine_transform(field, A, offset=off, output_shape=(size, size),
                                                   order=1, cval=np.nan)
    return out


def asymmetry(rel: np.ndarray) -> dict:
    """Per-patch downstream/upstream and poleward/equatorward relevance ratios."""
    h = rel.shape[-1] // 2
    with np.errstate(invalid="ignore", divide="ignore"):
        down = np.nansum(rel[:, :, h:], axis=(1, 2)) / np.nansum(rel[:, :, :h], axis=(1, 2))
        pole = np.nansum(rel[:, :h, :], axis=(1, 2)) / np.nansum(rel[:, h:, :], axis=(1, 2))
    return {"downstream_over_upstream": down, "poleward_over_equatorward": pole}


def _ivt_bin(max_ivt: np.ndarray) -> np.ndarray:
    k = np.digitize(max_ivt, IVT_BINS[1:-1])
    return np.array(IVT_BIN_NAMES, dtype=object)[k]


def run_attribution(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(4)
    seeds = icfg.available_seeds()
    primary = int(icfg.primary_seed)
    test = load_data(icfg, "test")
    con = load_concepts(icfg)
    ct = con[con["split"] == "test"].sort_values("row").reset_index(drop=True)
    pq = icfg.phase_dir(0) / "predictions_seeds.parquet"
    pred = pd.read_parquet(pq) if pq.exists() else None
    clim = climatology_X(icfg)
    models, ckpts = {}, {}
    for s in seeds:
        models[s], ckpts[s] = load_model(icfg, s, "cpu")
    model, ckpt = models[primary], ckpts[primary]
    Xfill_all = fill_fields(clim, ct["pos"].to_numpy(), ct["month"].to_numpy())
    z = lambda X, s: ((X - ckpts[s]["x_mean"]) / ckpts[s]["x_std"]).astype(np.float32)
    device = grad_device(icfg, model, standardize(test["X"][:64], ckpt))
    print(f"Attribution device: {device}")

    if pred is not None:
        pt = pred[pred["split"] == "test"].sort_values("row")
        outcome = pt[f"outcome_{primary}"].to_numpy()
        p = pt[f"p_{primary}"].to_numpy()
        thr = float(pt[f"thr_{primary}"].iloc[0])
    else:
        from .. import metrics
        from .common import outcome_labels
        val = load_data(icfg, "val")
        thr = metrics.choose_threshold(val["y"], sigmoid(logits(model, standardize(val["X"], ckpt), "cpu")))
        p = sigmoid(logits(model, standardize(test["X"], ckpt), "cpu"))
        outcome = outcome_labels(test["y"], p, thr)

    # --- Fidelity on a stratified subset -----------------------------------
    sub = stratified_subset(outcome, icfg.n_fidelity_patches, primary)
    Xs = test["X"][sub]
    fills = {s: z(Xfill_all[sub], s) for s in seeds}
    called = p[sub] >= thr
    card, cascades, crossm, _ = run_fidelity(list(icfg.attribution_methods), models, ckpts, primary, Xs,
                                             fills, called, test["time"][sub], icfg, device)
    card.to_csv(out / "fidelity_report_card.csv", index=False)
    (out / "report_card.md").write_text(report_markdown(card, icfg))
    crossm.to_csv(out / "cross_method_spearman.csv")
    write_json(out / "cascade.json", cascades)
    plots.plot_cascade(cascades, icfg, out / "fig_cascade_randomization.png")
    passing = card.loc[card["pass"], "method"].tolist()
    print(card[["method", "rand_full_spearman", "del_gain", "ins_gain", "cross_seed_spearman", "pass"]]
          .to_string(index=False))

    # --- Grading on the test set (primary seed) ----------------------------
    n = len(test["y"])
    rows = np.arange(n)
    if icfg.max_grading_patches and n > icfg.max_grading_patches:
        rows = stratified_subset(outcome, icfg.max_grading_patches, primary + 1)
    Xg = test["X"][rows]
    masks = load_masks(icfg, "test", rows)
    regions = exclusive_regions(Xg, masks, icfg.core_ivt)
    Zfill_g = z(Xfill_all[rows], primary)
    budgets, maps_g = [], {}
    for method in icfg.attribution_methods:
        print(f"  grading: {method} on {len(rows)} test patches")
        mp = compute(method, model, ckpt, Xg, Zfill_g, icfg, device, seed=primary)
        assert np.isfinite(mp).all(), f"{method}: non-finite maps"
        maps_g[method] = mp
        b = relevance_budget(mp, regions, method in SIGNED)
        b.insert(0, "method", method)
        b.insert(1, "row", rows)
        b.insert(2, "outcome", outcome[rows])
        b.insert(3, "ivt_bin", _ivt_bin(ct["max_ivt"].to_numpy()[rows]))
        b.insert(4, "passed_fidelity", method in passing)
        budgets.append(b)
    budget = pd.concat(budgets, ignore_index=True)
    budget.to_parquet(out / "relevance_budget.parquet", index=False)
    frac_cols = [f"frac_{k}" for k in REGIONS]
    enr_cols = [f"enrich_{k}" for k in REGIONS]
    by_outcome = budget.groupby(["method", "outcome"])[frac_cols + enr_cols].mean().reset_index()
    by_bin = budget.groupby(["method", "ivt_bin"])[frac_cols + enr_cols].mean().reset_index()
    by_outcome.to_csv(out / "relevance_by_outcome.csv", index=False)
    by_bin.to_csv(out / "relevance_by_ivt_bin.csv", index=False)
    plots.plot_relevance_budget(by_outcome, passing, out / "fig_relevance_budget.png")
    plots.plot_attribution_examples(Xg, regions, maps_g, outcome[rows], out / "fig_attribution_examples.png")

    # --- Storm-relative composites -----------------------------------------
    cg = ct.iloc[rows].reset_index(drop=True)
    f = icfg.pipeline().coarsen_factor
    ok = cg["has_ar"].to_numpy(bool) & np.isfinite(cg["inpatch_orientation_px"].to_numpy(float))
    composites, asym = {}, {}
    show = [m for m in icfg.attribution_methods if m in passing] or list(icfg.attribution_methods)[:2]
    for method in show:
        idx = np.flatnonzero(ok)
        if not len(idx):
            break
        sr = storm_relative(maps_g[method][idx], Xg[idx], regions["ar"][idx],
                            cg["inpatch_orientation_px"].to_numpy(float)[idx],
                            (cg["inpatch_row"].to_numpy(float)[idx] + 0.5) / f - 0.5,
                            (cg["inpatch_col"].to_numpy(float)[idx] + 0.5) / f - 0.5)
        with warnings.catch_warnings():   # canvas corners outside every rotated patch stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            composites[method] = {k: np.nanmean(v, axis=0) for k, v in sr.items()}
        a = asymmetry(sr["rel"])
        tsel = test["time"][rows][idx]
        land = cg["parent_landfall"].to_numpy(float)[idx] == 1
        res = {}
        for key, v in a.items():
            lv = np.log(np.clip(v, 1e-6, None))
            res[key] = block_bootstrap(tsel, lambda ii, lv=lv: {"log_ratio": np.nanmean(lv[ii])},
                                       n_boot=max(icfg.n_boot // 4, 50), block=icfg.block, seed=primary,
                                       ci_level=icfg.ci_level)["log_ratio"]
            if land.sum() >= 5:
                res[f"{key}_landfall"] = block_bootstrap(
                    tsel[land], lambda ii, lv=lv[land]: {"log_ratio": np.nanmean(lv[ii])},
                    n_boot=max(icfg.n_boot // 4, 50), block=icfg.block, seed=primary,
                    ci_level=icfg.ci_level)["log_ratio"]
        asym[method] = res
    if composites:
        np.savez_compressed(out / "storm_relative_composites.npz",
                            **{f"{m}_{k}": v for m, d in composites.items() for k, v in d.items()})
        plots.plot_storm_relative(composites, out / "fig_storm_relative.png")

    # --- CRP on concept-aligned block-3 channels ---------------------------
    crp_res = run_crp(icfg, model, ckpt, test, ct, device, primary)

    # --- H4 -----------------------------------------------------------------
    flank_lrp = None
    if "lrp" in maps_g:
        b = budget[(budget["method"] == "lrp") & (budget["outcome"] == "hit")]
        e = b["enrich_flank"].to_numpy(float)
        okf = np.isfinite(e)
        if okf.sum() >= 5:
            tt = test["time"][b["row"].to_numpy()][okf]
            flank_lrp = block_bootstrap(tt, lambda ii, ee=e[okf]: {"enrich": np.mean(ee[ii])},
                                        n_boot=max(icfg.n_boot // 4, 50), block=icfg.block,
                                        seed=primary, ci_level=icfg.ci_level)["enrich"]
    h4 = h4_verdict(icfg, flank_lrp, "lrp" in passing, crp_res)
    gate = ("No attribution method passed the fidelity checks; pixel-level maps are dropped from "
            "the conclusions (Phases 1-3 stand without them).") if not passing else \
        f"Methods passing fidelity: {', '.join(passing)}."
    summary = {"device": str(device), "n_fidelity_patches": int(len(sub)), "n_graded_patches": int(len(rows)),
               "report_card": card.to_dict(orient="records"), "passing_methods": passing, "gate": gate,
               "relevance_by_outcome": by_outcome.to_dict(orient="records"),
               "storm_relative_asymmetry": asym, "crp": crp_res, "lrp_flank_enrichment_hits": flank_lrp,
               "H4": h4}
    write_json(out / "summary.json", summary)
    update_hypotheses(icfg, {"H4": {k: h4[k] for k in ("hypothesis", "criterion", "verdict")}})
    print(gate)
    print(f"H4: {h4['verdict']}")
    return summary


def run_crp(icfg, model, ckpt, test, ct, device, primary) -> dict:
    diss = icfg.phase_dir(2) / "dissection.csv"
    rng = np.random.default_rng(primary)
    chosen = {}
    if diss.exists():
        d = pd.read_csv(diss)
        d = d[(d["net"] == f"seed{primary}") & (d["layer"] == "conv3")]
        for concept in ("flank", "boundary", "ar", "core750"):
            chosen[concept] = int(d.loc[d[f"iou_{concept}"].idxmax(), "channel"])
    else:
        print("NOTE: phase2/dissection.csv not found; CRP uses random channels only")
    rest = np.setdiff1d(np.arange(64), list(chosen.values()))
    for k, c in enumerate(rng.choice(rest, min(icfg.n_random_channels, len(rest)), replace=False)):
        chosen[f"random{k}"] = int(c)
    masks_all = load_masks(icfg, "test")
    has_flank = masks_all["flank"].any(axis=(1, 2)) & (test["y"] == 1)
    idx = np.flatnonzero(has_flank)
    if not len(idx):
        return {"note": "no positive test patches with a dry-flank band"}
    idx = np.sort(rng.choice(idx, min(icfg.n_crp_patches, len(idx)), replace=False))
    Z = standardize(test["X"][idx], ckpt)
    flank = masks_all["flank"][idx]
    area = flank.mean(axis=(1, 2))
    res = {}
    for name, ch in chosen.items():
        H = crp(model, Z, ch, device)
        R = np.clip(H, 0, None)
        tot = R.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            enr = ((R * flank).sum(axis=(1, 2)) / tot) / area
        enr = enr[np.isfinite(enr)]
        res[name] = {"channel": ch, "median_flank_enrichment": float(np.median(enr)) if len(enr) else np.nan,
                     "n": int(len(enr))}
    rand = [v["median_flank_enrichment"] for k, v in res.items() if k.startswith("random")]
    return {"channels": res, "random_max": float(np.nanmax(rand)) if rand else np.nan,
            "random_median": float(np.nanmedian(rand)) if rand else np.nan, "n_patches": int(len(idx))}


def h4_verdict(icfg, flank_lrp, lrp_passed: bool, crp_res: dict) -> dict:
    p3 = read_json(icfg.phase_dir(3) / "summary.json") or {}
    tc = p3.get("tcav_dry_flank", {})
    pos_seeds = sum(any(r.get("significant") and r["tcav_mean"] > 0.5 for r in recs) for recs in tc.values())
    neg_seeds = sum(not any(r.get("significant") for r in recs) for recs in tc.values())
    need = min(icfg.min_seeds_agree, max(len(tc), 1))
    tcav_pos = len(tc) > 0 and pos_seeds >= need
    tcav_neg = len(tc) > 0 and neg_seeds >= need
    lrp_pos = bool(lrp_passed and flank_lrp is not None and flank_lrp["lo"] > 1)
    lrp_neg = bool(lrp_passed and flank_lrp is not None and flank_lrp["hi"] <= 1)
    ch = crp_res.get("channels", {})
    crp_pos = "flank" in ch and np.isfinite(crp_res.get("random_max", np.nan)) and \
        ch["flank"]["median_flank_enrichment"] > crp_res["random_max"]
    crp_neg = "flank" in ch and np.isfinite(crp_res.get("random_median", np.nan)) and \
        ch["flank"]["median_flank_enrichment"] <= crp_res["random_median"]
    if tcav_pos and (lrp_pos or crp_pos):
        verdict = "supported"
    elif tcav_neg and (lrp_neg or not lrp_passed) and crp_neg:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    return {"hypothesis": "H4: the network uses dry air along the river flanks as evidence",
            "criterion": "supported if TCAV(strong dry flank) > 0.5 and significant in the required seeds AND "
                         "either LRP flank enrichment on hits has CI > 1 (LRP passing fidelity) or the "
                         "flank-aligned CRP channel beats every random channel; falsified if TCAV is not "
                         "significant, LRP enrichment CI <= 1 (or LRP fails fidelity) and the CRP flank "
                         "channel is no better than the random median",
            "tcav_positive_seeds": pos_seeds, "tcav_seeds": len(tc), "lrp_flank_enrichment": flank_lrp,
            "lrp_passed_fidelity": lrp_passed, "crp_flank_positive": bool(crp_pos), "verdict": verdict}
