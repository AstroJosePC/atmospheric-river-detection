"""Figures for the dissection phases, in the style of ar_pipeline/plotting.py.

Patch panels show north up and west left (row 0 is the northern edge). IVT uses
the sequential ramp, signed contributions the diverging ramp centred on zero,
and unsigned relevance the heat ramp.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, TwoSlopeNorm

from ..plotting import DIV_CMAP, GRID, HEAT_CMAP, INK, INK_2, MODELS, SEQ_CMAP, _save, plt

CNN_COLOR = MODELS[0][2]
LOG_COLOR = MODELS[1][2]
PIX_COLOR = MODELS[2][2]
CLIM_COLOR = MODELS[3][2]
RANDOM_COLOR = "#9a9893"
REGION_COLORS = {"ar": CNN_COLOR, "nearmiss": LOG_COLOR, "ivt250_other": CLIM_COLOR,
                 "flank": PIX_COLOR, "elsewhere": "#c9c8c3"}
REF_IVT = (250, 500, 750)


def _patch(ax, field, cmap=SEQ_CMAP, norm=None, vmin=None, vmax=None):
    im = ax.imshow(field, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return im


def _div_norm(a):
    v = float(np.nanmax(np.abs(a))) or 1.0
    return TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)


# --- Phase 0 ----------------------------------------------------------------
def plot_seed_scores(summary: dict, path):
    recs = summary["records"]
    names = [r["model"] for r in recs]
    metrics_ = [("auc", "AUC"), ("bss_ref", "BSS_ref"), ("ets", "ETS")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    iv = summary["bootstrap"]["intervals"]
    for ax, (k, lab) in zip(axes, metrics_):
        for n, r in enumerate(recs):
            color = CNN_COLOR if r["model"].startswith("SimpleCNN") else \
                LOG_COLOR if r["model"].startswith("Logistic") else PIX_COLOR
            ax.plot(r[k], n, "o", color=color, ms=5)
            if r["model"] in iv and k in iv[r["model"]]:
                c = iv[r["model"]][k]
                ax.plot([c["lo"], c["hi"]], [n, n], color=color, lw=2, alpha=0.6)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(lab)
    axes[0].set_title(f"Test scores by seed ({summary['bootstrap']['block']} block bootstrap)", loc="left")
    _save(fig, path)


# --- Phase 1 ----------------------------------------------------------------
def plot_filters(model, table: pd.DataFrame, path):
    W = model.features[0].weight.detach().cpu().numpy()[:, 0]
    v = float(np.abs(W).max())
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6), constrained_layout=True)
    for k, ax in enumerate(axes.ravel()):
        _patch(ax, W[k], cmap=DIV_CMAP, norm=TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v))
        r = table.iloc[k]
        thr = f"IVT* {r['ivt_star']:.0f}" if np.isfinite(r["ivt_star"]) else "IVT* n/a"
        arrow = "↑" if r["sum_w"] > 0 else "↓"
        fam = r["spatial_family"]
        ori = "" if not np.isfinite(r["spatial_orientation_deg"]) else f" {r['spatial_orientation_deg']:.0f}°"
        ax.set_title(f"#{k} {r['kind']} L={r['level_index']:.2f}\n{thr} {arrow} | {fam}{ori}", fontsize=8)
    fig.suptitle("Conv1 kernels (north up). ↑ on above IVT*, ↓ on below IVT*; spatial family with "
                 "orientation (deg ccw from east)", fontsize=9)
    _save(fig, path)


def plot_ivt_star_hist(table: pd.DataFrame, icfg, path):
    sel = table[(table["level_index"] >= icfg.level_index_mixed) & (table["ivt_star"] > 0)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    bins = np.logspace(np.log10(10), np.log10(5000), 40)
    up = sel[sel["sum_w"] > 0]["ivt_star"].clip(10, 5000)
    down = sel[sel["sum_w"] < 0]["ivt_star"].clip(10, 5000)
    ax.hist(up, bins=bins, color=CNN_COLOR, alpha=0.85, label=f"on above IVT* (n={len(up)})")
    if len(down):
        ax.hist(down, bins=bins, color=LOG_COLOR, alpha=0.7, label=f"on below IVT*, dryness (n={len(down)})")
    for v in REF_IVT:
        ax.axvline(v, color=INK_2, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.95, f" {v}", color=INK_2, fontsize=8, va="top")
    ax.axvspan(*icfg.h1_support_band, color=GRID, alpha=0.5, lw=0, label="H1 support band")
    ax.set_xscale("log")
    ax.set_xlabel("Effective IVT threshold IVT* (kg m⁻¹ s⁻¹)")
    ax.set_ylabel("Filters (all seeds)")
    ax.legend(frameon=False, loc="upper left")
    n_s = table["seed"].nunique()
    ax.set_title(f"Layer-1 effective thresholds across {n_s} seed{'' if n_s == 1 else 's'}", loc="left")
    _save(fig, path)


def plot_filter_drives(table: pd.DataFrame, dr: dict, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    lev = dr["levels"]
    for _, r in table.iterrows():
        if r["kind"] == "spatial":
            continue
        k = int(r["filter"])
        axes[0].plot(lev, dr["uniform_response"][:, k], lw=1.2,
                     color=CNN_COLOR if r["sum_w"] > 0 else LOG_COLOR, alpha=0.8)
    for v in REF_IVT:
        axes[0].axvline(v, color=INK_2, ls="--", lw=0.8)
    axes[0].set_xlabel("Uniform IVT (kg m⁻¹ s⁻¹)")
    axes[0].set_ylabel("ReLU(conv1) response")
    axes[0].set_title("Level and mixed filters on uniform fields", loc="left")
    im = axes[1].imshow(dr["edge_response"].T, aspect="auto", cmap=HEAT_CMAP,
                        extent=[dr["edge_angles"][0], dr["edge_angles"][-1], len(table) - 0.5, -0.5])
    axes[1].set_xlabel("Step-edge direction (deg, IVT rising toward)")
    axes[1].set_ylabel("Filter")
    axes[1].set_title("Step edges 100 → 500", loc="left")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    im = axes[2].imshow(dr["ridge_response"][0].T, aspect="auto", cmap=HEAT_CMAP,
                        extent=[dr["ridge_angles"][0], dr["ridge_angles"][-1], len(table) - 0.5, -0.5])
    axes[2].set_xlabel("Ridge orientation (deg)")
    axes[2].set_title(f"Gaussian ridges, half-width {dr['ridge_halfwidths_deg'][0]:.0f}°, peak 500", loc="left")
    axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    _save(fig, path)


def plot_logistic_boundary(lb: dict, table: pd.DataFrame, icfg, path):
    fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
    cs = ax.contourf(lb["grid_max"], lb["grid_mean"], lb["prob"], levels=np.linspace(0, 1, 11), cmap=SEQ_CMAP)
    ax.contour(lb["grid_max"], lb["grid_mean"], lb["prob"], levels=[lb["threshold"]], colors=[LOG_COLOR],
               linewidths=2)
    for v in REF_IVT:
        ax.axvline(v, color=INK_2, ls="--", lw=0.8)
    prim = table[(table["seed"] == icfg.primary_seed) & (table["level_index"] >= icfg.level_index_mixed)
                 & (table["sum_w"] > 0) & (table["ivt_star"] > 0)]
    for v in prim["ivt_star"]:
        if v < lb["grid_max"][-1]:
            ax.axvline(v, color=CNN_COLOR, lw=0.8, alpha=0.7)
    ax.set_xlabel("Patch max IVT (kg m⁻¹ s⁻¹)")
    ax.set_ylabel("Patch mean IVT (kg m⁻¹ s⁻¹)")
    ax.set_title(f"Logistic P(AR) at ecc = {lb['ecc_median_positive']:.2f}; orange: p* = "
                 f"{lb['threshold']:.2f}; blue: conv1 IVT*", loc="left", fontsize=8)
    fig.colorbar(cs, ax=ax, label="P(AR)")
    _save(fig, path)


# --- Phase 2 ----------------------------------------------------------------
def plot_dissection_counts(table: pd.DataFrame, icfg, path):
    from .dissection import CONCEPTS
    from .common import CONV_LAYERS
    lab = table[table["labelled"]]
    fig, axes = plt.subplots(1, len(CONV_LAYERS), figsize=(12, 3.6), sharey=True, constrained_layout=True)
    x = np.arange(len(CONCEPTS))
    for ax, layer in zip(axes, CONV_LAYERS):
        tr = lab[(lab["layer"] == layer) & (lab["kind"] == "trained")]
        rd = lab[(lab["layer"] == layer) & (lab["kind"] == "random")]
        n_tr = max(table[table["kind"] == "trained"]["net"].nunique(), 1)
        n_rd = max(table[table["kind"] == "random"]["net"].nunique(), 1)
        ct = tr.groupby("best_concept").size().reindex(CONCEPTS, fill_value=0) / n_tr
        cr = rd.groupby("best_concept").size().reindex(CONCEPTS, fill_value=0) / n_rd
        ax.bar(x - 0.2, ct.values, 0.4, color=CNN_COLOR, label="trained (mean over seeds)")
        ax.bar(x + 0.2, cr.values, 0.4, color=RANDOM_COLOR, label="random init")
        ax.set_xticks(x)
        ax.set_xticklabels(CONCEPTS, rotation=45, ha="right")
        ax.set_title(layer, loc="left")
    axes[0].set_ylabel(f"Channels labelled (IoU ≥ {icfg.iou_floor})")
    axes[0].legend(frameon=False)
    _save(fig, path)


def plot_importance_vs_iou(table: pd.DataFrame, abl: pd.DataFrame, path):
    t = table[table["layer"] == "conv3"].set_index("channel")
    a = abl.set_index("channel")
    fig, ax = plt.subplots(figsize=(5.6, 4), constrained_layout=True)
    concepts = sorted(t["best_concept"].unique())
    cmap = plt.get_cmap("tab10")
    for n, c in enumerate(concepts):
        sel = t["best_concept"] == c
        ax.scatter(t.loc[sel, "best_iou"], -a.loc[t.index[sel], "delta_auc"], s=22, color=cmap(n % 10), label=c)
    ax.set_xlabel("Best IoU with a physical mask")
    ax.set_ylabel("AUC drop when the channel is zeroed")
    ax.set_title("Block-3 channels: importance vs interpretability", loc="left")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, path)


def plot_exemplars(X: np.ndarray, ex: dict, abl: pd.DataFrame, path, n_channels: int = 8):
    top = abl.sort_values("delta_auc")["channel"].head(n_channels).tolist()
    n_ex = ex["rows"].shape[1]
    fig, axes = plt.subplots(len(top), n_ex, figsize=(1.3 * n_ex, 1.4 * len(top)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, c in enumerate(top):
        for k in range(n_ex):
            ax = axes[r, k]
            _patch(ax, np.expm1(X[ex["rows"][c, k]]), norm=LogNorm(vmin=20, vmax=1500))
            if k == 0:
                ax.set_ylabel(f"ch {c}", fontsize=8)
    fig.suptitle("Top training exemplars of the most important block-3 channels (IVT, log scale)", fontsize=9)
    _save(fig, path)


def plot_actmax(fields: np.ndarray, table: pd.DataFrame, path):
    n = len(fields)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.4 * cols, 1.5 * rows), constrained_layout=True)
    t = table.set_index("channel")
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        if k >= n:
            ax.axis("off")
            continue
        _patch(ax, fields[k], norm=LogNorm(vmin=20, vmax=1500))
        lab = t.loc[k, "best_concept"] if k in t.index else ""
        ax.set_title(f"{k} {lab}", fontsize=7)
    fig.suptitle("Activation maximization, block-3 channels (IVT 0–1,500; illustration only)", fontsize=9)
    _save(fig, path)


def plot_head_maps(sw: dict, comps: dict, path):
    panels = [("Weight norm per location", sw["weight_norm"], HEAT_CMAP, None),
              ("First-order AR direction (w2·W1)", sw["first_order"], DIV_CMAP, "div")]
    for o in ("hit", "miss", "false_alarm", "correct_negative"):
        if o in comps:
            panels.append((f"Mean logit contribution: {o}", comps[o], DIV_CMAP, "div"))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.9), constrained_layout=True)
    for ax, (title, a, cmap, kind) in zip(axes, panels):
        im = _patch(ax, a, cmap=cmap, norm=_div_norm(a) if kind else None)
        ax.set_title(title, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("Dense head on the 8 × 8 block-3 grid (north up, west left)", fontsize=9)
    _save(fig, path)


def plot_unit_concepts(cc: pd.DataFrame, abl: pd.DataFrame, concepts, path):
    order = abl.sort_values("delta_auc")["unit"].to_numpy()
    M = cc.set_index("unit").loc[order, list(concepts)].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 9), constrained_layout=True)
    im = ax.imshow(M, aspect="auto", cmap=DIV_CMAP, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(concepts)))
    ax.set_xticklabels(concepts, rotation=60, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{u} (ΔAUC {abl.set_index('unit').loc[u, 'delta_auc']:+.3f})" for u in order],
                       fontsize=5)
    ax.grid(False)
    ax.set_title("Hidden units (most important first) vs concepts, Spearman ρ", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.5)
    _save(fig, path)


# --- Phase 3 ----------------------------------------------------------------
def plot_probe_matrix(matrix: pd.DataFrame, primary: int, path):
    from .probes import PROBE_LAYERS
    m = matrix[matrix["seed"] == primary]
    targets = list(dict.fromkeys(m["target"]))
    cols = [("input_stats", "input")] + [(f"seed{primary}", l) for l in PROBE_LAYERS] + \
        [("random0", l) for l in PROBE_LAYERS]
    M = np.full((len(targets), len(cols)), np.nan)
    for a, t in enumerate(targets):
        for b, (net, layer) in enumerate(cols):
            v = m[(m["target"] == t) & (m["net"] == net) & (m["layer"] == layer)]["test"]
            if len(v):
                M[a, b] = v.iloc[0]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(targets) + 2), constrained_layout=True)
    im = ax.imshow(M, aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=1, interpolation="nearest")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if np.isfinite(M[a, b]):
                ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[a, b] > 0.6 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["input stats"] + [f"trained {l}" for l in PROBE_LAYERS] +
                       [f"random {l}" for l in PROBE_LAYERS], rotation=40, ha="right")
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(targets)
    ax.grid(False)
    ax.set_title("Probe performance on test (R² continuous, AUC binary, accuracy position)", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6)
    _save(fig, path)


def plot_logit_pdp(decomp: dict, path):
    pdp = decomp["pdp"]
    fig, axes = plt.subplots(1, len(pdp) + 1, figsize=(3 * (len(pdp) + 1), 3.2), constrained_layout=True)
    for ax, (k, v) in zip(axes, pdp.items()):
        ax.plot(v["grid"], v["logit"], color=CNN_COLOR)
        ax.set_xlabel(k)
    axes[0].set_ylabel("Additive-model logit (others at median)")
    r2 = decomp["r2"]
    names = list(r2)
    axes[-1].barh(range(len(names)), [r2[n]["test_r2"] for n in names], color=CNN_COLOR)
    axes[-1].set_yticks(range(len(names)))
    axes[-1].set_yticklabels(names)
    axes[-1].set_xlabel("Test R² of the logit")
    axes[-1].set_xlim(0, 1)
    _save(fig, path)


def plot_tcav(df: pd.DataFrame, path):
    layers = list(dict.fromkeys(df["layer"]))
    concepts = list(dict.fromkeys(df["concept"]))
    fig, axes = plt.subplots(1, len(layers), figsize=(5.2 * len(layers), 3.4), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, layer in zip(axes, layers):
        d = df[df["layer"] == layer]
        for n, c in enumerate(concepts):
            dc = d[d["concept"] == c]
            ax.scatter(dc["tcav_mean"], np.full(len(dc), n) + np.linspace(-0.15, 0.15, len(dc)),
                       color=np.where(dc["significant"], CNN_COLOR, RANDOM_COLOR), s=24)
        ax.axvline(0.5, color=INK_2, ls="--", lw=1)
        ax.axvspan(d["null_mean"].mean() - d["null_sd"].mean(), d["null_mean"].mean() + d["null_sd"].mean(),
                   color=GRID, alpha=0.6, lw=0)
        ax.set_yticks(range(len(concepts)))
        ax.set_yticklabels(concepts)
        ax.set_xlim(0, 1)
        ax.set_xlabel("TCAV score for the AR logit")
        ax.set_title(layer, loc="left")
    fig.suptitle("TCAV by seed (blue: significant after Bonferroni; band: random-CAV null ± sd)", fontsize=9)
    _save(fig, path)


# --- Phase 4 ----------------------------------------------------------------
def plot_cascade(cascades: dict, icfg, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    cmap = plt.get_cmap("tab10")
    for n, (m, rows) in enumerate(cascades.items()):
        ax.plot(range(len(rows) + 1), [1.0] + [r["median_spearman"] for r in rows], "o-", color=cmap(n % 10),
                label=m, lw=1.5, ms=4)
    stages = ["trained"] + [r["stage"] for r in next(iter(cascades.values()))]
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=30, ha="right")
    ax.axhline(icfg.fid_random_spearman_max, color=INK_2, ls="--", lw=1)
    ax.set_ylabel("Median Spearman with trained map")
    ax.set_title("Cascading randomization, head first", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, path)


def plot_relevance_budget(by_outcome: pd.DataFrame, passing: list, path):
    from .grading import REGIONS
    methods = list(dict.fromkeys(by_outcome["method"]))
    outcomes = [o for o in ("hit", "miss", "false_alarm", "correct_negative") if o in set(by_outcome["outcome"])]
    fig, axes = plt.subplots(1, len(methods), figsize=(2.4 * len(methods), 3.6), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        d = by_outcome[by_outcome["method"] == m].set_index("outcome").reindex(outcomes)
        bottom = np.zeros(len(outcomes))
        for reg in REGIONS:
            v = d[f"frac_{reg}"].to_numpy(float)
            ax.bar(range(len(outcomes)), v, bottom=bottom, color=REGION_COLORS[reg], label=reg)
            bottom += np.nan_to_num(v)
        ax.set_xticks(range(len(outcomes)))
        ax.set_xticklabels([o.replace("_", "\n") for o in outcomes], fontsize=7)
        ax.set_title(f"{m}{'' if m in passing else ' (failed)'}", fontsize=8, loc="left")
    axes[0].set_ylabel("Share of positive relevance")
    axes[-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, path)


def plot_attribution_examples(X, regions, maps: dict, outcome, path, per_outcome: int = 1):
    picks = []
    for o in ("hit", "miss", "false_alarm", "correct_negative"):
        idx = np.flatnonzero(np.asarray(outcome) == o)
        picks += [(o, int(i)) for i in idx[:per_outcome]]
    methods = list(maps)
    fig, axes = plt.subplots(len(picks), len(methods) + 1, figsize=(1.9 * (len(methods) + 1), 2.0 * len(picks)),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, (o, i) in enumerate(picks):
        ax = axes[r, 0]
        _patch(ax, np.expm1(X[i]), norm=LogNorm(vmin=20, vmax=1500))
        ax.contour(regions["ar"][i], levels=[0.5], colors=[INK], linewidths=1)
        if regions["nearmiss"][i].any():
            ax.contour(regions["nearmiss"][i], levels=[0.5], colors=[LOG_COLOR], linewidths=1)
        ax.set_ylabel(o.replace("_", " "), fontsize=8)
        if r == 0:
            ax.set_title("IVT, AR (black), near-miss (orange)", fontsize=7)
        for c, m in enumerate(methods, start=1):
            a = maps[m][i]
            _patch(axes[r, c], a, cmap=DIV_CMAP if (a < 0).any() else HEAT_CMAP,
                   norm=_div_norm(a) if (a < 0).any() else None)
            axes[r, c].contour(regions["ar"][i], levels=[0.5], colors=[INK], linewidths=0.6)
            if r == 0:
                axes[r, c].set_title(m, fontsize=8)
    _save(fig, path)


def plot_storm_relative(composites: dict, path):
    methods = list(composites)
    fig, axes = plt.subplots(len(methods), 3, figsize=(8.4, 2.8 * len(methods)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, m in enumerate(methods):
        c = composites[m]
        im = _patch(axes[r, 0], c["ivt"], cmap=SEQ_CMAP)
        fig.colorbar(im, ax=axes[r, 0], shrink=0.7)
        im = _patch(axes[r, 1], c["ar"], cmap=SEQ_CMAP, vmin=0, vmax=1)
        fig.colorbar(im, ax=axes[r, 1], shrink=0.7)
        im = _patch(axes[r, 2], c["rel"], cmap=HEAT_CMAP)
        fig.colorbar(im, ax=axes[r, 2], shrink=0.7)
        axes[r, 0].set_ylabel(m, fontsize=8)
        if r == 0:
            axes[r, 0].set_title("Mean IVT", fontsize=8)
            axes[r, 1].set_title("AR frequency", fontsize=8)
            axes[r, 2].set_title("Mean normalized relevance", fontsize=8)
    fig.suptitle("Storm-relative composites: axis along +x (downstream right), poleward side up", fontsize=9)
    _save(fig, path)
