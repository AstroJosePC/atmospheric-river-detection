"""All figures. Stage 05 calls run_plots; stage 04 calls the saliency plotters.

Color roles: models use one fixed categorical order (SimpleCNN, logistic,
pixel-fraction, climatology); IVT magnitude uses a single-hue sequential ramp;
signed differences use a diverging ramp centred on zero.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, ScalarFormatter  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

MODELS = [  # (key, label, color, linestyle)
    ("cnn", "SimpleCNN", "#2a78d6", "-"),
    ("logistic", "Logistic (max, mean, ecc)", "#eb6834", "-"),
    ("pixel_fraction", "Pixel-fraction rule", "#1baf7a", "-"),
    ("climatology", "Climatology", "#eda100", "--"),
]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"
NAIVE_COLOR = "#eb6834"
AR_COLOR = "#0b0b0b"
SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu_r"
HEAT_CMAP = "magma"


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 150, "savefig.dpi": 200,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


_style()


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def _map_aspect(ax, lats):
    ax.set_aspect(1.0 / np.cos(np.deg2rad(np.mean(lats))))
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.grid(False)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def plot_roc(pred: dict, metrics_test: list, path):
    auc = {r["model"]: r["auc"] for r in metrics_test}
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls=":", zorder=0)
    for key, label, color, ls in MODELS:
        if key == "climatology":
            continue  # constant forecast: the diagonal
        fpr, tpr, _ = roc_curve(pred["y_test"], pred[f"s_{key}"])
        ax.plot(fpr, tpr, color=color, ls=ls, label=f"{label} (AUC {auc.get(label, np.nan):.2f})")
    legacy = [r for r in metrics_test if r["model"].startswith("Pixel-fraction >=")]
    if legacy:
        r = legacy[0]
        ax.plot(r["pofd"], r["pod"], "o", ms=8, color=INK, mfc="white", mew=1.6,
                label="Legacy 10% rule (single point)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (POFD)")
    ax.set_ylabel("True positive rate (POD)")
    ax.set_title("ROC on the chronological test split")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, path)


def reliability_bins(y, p, edges, min_count: int = 5):
    """Mean forecast and observed frequency per bin, dropping bins with < min_count forecasts."""
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    mean_p, frac = [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() >= min_count:
            mean_p.append(float(np.mean(p[sel])))
            frac.append(float(np.mean(y[sel])))
    return np.array(mean_p), np.array(frac)


def plot_reliability(pred: dict, metrics_test: list, path, n_bins: int = 10, min_count: int = 5):
    bss = {r["model"]: r["bss"] for r in metrics_test}
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(4.6, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls=":", zorder=0, label="Perfect reliability")
    ybar = float(np.mean(pred["y_test"]))
    ax.axhline(ybar, color=INK_2, lw=0.8, ls="--", zorder=0)
    ax.text(0.98, ybar + 0.015, "test climatology", ha="right", va="bottom", color=INK_2, fontsize=7)
    edges = np.linspace(0, 1, n_bins + 1)
    for key, label, color, ls in MODELS:
        p = pred[f"p_{key}"]
        if key != "climatology":
            mean_p, frac = reliability_bins(pred["y_test"], p, edges, min_count)
            ax.plot(mean_p, frac, color=color, ls=ls, marker="o", ms=4,
                    label=f"{label} (BSS {bss.get(label, np.nan):+.2f})")
        else:
            ax.plot([p[0]], [ybar], marker="D", ms=7, color=color, ls="none",
                    label=f"{label} (BSS {bss.get(label, np.nan):+.2f})")
        counts, _ = np.histogram(p, bins=edges)
        axh.step(edges[:-1], np.maximum(counts, 0.8), where="post", color=color, ls=ls, lw=1.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed AR frequency")
    ax.set_title(f"Reliability diagram (test split; bins with >= {min_count} forecasts)")
    ax.legend(loc="upper left", frameon=False)
    axh.set_yscale("log")
    axh.set_xlabel("Forecast probability")
    axh.set_ylabel("Count")
    _save(fig, path)


def plot_training_history(history: dict, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(history["epoch"], history["train_loss"], color=MODELS[0][2], label="Train")
    ax.plot(history["epoch"], history["val_loss"], color=MODELS[1][2], label="Validation")
    ax.axvline(history["best_epoch"], color=INK_2, lw=0.8, ls="--")
    ax.text(history["best_epoch"], ax.get_ylim()[1], " best", va="top", color=INK_2, fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("SimpleCNN training history")
    ax.legend(frameon=False)
    _save(fig, path)


# --------------------------------------------------------------------------
# Physics and labels
# --------------------------------------------------------------------------
def plot_ivt_verification(fields, path, max_points: int = 300_000):
    lats, lons = fields["latitude"].values, fields["longitude"].values
    comp = fields["ivt"].values
    native = fields["ivt_native"].values
    unmasked = fields["ivt_unmasked"].values

    a, b = native.ravel(), comp.ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(0)
    if len(a) > max_points:
        idx = rng.choice(len(a), max_points, replace=False)
        a_s, b_s = a[idx], b[idx]
    else:
        a_s, b_s = a, b
    bias = float(np.mean(b - a))
    rmse = float(np.sqrt(np.mean((b - a) ** 2)))
    r = float(np.corrcoef(a, b)[0, 1])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    ax = axes[0]
    hb = ax.hexbin(a_s, b_s, gridsize=60, bins="log", cmap=SEQ_CMAP, mincnt=1)
    top = float(np.percentile(np.concatenate([a, b]), 99.9))
    ax.plot([0, top], [0, top], color=INK, lw=1, ls="--")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("ERA5 native IVT (kg m$^{-1}$ s$^{-1}$)")
    ax.set_ylabel("Computed IVT, sp-masked (kg m$^{-1}$ s$^{-1}$)")
    ax.set_title("(a) Computed vs ERA5 vertical integral")
    ax.text(0.03, 0.97, f"bias {bias:+.1f}\nRMSE {rmse:.1f}\nr {r:.3f}", transform=ax.transAxes,
            va="top", fontsize=8, color=INK)
    fig.colorbar(hb, ax=ax, label="Count", shrink=0.85)

    for ax, field, title in (
        (axes[1], np.nanmean(comp - native, axis=0), "(b) Mean computed - native"),
        (axes[2], np.nanmean(comp - unmasked, axis=0), "(c) Mean sp-masked - unmasked (terrain)"),
    ):
        lim = float(np.nanpercentile(np.abs(field), 99)) or 1.0
        pm = ax.pcolormesh(lons, lats, field, cmap=DIV_CMAP, shading="auto",
                           norm=TwoSlopeNorm(0.0, -lim, lim))
        fig.colorbar(pm, ax=ax, label="kg m$^{-1}$ s$^{-1}$", shrink=0.85)
        ax.set_title(title)
        _map_aspect(ax, lats)
    fig.suptitle("IVT quadrature check")
    _save(fig, path)
    return {"bias": bias, "rmse": rmse, "r": r}


def _label_panel(ax, fields, k, title):
    lats, lons = fields["latitude"].values, fields["longitude"].values
    ivt = fields[fields.attrs.get("ivt_source", "ivt")].values[k]
    pm = ax.pcolormesh(lons, lats, ivt, cmap=SEQ_CMAP, shading="auto", vmin=0,
                       vmax=max(800.0, float(np.nanpercentile(ivt, 99.5))))
    ax.contour(lons, lats, fields["naive_mask"].values[k], levels=[0.5], colors=NAIVE_COLOR,
               linewidths=1.2)
    ax.contour(lons, lats, fields["ar_mask"].values[k], levels=[0.5], colors=AR_COLOR,
               linewidths=1.8)
    ts = pd.Timestamp(fields["time"].values[k]).strftime("%Y-%m-%d %HZ")
    ax.set_title(f"{title}\n{ts}")
    _map_aspect(ax, lats)
    return pm


def plot_label_comparison(fields, path, time_window=None):
    naive = fields["naive_mask"].values.astype(bool)
    ar = fields["ar_mask"].values.astype(bool)
    times = pd.DatetimeIndex(fields["time"].values)
    sel = np.ones(len(times), bool)
    if time_window is not None:
        sel = (times >= time_window[0]) & (times <= time_window[1])
        if not sel.any():
            sel[:] = True
    naive_only = np.where(sel, (naive & ~ar).sum(axis=(1, 2)), -1)
    ar_area = np.where(sel, ar.sum(axis=(1, 2)), -1)
    k1, k2 = int(np.argmax(ar_area)), int(np.argmax(naive_only))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    pm = _label_panel(axes[0], fields, k1, "Largest geometric AR coverage")
    _label_panel(axes[1], fields, k2, "Largest naive-only (non-AR) area")
    fig.colorbar(pm, ax=axes, label="IVT (kg m$^{-1}$ s$^{-1}$)", shrink=0.85)
    handles = [plt.Line2D([], [], color=NAIVE_COLOR, lw=1.2, label="IVT >= 250 (naive mask)"),
               plt.Line2D([], [], color=AR_COLOR, lw=1.8, label="Geometric AR mask M_AR")]
    axes[0].legend(handles=handles, loc="lower left", frameon=True, framealpha=0.9)
    _save(fig, path)


def _plain_log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())


def plot_object_geometry(objects: pd.DataFrame, cfg, path):
    if objects.empty:
        print("No IVT objects to plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    is_ar = objects["is_ar"].astype(bool)
    for mask, label, color in ((~is_ar, "Rejected", "#9b9a94"), (is_ar, "AR", MODELS[0][2])):
        sub = objects[mask]
        axes[0].scatter(sub["length_km"], sub["aspect_ratio"], s=10, alpha=0.6, color=color,
                        edgecolors="white", linewidths=0.4, label=f"{label} (n={len(sub)})")
        axes[1].scatter(sub["centroid_lat"], sub["length_km"], s=10, alpha=0.6, color=color,
                        edgecolors="white", linewidths=0.4, label=label)
    axes[0].axvline(cfg.min_length_km, color=INK_2, lw=0.9, ls="--")
    axes[0].axhline(cfg.min_aspect_ratio, color=INK_2, lw=0.9, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Major-axis length (km)")
    axes[0].set_ylabel("Aspect ratio (length / width)")
    axes[0].set_title("IVT >= 250 objects: shape criteria")
    axes[0].legend(frameon=False)
    axes[1].axvline(cfg.min_centroid_lat, color=INK_2, lw=0.9, ls="--")
    axes[1].axhline(cfg.min_length_km, color=INK_2, lw=0.9, ls="--")
    axes[1].set_yscale("log")
    _plain_log_ticks(axes[0].xaxis, [250, 500, 1000, 2000, 5000, 10000])
    _plain_log_ticks(axes[0].yaxis, [1, 2, 5, 10, 20])
    _plain_log_ticks(axes[1].yaxis, [250, 500, 1000, 2000, 5000, 10000])
    axes[1].set_xlabel("Centroid latitude (deg N)")
    axes[1].set_ylabel("Major-axis length (km)")
    axes[1].set_title("Latitude criterion")
    _save(fig, path)


def plot_gallery(d: dict, cfg, path, n: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = d["y"].astype(bool)
    naive = d["naive_frac"] >= cfg.naive_coverage
    rows = [("Geometric AR (y = 1)", np.where(y)[0]),
            ("IVT >= 250 but not an AR", np.where(naive & ~y)[0]),
            ("Background", np.where(~naive & ~y)[0])]
    vmax = float(np.percentile(d["X"], 99.5))
    fig, axes = plt.subplots(3, n, figsize=(2.1 * n, 6.8))
    for r, (title, idx) in enumerate(rows):
        pick = rng.choice(idx, min(n, len(idx)), replace=False) if len(idx) else []
        for c in range(n):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if c >= len(pick):
                ax.axis("off")
                continue
            k = pick[c]
            ax.imshow(d["X"][k], cmap=SEQ_CMAP, vmin=0, vmax=vmax)
            if d["M"][k].max() > 0:
                ax.contour(d["M"][k], levels=[0.5], colors=AR_COLOR, linewidths=1.0)
            ax.set_xlabel(f"{d['lat'][k]:.0f}N {abs(d['lon'][k]):.0f}W\n"
                          f"naive {d['naive_frac'][k]:.2f}", fontsize=7)
        axes[r, 0].set_ylabel(title, fontsize=8)
    fig.suptitle("log(1 + IVT) patches; black contour = M_AR", y=0.995)
    fig.tight_layout()
    _save(fig, path)


def plot_class_separation(d: dict, cfg, path):
    y = d["y"].astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(0, 1, 31)
    for mask, label, color in ((y, "Geometric AR", MODELS[0][2]), (~y, "Non-AR", MODELS[1][2])):
        axes[0].hist(d["naive_frac"][mask], bins=bins, density=True, alpha=0.55, color=color,
                     label=f"{label} (n={mask.sum()})", edgecolor="white", linewidth=0.5)
        axes[1].hist(d["X"][mask].mean(axis=(1, 2)), bins=30, density=True, alpha=0.55,
                     color=color, label=label, edgecolor="white", linewidth=0.5)
    axes[0].axvline(cfg.naive_coverage, color=INK, lw=1, ls="--")
    axes[0].text(cfg.naive_coverage, axes[0].get_ylim()[1], " legacy 10% rule", va="top",
                 fontsize=7, color=INK)
    axes[0].set_xlabel("Fraction of patch pixels with IVT >= 250")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Legacy pixel-fraction rule vs geometric labels")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Mean log(1 + IVT) per patch")
    axes[1].set_title("Mean intensity by class")
    _save(fig, path)


# --------------------------------------------------------------------------
# Saliency
# --------------------------------------------------------------------------
def plot_saliency_examples(X, M, maps: dict, probs, path):
    cols = [("gradient", "Vanilla gradient"), ("smoothgrad", "SmoothGrad (trained)"),
            ("smoothgrad_random", "SmoothGrad (random net)"),
            ("input_x_gradient", "Input x Gradient")]
    n = len(X)
    fig, axes = plt.subplots(n, 1 + len(cols), figsize=(2.3 * (1 + len(cols)), 2.3 * n),
                             squeeze=False)
    for r in range(n):
        ax = axes[r, 0]
        ax.imshow(X[r], cmap=SEQ_CMAP)
        ax.contour(M[r], levels=[0.5], colors=AR_COLOR, linewidths=1.0)
        ax.set_ylabel(f"p = {probs[r]:.2f}", fontsize=8)
        if r == 0:
            ax.set_title("log(1 + IVT), M_AR")
        for c, (key, title) in enumerate(cols, start=1):
            ax = axes[r, c]
            s = maps[key][r]
            ax.imshow(s / (s.max() or 1.0), cmap=HEAT_CMAP, vmin=0, vmax=1)
            ax.contour(M[r], levels=[0.5], colors="#86b6ef", linewidths=0.8)
            if r == 0:
                ax.set_title(title)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.tight_layout()
    _save(fig, path)


def plot_scr_distribution(scr: dict, path):
    order = [("smoothgrad", "SmoothGrad\ntrained", MODELS[0][2]),
             ("smoothgrad_random", "SmoothGrad\nrandom", "#9b9a94"),
             ("input_x_gradient", "Input x Grad\ntrained", MODELS[0][2]),
             ("input_x_gradient_random", "Input x Grad\nrandom", "#9b9a94"),
             ("gradient", "Vanilla grad\ntrained", MODELS[0][2])]
    data = [scr[k][np.isfinite(scr[k])] for k, _, _ in order]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    parts = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55)
    for patch, (_, _, color) in zip(parts["boxes"], order):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(INK_2)
    for med in parts["medians"]:
        med.set_color(INK)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([lbl for _, lbl, _ in order])
    ax.axhline(1.0, color=INK, lw=1, ls="--")
    ax.text(0.55, 1.0, "no AR preference", va="bottom", ha="left", fontsize=7, color=INK_2)
    ax.set_ylabel("Saliency concentration ratio (SCR)")
    ax.set_title("Is the network's sensitivity concentrated on M_AR?")
    _save(fig, path)


# --------------------------------------------------------------------------
# Stage 05
# --------------------------------------------------------------------------
def run_plots(cfg) -> None:
    import xarray as xr

    from .patches import load_split
    from .train import load_checkpoint

    figs = cfg.figures_dir
    metrics_path = cfg.results_dir / "metrics.json"
    pred_path = cfg.results_dir / "test_predictions.npz"
    if not metrics_path.exists() or not pred_path.exists():
        raise FileNotFoundError("Run 03_train_model.py first (metrics/predictions missing)")

    summary = json.loads(metrics_path.read_text())
    with np.load(pred_path) as z:
        pred = {k: z[k] for k in z.files}
    plot_roc(pred, summary["test"], figs / "fig_roc.png")
    plot_reliability(pred, summary["test"], figs / "fig_reliability.png")

    _, ckpt = load_checkpoint(cfg.checkpoint_path)
    plot_training_history(ckpt["history"], figs / "fig_training_history.png")

    test = load_split(cfg.processed_dir / "test.npz")
    plot_gallery(test, cfg, figs / "fig_gallery.png", seed=cfg.seed)
    plot_class_separation(test, cfg, figs / "fig_class_separation.png")

    objects = pd.read_csv(cfg.processed_dir / "ivt_objects.csv")
    plot_object_geometry(objects, cfg, figs / "fig_object_geometry.png")

    check_path = cfg.processed_dir / "ivt_check.nc"
    if check_path.exists():
        with xr.open_dataset(check_path) as check:
            check = check.load()
        stats = plot_ivt_verification(check, figs / "fig_ivt_verification.png")
        stats["n_times"] = int(check.sizes["time"])
        (cfg.results_dir / "ivt_verification.json").write_text(json.dumps(stats, indent=2))
    else:
        print(f"No {check_path.name}; skipping the IVT verification figure")

    window = cfg.split_windows()["test"]
    with xr.open_dataset(cfg.processed_dir / "fields.nc") as fields:
        fields = fields.sel(time=slice(*window)).load()
    plot_label_comparison(fields, figs / "fig_label_comparison.png", time_window=window)
