"""Phase 2a: channel dissection, exemplars, activation maximization, channel ablation.

Network Dissection (Bau et al. 2017) adapted to physical masks: each channel's
activation map is thresholded at its top quantile over training patches,
upsampled to the 64 x 64 patch, and compared with concept masks by
dataset-wide intersection-over-union. A randomly initialized network gives the
control level of alignment (random convolutions already respond to IVT level).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .. import metrics
from . import plots
from .common import (CONV_LAYERS, Hooks, LAYERS, grad_device, load_data, load_model, logits,
                     random_model, sigmoid, standardize)
from .concepts import load_masks, region_masks
from .config import InterpretConfig

CONCEPTS = ("ar", "ivt250", "ivt250_not_ar", "core750", "nearmiss", "boundary", "flank", "land")


def channel_thresholds(model, Z: np.ndarray, icfg: InterpretConfig, device, seed: int = 0) -> dict:
    """Per-channel activation quantile over a sample of spatial positions of Z."""
    rng = np.random.default_rng(seed)
    vals = {n: [] for n in CONV_LAYERS}
    model = model.to(device).eval()
    for k in range(0, len(Z), icfg.batch_size):
        xb = torch.as_tensor(Z[k:k + icfg.batch_size]).unsqueeze(1).to(device)
        with torch.no_grad(), Hooks(model, CONV_LAYERS) as h:
            model(xb)
        for n in CONV_LAYERS:
            a = h.out[n].float().cpu().numpy()                    # (B, C, h, w)
            B, C, H, W = a.shape
            flat = a.reshape(B, C, H * W)
            pos = rng.integers(0, H * W, size=(B, min(icfg.dissect_positions_per_patch, H * W)))
            vals[n].append(np.take_along_axis(flat, pos[:, None, :].repeat(C, 1), axis=2)
                           .transpose(1, 0, 2).reshape(C, -1))
    return {n: np.quantile(np.concatenate(v, axis=1), icfg.dissect_quantile, axis=1) for n, v in vals.items()}


def dissect(model, Z: np.ndarray, regions: dict, thresholds: dict, icfg: InterpretConfig, device) -> dict:
    """{layer: (C, K) IoU} between thresholded channels and the concept masks."""
    model = model.to(device).eval()
    P = Z.shape[-1]
    K = len(CONCEPTS)
    inter = {n: torch.zeros(len(thresholds[n]), K, dtype=torch.float64) for n in CONV_LAYERS}
    act_area = {n: torch.zeros(len(thresholds[n]), dtype=torch.float64) for n in CONV_LAYERS}
    mask_area = torch.zeros(K, dtype=torch.float64)
    for k in range(0, len(Z), icfg.batch_size):
        sl = slice(k, k + icfg.batch_size)
        xb = torch.as_tensor(Z[sl]).unsqueeze(1).to(device)
        m = torch.as_tensor(np.stack([regions[c][sl] for c in CONCEPTS], axis=1), dtype=torch.float32)
        mask_area += m.sum(dim=(0, 2, 3)).double()
        with torch.no_grad(), Hooks(model, CONV_LAYERS) as h:
            model(xb)
        for n in CONV_LAYERS:
            a = h.out[n].float().cpu()
            if a.shape[-1] != P:
                a = F.interpolate(a, size=(P, P), mode="bilinear", align_corners=False)
            on = (a > torch.as_tensor(thresholds[n], dtype=torch.float32)[None, :, None, None]).float()
            act_area[n] += on.sum(dim=(0, 2, 3)).double()
            inter[n] += torch.einsum("bchw,bkhw->ck", on, m).double()
    out = {}
    for n in CONV_LAYERS:
        union = act_area[n][:, None] + mask_area[None, :] - inter[n]
        out[n] = (inter[n] / union.clamp_min(1)).numpy()
    return out


def label_channels(iou: dict, floor: float) -> pd.DataFrame:
    rows = []
    for n, M in iou.items():
        for c in range(M.shape[0]):
            k = int(np.argmax(M[c]))
            rows.append({"layer": n, "channel": c, "best_concept": CONCEPTS[k], "best_iou": float(M[c, k]),
                         "labelled": bool(M[c, k] >= floor),
                         **{f"iou_{name}": float(M[c, j]) for j, name in enumerate(CONCEPTS)}})
    return pd.DataFrame(rows)


def exemplars(model, Z: np.ndarray, rows: np.ndarray, n: int, device, batch_size: int) -> dict:
    """Top-n patches (by max activation) per channel of every conv layer."""
    model = model.to(device).eval()
    peak = {l: [] for l in CONV_LAYERS}
    for k in range(0, len(Z), batch_size):
        xb = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1).to(device)
        with torch.no_grad(), Hooks(model, CONV_LAYERS) as h:
            model(xb)
        for l in CONV_LAYERS:
            peak[l].append(h.out[l].amax(dim=(2, 3)).float().cpu().numpy())
    out = {}
    for l in CONV_LAYERS:
        p = np.concatenate(peak[l])                     # (N, C)
        top = np.argsort(-p, axis=0)[:n].T              # (C, n)
        out[l] = {"rows": rows[top], "activation": np.take_along_axis(p.T, top, axis=1)}
    return out


def activation_maximization(model, ckpt: dict, layer: str, icfg: InterpretConfig, device,
                            seed: int = 0) -> np.ndarray:
    """Physical-range IVT fields maximizing each channel's mean activation (illustration only).

    The input is parameterized as u = log1p(IVT) clipped to [0, log1p(1500)],
    with jitter and a light blur every step (transformation robustness, Olah et
    al. 2017) and a small pull toward a 100 kg m-1 s-1 background.
    """
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    C = {"conv1": 16, "conv2": 32, "conv3": 64}[layer]
    P = ckpt["patch_size"]
    gen = torch.Generator().manual_seed(seed)
    u_bg = float(np.log1p(100.0))
    u = (u_bg + 0.3 * torch.randn(C, 1, P, P, generator=gen)).to(device).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=icfg.actmax_lr)
    g = torch.exp(-0.5 * (torch.arange(-2, 3, dtype=torch.float32) / 1.0) ** 2)
    g = (g / g.sum()).to(device)
    blur_k = (g[:, None] * g[None, :])[None, None]
    u_max = float(np.log1p(1500.0))
    idx = torch.arange(C, device=device)
    for step in range(icfg.actmax_steps):
        opt.zero_grad()
        sx, sy = [int(v) for v in torch.randint(-2, 3, (2,), generator=gen)]
        x = torch.roll(u, shifts=(sy, sx), dims=(2, 3))
        z = (x.clamp(0, u_max) - ckpt["x_mean"]) / ckpt["x_std"]
        with Hooks(model, [layer]) as h:
            model(z)
        act = h.out[layer][idx, idx].mean(dim=(1, 2))
        loss = -act.sum() + 0.05 * ((u - u_bg) ** 2).mean() * C
        loss.backward()
        opt.step()
        with torch.no_grad():
            u.copy_(F.conv2d(u, blur_k, padding=2).clamp(0, u_max))
    for p in model.parameters():
        p.requires_grad_(True)
    return np.expm1(u.detach().cpu().numpy()[:, 0])


def ablate_channels(model, Z: np.ndarray, y: np.ndarray, p_ref: np.ndarray, device, layer: str = "conv3",
                    batch_size: int = 512) -> pd.DataFrame:
    """Zero each channel of `layer` in turn; change in test AUC and BSS_ref."""
    model = model.to(device).eval()
    module = dict(model.named_modules())[LAYERS[layer]]
    base = sigmoid(logits(model, Z, device, batch_size))
    r0 = metrics.evaluate("", y, base, 0.5, p_ref=p_ref)
    C = {"conv1": 16, "conv2": 32, "conv3": 64}[layer]
    rows = []
    for c in range(C):
        handle = module.register_forward_hook(lambda _m, _i, o, c=c: o.index_fill(1, torch.tensor([c], device=o.device), 0.0))
        p = sigmoid(logits(model, Z, device, batch_size))
        handle.remove()
        r = metrics.evaluate("", y, p, 0.5, p_ref=p_ref)
        rows.append({"layer": layer, "channel": c, "delta_auc": r["auc"] - r0["auc"],
                     "delta_bss_ref": r["bss_ref"] - r0["bss_ref"],
                     "mean_abs_dp": float(np.mean(np.abs(p - base)))})
    return pd.DataFrame(rows)


def run_dissection(icfg: InterpretConfig) -> dict:
    """Dissection, exemplars, activation maximization and ablation for every seed."""
    out = icfg.phase_dir(2)
    seeds = icfg.available_seeds()
    train, test = load_data(icfg, "train"), load_data(icfg, "test")
    rng = np.random.default_rng(icfg.primary_seed)
    n_q = min(icfg.dissect_n_quantile_patches, len(train["y"]))
    q_rows = np.sort(rng.choice(len(train["y"]), n_q, replace=False))
    regions = region_masks(test["X"], load_masks(icfg, "test"), icfg.core_ivt)
    p_ref = np.full(len(test["y"]), float(train["y"].mean()))
    from .common import forward_device
    device = forward_device(icfg)

    tables, ablations, iou_all = [], [], {}
    primary_extra = {}
    nets = [(f"seed{s}", s, "trained") for s in seeds] + \
           [(f"random{r}", r, "random") for r in range(icfg.n_random_nets)]
    for tag, s, kind in nets:
        if kind == "trained":
            model, ckpt = load_model(icfg, s, "cpu")
        else:
            _, ckpt = load_model(icfg, icfg.primary_seed, "cpu")
            model = random_model(ckpt["patch_size"], s)
        Zq = standardize(train["X"][q_rows], ckpt)
        Zt = standardize(test["X"], ckpt)
        thr = channel_thresholds(model, Zq, icfg, device, seed=int(s))
        iou = dissect(model, Zt, regions, thr, icfg, device)
        iou_all[tag] = iou
        t = label_channels(iou, icfg.iou_floor)
        t.insert(0, "net", tag)
        t.insert(1, "kind", kind)
        tables.append(t)
        if kind == "trained":
            ab = ablate_channels(model, Zt, test["y"], p_ref, device, "conv3", icfg.batch_size)
            ab.insert(0, "net", tag)
            ablations.append(ab)
        print(f"{tag}: labelled channels per layer "
              f"{t[t['labelled']].groupby('layer').size().reindex(CONV_LAYERS, fill_value=0).tolist()}")
        if kind == "trained" and int(s) == int(icfg.primary_seed):
            ex = exemplars(model, Zq, q_rows, icfg.n_exemplars, device, icfg.batch_size)
            gdev = grad_device(icfg, model, Zt)
            am = activation_maximization(model, ckpt, "conv3", icfg, gdev, seed=int(s))
            primary_extra = {"exemplars": ex, "actmax": am, "model": model, "ckpt": ckpt}
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "dissection.csv", index=False)
    abl = pd.concat(ablations, ignore_index=True)
    abl.to_csv(out / "channel_ablation.csv", index=False)
    np.savez_compressed(out / "dissection_iou.npz",
                        **{f"{tag}_{l}": v for tag, d in iou_all.items() for l, v in d.items()},
                        concepts=np.array(CONCEPTS))

    ex = primary_extra["exemplars"]
    np.savez_compressed(out / "exemplars_primary.npz",
                        **{f"{l}_rows": v["rows"] for l, v in ex.items()},
                        **{f"{l}_activation": v["activation"] for l, v in ex.items()},
                        actmax_conv3=primary_extra["actmax"])
    prim = f"seed{icfg.primary_seed}"
    plots.plot_dissection_counts(table, icfg, out / "fig_dissection_counts.png")
    plots.plot_importance_vs_iou(table[table["net"] == prim], abl[abl["net"] == prim],
                                 out / "fig_importance_vs_iou.png")
    plots.plot_exemplars(train["X"], ex["conv3"], abl[abl["net"] == prim], out / "fig_exemplars_conv3.png")
    plots.plot_actmax(primary_extra["actmax"], table[(table["net"] == prim) & (table["layer"] == "conv3")],
                      out / "fig_actmax_conv3.png")
    return {"table": table, "ablation": abl, "iou": iou_all}


def h2_verdict(table: pd.DataFrame, icfg: InterpretConfig) -> dict:
    per = {}
    for tag, g in table[table["kind"] == "trained"].groupby("net"):
        gap = {l: float(g.loc[g["layer"] == l, "iou_ar"].max() - g.loc[g["layer"] == l, "iou_ivt250"].max())
               for l in CONV_LAYERS}
        c3 = g[(g["layer"] == "conv3") & g["labelled"]]
        n_ar = int((c3["best_concept"] == "ar").sum())
        n_thr = int((c3["best_concept"] == "ivt250").sum())
        per[tag] = {"gap_ar_minus_ivt250": gap, "conv3_labelled_ar": n_ar, "conv3_labelled_ivt250": n_thr,
                    "support": bool(gap["conv3"] > gap["conv1"] and n_ar > n_thr),
                    "falsify": bool(all(v < 0 for v in gap.values()))}
    need = min(icfg.min_seeds_agree, len(per))
    n_sup = sum(v["support"] for v in per.values())
    n_fal = sum(v["falsify"] for v in per.values())
    rand = table[table["kind"] == "random"]
    return {"hypothesis": "H2: depth moves channels from 'IVT above threshold' toward 'inside an AR'",
            "criterion": "best-channel IoU(AR) - IoU(IVT>=250) larger at conv3 than conv1 and more conv3 "
                         f"channels labelled AR than IVT>=250 supports; the gap negative at every depth "
                         f"falsifies; needs {need} of {len(per)} seeds",
            "per_seed": per, "n_support": n_sup, "n_falsify": n_fal,
            "random_control_labelled": {l: int(rand[(rand["layer"] == l) & rand["labelled"]].shape[0])
                                        for l in CONV_LAYERS},
            "verdict": "supported" if n_sup >= need else "falsified" if n_fal >= need else "inconclusive"}
