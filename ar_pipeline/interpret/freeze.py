"""Phase 0: freeze the reference, reproduce the article's table, train extra seeds,
score the seed ensemble with block-bootstrap intervals, and check the filled set.
"""

from __future__ import annotations

import dataclasses
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn

from .. import metrics
from ..baselines import make_baselines
from ..models import SimpleCNN, get_device, predict_proba
from ..patches import SPLITS, load_split
from ..train import MODEL_KEYS, load_splits, save_checkpoint, train_cnn
from . import plots
from .bootstrap import block_bootstrap
from .common import (load_data, load_model, logits, outcome_labels, read_json, sigmoid,
                     standardize, write_json)
from .config import InterpretConfig

REPRO_KEYS = ("auc", "brier", "bss", "bss_ref", "threshold", "pod", "far", "csi", "f1", "freq_bias")
SCORE_KEYS = ("auc", "brier", "bss", "bss_ref", "pod", "far", "csi", "ets")
EXPECTED_PARAMS_64 = 285_569
EXPECTED_RF = [3, 4, 8, 10, 18, 22]


# --- Hashes ----------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_npz_content(path: Path) -> str:
    """Hash of the arrays inside an npz (zip timestamps make file hashes unstable)."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_manifest(icfg: InterpretConfig) -> dict:
    cfg = icfg.data_pipeline()
    files = {}

    def add(path: Path, content: bool = False):
        if path.exists():
            entry = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            if content:
                entry["content_sha256"] = sha256_npz_content(path)
            files[str(path)] = entry
        else:
            files[str(path)] = None

    primary = icfg.pipeline()
    add(icfg.checkpoint(icfg.primary_seed))
    add(primary.results_dir / "metrics.json")
    add(primary.results_dir / "test_predictions.npz", content=True)
    for s in SPLITS:
        add(cfg.processed_dir / f"{s}.npz", content=True)
    for name in ("split_info.json", "ivt_objects.csv", "fields.nc"):
        add(cfg.processed_dir / name)
    for raw in sorted(Path(cfg.raw_dir).glob("era5_*_202301.nc*")):
        add(raw)
    return {"git_commit": _git_commit(), "variant": icfg.variant,
            "pipeline_config": cfg.to_dict(), "interpret_config": icfg.to_dict(), "files": files}


# --- Architecture ----------------------------------------------------------
def receptive_fields(model: nn.Module) -> list:
    """Receptive field (pixels) after each conv and pool of model.features."""
    rf, jump, out = 1, 1, []
    for m in model.features:
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d)):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            rf += (k - 1) * jump
            jump *= s
            out.append(rf)
    return out


def architecture_report(model: SimpleCNN, ckpt: dict, cfg) -> dict:
    params = {n: int(p.numel()) for n, p in model.named_parameters()}
    total = sum(params.values())
    conv = sum(v for k, v in params.items() if k.startswith("features"))
    head = total - conv
    rf = receptive_fields(model)
    deg = cfg.coarsen_factor * 0.25
    has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    dropout = [n for n, m in model.named_modules() if isinstance(m, nn.Dropout)]
    rep = {
        "parameters": params, "total_parameters": total, "conv_parameters": conv,
        "head_parameters": head, "head_fraction": head / total,
        "receptive_field_px": rf, "receptive_field_deg": [r * deg for r in rf],
        "batch_norm": has_bn, "dropout_layers": dropout,
        "input_transform": "z = (log1p(IVT) - x_mean) / x_std, natural log",
        "x_mean": float(ckpt["x_mean"]), "x_std": float(ckpt["x_std"]),
        "zero_padding_ivt": float(np.expm1(ckpt["x_mean"])),
        "note": "Zero padding (z = 0) corresponds to IVT = expm1(x_mean), not to dry air.",
    }
    if cfg.patch_size == 64:
        assert total == EXPECTED_PARAMS_64, f"{total} parameters, expected {EXPECTED_PARAMS_64}"
    assert rf == EXPECTED_RF, f"receptive fields {rf}"
    assert not has_bn, "batch norm present: fold it into the convolutions before Phase 1"
    return rep


# --- Reproduction ----------------------------------------------------------
def reproduce(icfg: InterpretConfig) -> dict:
    """Recompute every row of the stage-03 table from the frozen checkpoint."""
    cfg = icfg.pipeline()
    data = load_splits(cfg)
    model, ckpt = load_model(icfg, icfg.primary_seed, "cpu")
    saved = np.load(cfg.results_dir / "test_predictions.npz")
    ref = read_json(cfg.results_dir / "metrics.json")

    probs = {s: {} for s in SPLITS}
    scores = {s: {} for s in SPLITS}
    for b in make_baselines(cfg):
        b.fit(data["train"])
        for s in SPLITS:
            probs[s][b.name] = b.predict_proba(data[s])
            scores[s][b.name] = b.score(data[s])
    for s in SPLITS:
        p = sigmoid(logits(model, standardize(data[s]["X"], ckpt), "cpu"))
        probs[s]["SimpleCNN"] = scores[s]["SimpleCNN"] = p

    dev = {}
    for name, key in MODEL_KEYS.items():
        dev[f"p_{key}"] = float(np.max(np.abs(probs["test"][name] - saved[f"p_{key}"])))
    device = get_device(icfg.device)
    if device.type != "cpu":
        p_dev = predict_proba(model, standardize(data["test"]["X"], ckpt), device)
        dev["p_cnn_device_vs_cpu"] = float(np.max(np.abs(p_dev - probs["test"]["SimpleCNN"])))
        model.to("cpu")

    y_val, y_test = data["val"]["y"], data["test"]["y"]
    thr_split = "val" if len(np.unique(y_val)) == 2 else "train"
    p_ref = probs["test"]["Climatology"]
    records = []
    for name in MODEL_KEYS:
        thr = metrics.choose_threshold(data[thr_split]["y"], probs[thr_split][name], cfg.threshold_method)
        records.append(metrics.evaluate(name, y_test, probs["test"][name], thr,
                                        scores["test"][name], p_ref=p_ref))
    rule = (data["test"]["naive_frac"] >= cfg.naive_coverage).astype(float)
    records.append(metrics.evaluate("Pixel-fraction >= 10% (legacy rule, 0/1)", y_test, rule, 0.5,
                                    data["test"]["naive_frac"], p_ref=p_ref))

    worst = {}
    if ref is not None:
        by_name = {r["model"]: r for r in ref["test"]}
        for r in records:
            old = by_name.get(r["model"])
            if old is None:
                continue
            for k in REPRO_KEYS:
                a, b = r.get(k), old.get(k)
                if a is None or b is None or (np.isnan(a) and np.isnan(b)):
                    continue
                worst[f"{r['model']}:{k}"] = abs(float(a) - float(b))
    max_dev = max(worst.values()) if worst else float("nan")
    return {"prediction_max_abs_diff": dev, "metric_max_abs_diff": max_dev,
            "metric_diffs": worst, "records": records, "threshold_split": thr_split,
            "reference_found": ref is not None}


def check_reproduction(rep: dict) -> None:
    """Fail loudly (after the diagnostics are written) if the reference is not reproduced."""
    dev = rep["prediction_max_abs_diff"]
    assert dev["p_cnn"] < 1e-4, f"CNN probabilities differ from the saved ones by {dev['p_cnn']:.2e}"
    if rep["reference_found"]:
        worst = rep["metric_diffs"]
        assert rep["metric_max_abs_diff"] < 5e-4, f"reproduced metrics differ by up to " \
            f"{rep['metric_max_abs_diff']:.2e} ({max(worst, key=worst.get)}); see phase0/reproduce.json"
    if dev.get("p_cnn_device_vs_cpu", 0.0) > 1e-3:
        print(f"WARNING: forward passes on the device differ from the CPU by "
              f"{dev['p_cnn_device_vs_cpu']:.2e}; consider --device cpu for the dissection phases")


def run_freeze(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(0)
    cfg = icfg.pipeline()
    print("Hashing frozen assets...")
    write_json(out / "manifest.json", build_manifest(icfg))
    model, ckpt = load_model(icfg, icfg.primary_seed, "cpu")
    arch = architecture_report(model, ckpt, cfg)
    write_json(out / "architecture.json", arch)
    print(f"  {arch['total_parameters']:,} parameters, {arch['head_fraction']:.1%} in the dense head; "
          f"receptive field {arch['receptive_field_px']} px")
    print("Reproducing the stage-03 verification table...")
    rep = reproduce(icfg)
    write_json(out / "reproduce.json", rep)
    table = metrics.format_table(rep["records"])
    (out / "reproduced_table.md").write_text(
        "Reproduced from the frozen checkpoint (CPU); every metric matches "
        f"metrics.json to within {rep['metric_max_abs_diff']:.1e}.\n\n{table}\n")
    print(table)
    print(f"Max |difference| vs metrics.json: {rep['metric_max_abs_diff']:.2e}")
    check_reproduction(rep)
    print("Suggested: git tag dissection-v0-frozen && git push origin dissection-v0-frozen")
    return rep


# --- Seeds -----------------------------------------------------------------
def train_seeds(icfg: InterpretConfig, overwrite: bool = False) -> list:
    cfg = icfg.pipeline()
    data = load_splits(cfg)
    _, frozen = load_model(icfg, icfg.primary_seed, "cpu")
    mean = float(data["train"]["X"].mean())
    std = float(data["train"]["X"].std()) or 1.0
    assert abs(mean - frozen["x_mean"]) < 1e-4 and abs(std - frozen["x_std"]) < 1e-4, \
        "training data differ from the frozen run (normalization constants changed)"
    norm = {s: (data[s]["X"] - mean) / std for s in ("train", "val")}
    device = get_device(icfg.device)
    done = []
    for seed in icfg.seeds:
        path = icfg.checkpoint(seed)
        if int(seed) == int(icfg.primary_seed):
            continue
        if path.exists() and not overwrite:
            print(f"Seed {seed}: {path} exists, skipping")
            done.append(seed)
            continue
        scfg = dataclasses.replace(cfg, seed=int(seed),
                                   epochs=int(icfg.seed_epochs or cfg.epochs))
        print(f"Seed {seed}: training on {device}")
        model, history = train_cnn(norm["train"], data["train"]["y"], norm["val"], data["val"]["y"],
                                   scfg, device)
        save_checkpoint(path, model, scfg, mean, std, history)
        print(f"Seed {seed}: saved {path} (best epoch {history['best_epoch']})")
        done.append(seed)
    return done


# --- Ensemble scores -------------------------------------------------------
def seed_predictions(icfg: InterpretConfig, seeds: list) -> tuple:
    """Val/test logits for every seed plus the fitted baselines on the analysed variant."""
    cfg = icfg.pipeline()
    device = get_device(icfg.device)
    d = {s: load_data(icfg, s) for s in SPLITS}
    pred = {"val": {}, "test": {}}
    for seed in seeds:
        model, ckpt = load_model(icfg, seed, "cpu")
        for s in ("val", "test"):
            pred[s][seed] = logits(model, standardize(d[s]["X"], ckpt), device, icfg.batch_size)
    base = {"val": {}, "test": {}}
    for b in make_baselines(cfg):
        b.fit(d["train"])
        for s in ("val", "test"):
            base[s][b.name] = b.predict_proba(d[s])
    return d, pred, base


def _scores(y, p, thr, p_ref):
    r = metrics.evaluate("", y, p, thr, p_ref=p_ref)
    return {k: r[k] for k in SCORE_KEYS}


def run_scores(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(0)
    seeds = icfg.available_seeds()
    d, pred, base = seed_predictions(icfg, seeds)
    y_val, y_test = d["val"]["y"], d["test"]["y"]
    times = d["test"]["time"]
    clim = float(d["train"]["y"].mean())
    p_ref = np.full(len(y_test), clim)

    models = {}
    for seed in seeds:
        models[f"SimpleCNN seed {seed}"] = (sigmoid(pred["val"][seed]), sigmoid(pred["test"][seed]))
    models["SimpleCNN ensemble mean"] = (
        np.mean([sigmoid(pred["val"][s]) for s in seeds], axis=0),
        np.mean([sigmoid(pred["test"][s]) for s in seeds], axis=0))
    for name in ("Logistic (max, mean, ecc)", "Pixel-fraction rule"):
        models[name] = (base["val"][name], base["test"][name])
    thr = {k: metrics.choose_threshold(y_val, pv, "youden") for k, (pv, _) in models.items()}

    rows, intervals = [], {}
    primary_key = f"SimpleCNN seed {icfg.primary_seed}"
    p_log = models["Logistic (max, mean, ecc)"][1]
    for k, (_, pt) in models.items():
        rec = metrics.evaluate(k, y_test, pt, thr[k], p_ref=p_ref)
        rows.append(rec)
        if k == primary_key or k.startswith("SimpleCNN ensemble") or not k.startswith("SimpleCNN"):
            print(f"  bootstrap: {k}")

            def stat(idx, pt=pt, k=k):
                s = _scores(y_test[idx], pt[idx], thr[k], p_ref[idx])
                if k.startswith("SimpleCNN"):
                    s2 = _scores(y_test[idx], p_log[idx], thr["Logistic (max, mean, ecc)"], p_ref[idx])
                    for m in ("auc", "bss_ref", "ets"):
                        s[f"{m}_minus_logistic"] = s[m] - s2[m]
                return s
            intervals[k] = block_bootstrap(times, stat, icfg.n_boot, icfg.block, seed=icfg.primary_seed,
                                           ci_level=icfg.ci_level)
    sens = {}
    for k in (primary_key, "SimpleCNN ensemble mean"):
        pt = models[k][1]
        sens[k] = block_bootstrap(
            times, lambda idx, pt=pt, k=k: {m: v for m, v in _scores(
                y_test[idx], pt[idx], thr[k], p_ref[idx]).items() if m in ("auc", "bss_ref", "ets")},
            icfg.n_boot, icfg.block_sensitivity, seed=icfg.primary_seed, ci_level=icfg.ci_level)

    per_seed = pd.DataFrame([r for r in rows if r["model"].startswith("SimpleCNN seed")])
    spread = {m: {"mean": float(per_seed[m].mean()), "sd": float(per_seed[m].std(ddof=1))
                  if len(per_seed) > 1 else float("nan"),
                  "min": float(per_seed[m].min()), "max": float(per_seed[m].max())}
              for m in SCORE_KEYS}
    auc_range = spread["auc"]["max"] - spread["auc"]["min"]
    gate = {"seeds": seeds, "auc_range": auc_range, "threshold": icfg.gate_auc_range,
            "analysis_unit": "ensemble" if auc_range > icfg.gate_auc_range else "single",
            "note": "Every interpretability claim must hold in at least "
                    f"{min(icfg.min_seeds_agree, len(seeds))} of {len(seeds)} seeds."}
    write_json(out / "gate.json", gate)

    # Per-patch predictions for later phases
    frames = []
    for s in ("val", "test"):
        dd = d[s]
        f = pd.DataFrame({"split": s, "row": np.arange(len(dd["y"])), "time": dd["time"],
                          "i": dd["i"], "j": dd["j"], "y": dd["y"]})
        for seed in seeds:
            lg = pred[s][seed]
            f[f"logit_{seed}"] = lg
            f[f"p_{seed}"] = sigmoid(lg)
            f[f"thr_{seed}"] = thr[f"SimpleCNN seed {seed}"]
            f[f"outcome_{seed}"] = outcome_labels(dd["y"], sigmoid(lg), thr[f"SimpleCNN seed {seed}"])
        pe = models["SimpleCNN ensemble mean"][0 if s == "val" else 1]
        f["p_ensemble"] = pe
        f["thr_ensemble"] = thr["SimpleCNN ensemble mean"]
        f["outcome_ensemble"] = outcome_labels(dd["y"], pe, thr["SimpleCNN ensemble mean"])
        frames.append(f)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions_seeds.parquet", index=False)
    print(f"Saved {out / 'predictions_seeds.parquet'}")

    summary = {"variant": icfg.variant, "n_test": int(len(y_test)),
               "n_test_steps": int(len(np.unique(times))), "base_rate_test": float(y_test.mean()),
               "train_climatology": clim, "thresholds": thr, "records": rows, "seed_spread": spread,
               "bootstrap": {"block": icfg.block, "n_boot": icfg.n_boot, "intervals": intervals},
               "bootstrap_sensitivity": {"block": icfg.block_sensitivity, "intervals": sens},
               "gate": gate}
    write_json(out / "scores.json", summary)
    (out / "scores_table.md").write_text(_scores_markdown(summary))
    plots.plot_seed_scores(summary, out / "fig_seed_scores.png")
    print(metrics.format_table(rows))
    print(f"Seed AUC range {auc_range:.4f} -> analysis unit: {gate['analysis_unit']}")
    return summary


def _fmt_ci(iv: dict, key: str) -> str:
    v = iv.get(key)
    if v is None:
        return "n/a"
    return f"{v['est']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"


def _scores_markdown(s: dict) -> str:
    lines = [f"Test: {s['n_test']} patches, {s['n_test_steps']} map times, base rate "
             f"{s['base_rate_test']:.3f}. p* chosen on val (Youden) per model. Intervals: "
             f"{int(100 * 0.95)}% block bootstrap over {s['bootstrap']['block']} blocks "
             f"({s['bootstrap']['n_boot']} resamples).", "", metrics.format_table(s["records"]), "",
             "| Model | AUC | BSS_ref | ETS | ΔAUC vs logistic | ΔBSS_ref vs logistic |",
             "|:---|:---:|:---:|:---:|:---:|:---:|"]
    for k, iv in s["bootstrap"]["intervals"].items():
        lines.append(f"| {k} | {_fmt_ci(iv, 'auc')} | {_fmt_ci(iv, 'bss_ref')} | {_fmt_ci(iv, 'ets')} | "
                     f"{_fmt_ci(iv, 'auc_minus_logistic')} | {_fmt_ci(iv, 'bss_ref_minus_logistic')} |")
    sp = s["seed_spread"]
    lines += ["", "Seed spread (mean ± sd, range): " + "; ".join(
        f"{m.upper()} {v['mean']:.3f} ± {v['sd']:.3f} ({v['min']:.3f} to {v['max']:.3f})"
        for m, v in sp.items() if m in ("auc", "bss_ref", "ets", "far")),
        "", f"Gate: analysis unit = {s['gate']['analysis_unit']} (AUC range {s['gate']['auc_range']:.4f}, "
        f"threshold {s['gate']['threshold']})."]
    return "\n".join(lines) + "\n"


# --- Filled January 2023 ---------------------------------------------------
def run_filled_check(icfg: InterpretConfig) -> dict:
    """Confirm only the test split changed in the filled variant, then score it."""
    primary = icfg.pipeline()
    filled_icfg = dataclasses.replace(icfg, variant="filled")
    filled = filled_icfg.data_pipeline()
    checks = {}
    for s in SPLITS:
        a, b = primary.processed_dir / f"{s}.npz", filled.processed_dir / f"{s}.npz"
        if not b.exists():
            raise FileNotFoundError(f"{b} missing: run 02_process_physics.py --config "
                                    f"{icfg.filled_config} after refilling 2023-01")
        checks[s] = {"identical": sha256_npz_content(a) == sha256_npz_content(b),
                     "steps_primary": int(len(np.unique(load_split(a)["time"]))),
                     "steps_filled": int(len(np.unique(load_split(b)["time"])))}
    assert checks["train"]["identical"] and checks["val"]["identical"], \
        f"train/val changed in the filled variant: {checks}"
    assert checks["test"]["steps_filled"] >= checks["test"]["steps_primary"], checks
    print(f"Filled test: {checks['test']['steps_filled']} map times "
          f"(primary {checks['test']['steps_primary']})")
    write_json(filled_icfg.phase_dir(0) / "filled_check.json", checks)
    summary = run_scores(filled_icfg)
    primary_scores = read_json(icfg.phase_dir(0) / "scores.json")
    if primary_scores is not None:
        comp = []
        old = {r["model"]: r for r in primary_scores["records"]}
        for r in summary["records"]:
            if r["model"] in old:
                comp.append({"model": r["model"], **{f"{k}_primary": old[r["model"]][k] for k in SCORE_KEYS},
                             **{f"{k}_filled": r[k] for k in SCORE_KEYS}})
        write_json(filled_icfg.phase_dir(0) / "filled_vs_primary.json", comp)
    return checks
