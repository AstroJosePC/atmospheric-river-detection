"""End-to-end smoke test on synthetic ERA5-like data (no CDS access, ~1 minute).

Runs the numbered scripts 01 (synthetic) -> 05 in a scratch directory with a
short date window, then asserts that every output exists and is sane. Use it
after pulling changes or editing the package, before a real run:

    python smoke_test.py                 # temporary directory, deleted afterwards
    python smoke_test.py --keep DIR      # keep outputs in DIR for inspection
    python smoke_test.py --lead-hours 12 # also exercise the forecasting variant
    python smoke_test.py --ivt-source computed  # the 13-level quadrature path
    python smoke_test.py --interpret     # also the dissection phases 06-10 (~5 minutes)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ar_pipeline import ivt, labeling, load_config
from ar_pipeline.fetch import build_requests
from ar_pipeline.patches import load_split

ROOT = Path(__file__).resolve().parent

# Two short "seasons" (Dec-Jan of 2021-22 and 2022-23) so the month filter,
# single-level-only months and season-spanning splits are all exercised.
SMOKE_CONFIG = {
    "start_date": "2021-12-24",
    "end_date": "2023-01-10",
    "months": [12, 1],
    "pl_months": ["2022-12"],
    "pressure_levels": [1000, 925, 850, 700, 500, 300],
    # Synthetic filaments cover ~2% of the domain; the 25% real-data default
    # would leave the toy splits single-class
    "stride": 16,
    "pos_coverage": 0.05,
    "splits": {"train": ["2021-12-24T00:00", "2022-01-31T18:00"],
               "val": ["2022-12-01T00:00", "2022-12-20T18:00"],
               "test": ["2022-12-24T00:00", "2023-01-10T18:00"]},
    "epochs": 2,
    "smoothgrad_samples": 4,
    "device": "cpu",
}

EXPECTED = [
    "processed/fields.nc", "processed/ivt_check.nc", "processed/ivt_objects.csv",
    "processed/train.npz", "processed/val.npz", "processed/test.npz",
    "processed/split_info.json", "models/simple_cnn.pth", "results/metrics.json",
    "results/metrics_table.md", "results/test_predictions.npz",
    "results/saliency_metrics.json", "results/saliency_scr.npz",
    "results/ivt_verification.json", "figures/fig_roc.png", "figures/fig_reliability.png",
    "figures/fig_training_history.png", "figures/fig_ivt_verification.png",
    "figures/fig_label_comparison.png", "figures/fig_object_geometry.png",
    "figures/fig_gallery.png", "figures/fig_class_separation.png",
    "figures/fig_saliency_examples.png", "figures/fig_saliency_scr.png",
]


# Tiny settings so the dissection phases finish quickly on the synthetic run
SMOKE_INTERPRET = {
    "seeds": [42, 43], "seed_epochs": 1, "device": "cpu", "min_seeds_agree": 1, "n_boot": 30,
    "dissect_n_quantile_patches": 200, "dissect_positions_per_patch": 32, "n_exemplars": 3,
    "actmax_steps": 5, "n_random_nets": 1, "tcav_n_concept": 15, "tcav_n_random": 3,
    "tcav_n_targets": 15, "ig_steps": 4, "smoothgrad_samples": 2, "n_fidelity_patches": 24,
    "deletion_steps": 4, "n_crp_patches": 12, "n_random_channels": 2, "max_grading_patches": 60,
}
INTERPRET_EXPECTED = [
    "phase0/manifest.json", "phase0/architecture.json", "phase0/reproduce.json",
    "phase0/reproduced_table.md", "phase0/concepts.parquet", "phase0/predictions_seeds.parquet",
    "phase0/scores.json", "phase0/scores_table.md", "phase0/gate.json", "phase0/fig_seed_scores.png",
    "phase1/filters.csv", "phase1/summary.json", "phase1/fig_filters.png",
    "phase1/fig_ivt_star_hist.png", "phase1/fig_filter_drives.png", "phase1/fig_logistic_boundary.png",
    "phase2/dissection.csv", "phase2/channel_ablation.csv", "phase2/head_unit_ablation.csv",
    "phase2/summary.json", "phase2/fig_dissection_counts.png", "phase2/fig_head_maps.png",
    "phase2/fig_exemplars_conv3.png", "phase2/fig_actmax_conv3.png",
    "phase3/probe_matrix.csv", "phase3/tcav.csv", "phase3/summary.json", "phase3/fig_probe_matrix.png",
    "phase3/fig_logit_decomposition.png", "phase3/fig_tcav.png",
    "phase4/report_card.md", "phase4/fidelity_report_card.csv", "phase4/relevance_budget.parquet",
    "phase4/summary.json", "phase4/fig_cascade_randomization.png", "phase4/fig_relevance_budget.png",
    "phase4/fig_attribution_examples.png", "hypotheses.json",
]


def run_interpret(work: Path, cfg_path: Path, cfg) -> None:
    """Dissection phases 06-10 on the synthetic run, then output checks."""
    import pandas as pd

    filled = {**json.loads(cfg_path.read_text()), "data_dir": str(work / "data_filled"),
              "raw_data_dir": str(cfg.raw_dir)}
    filled_path = work / "smoke_filled.json"
    filled_path.write_text(json.dumps(filled, indent=2))
    icfg_path = work / "smoke_interpret.json"
    icfg_path.write_text(json.dumps({**SMOKE_INTERPRET, "pipeline_config": str(cfg_path),
                                     "filled_config": str(filled_path)}, indent=2))

    run("06_interp_freeze.py", icfg_path, "--steps", "freeze,seeds,concepts,scores")
    run("02_process_physics.py", filled_path)        # the "filled" variant (identical data here)
    run("06_interp_freeze.py", icfg_path, "--steps", "filled")
    for script in ("07_interp_filters.py", "08_interp_dissect.py", "09_interp_probes.py",
                   "10_interp_attribution.py"):
        run(script, icfg_path)

    out = cfg.root / "interpret"
    missing = [p for p in INTERPRET_EXPECTED if not (out / p).exists()]
    assert not missing, f"missing dissection outputs: {missing}"
    assert (cfg.root / "interpret" / "seeds" / "seed_43.pth").exists()
    assert (cfg.root / "interpret_filled" / "phase0" / "filled_check.json").exists()

    rep = json.loads((out / "phase0/reproduce.json").read_text())
    assert rep["metric_max_abs_diff"] < 5e-4 and rep["prediction_max_abs_diff"]["p_cnn"] < 1e-4, rep
    con = pd.read_parquet(out / "phase0/concepts.parquet")
    for s in ("train", "val", "test"):
        n = len(load_split(cfg.processed_dir / f"{s}.npz")["y"])
        assert (con["split"] == s).sum() == n, f"concept rows for {s}"
    assert con["has_ar"].any() and (con["pos"] >= 0).all()
    assert con.loc[con["has_ar"], "parent_inside_frac"].between(0, 1).all()
    pred = pd.read_parquet(out / "phase0/predictions_seeds.parquet")
    assert {"p_42", "p_43", "p_ensemble", "outcome_42"} <= set(pred.columns)
    scores = json.loads((out / "phase0/scores.json").read_text())
    assert scores["gate"]["analysis_unit"] in ("single", "ensemble")
    card = pd.read_csv(out / "phase4/fidelity_report_card.csv")
    assert len(card) == 7 and card["rand_full_spearman"].notna().all()
    hyp = json.loads((out / "hypotheses.json").read_text())
    assert {"H1", "H2", "H3", "H4", "H8"} <= set(hyp), sorted(hyp)
    for k, v in hyp.items():
        assert v["verdict"] in ("supported", "falsified", "inconclusive"), (k, v)
    print("Dissection phases passed: " + ", ".join(f"{k} {v['verdict']}" for k, v in sorted(hyp.items())))


def run(script: str, cfg_path: Path, *extra: str) -> None:
    cmd = [sys.executable, str(ROOT / script), "--config", str(cfg_path), *extra]
    print(f"\n$ {' '.join(cmd[1:])}")
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", default=None, help="directory to keep outputs in")
    parser.add_argument("--lead-hours", type=int, default=0)
    parser.add_argument("--ivt-source", choices=("native", "computed"), default="native")
    parser.add_argument("--interpret", action="store_true",
                        help="also run the dissection phases 06-10 on the synthetic outputs")
    args = parser.parse_args()

    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="ar_smoke_"))
    if work.exists() and args.keep:
        shutil.rmtree(work / "data", ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    cfg_dict = {**SMOKE_CONFIG, "data_dir": str(work / "data"), "lead_hours": args.lead_hours,
               "ivt_source": args.ivt_source}
    cfg_path = work / "smoke_config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2))
    cfg = load_config(cfg_path)

    try:
        print("Unit-level checks...")
        ivt.self_check(cfg.gravity)
        labeling.self_check(cfg)
        assert load_config().validate() is None  # default Track B config is consistent

        run("01_fetch_data.py", cfg_path, "--dry-run")
        run("01_fetch_data.py", cfg_path, "--synthetic")
        run("01_fetch_data.py", cfg_path, "--dry-run", "--only-months", "2022-12")
        run("01_fetch_data.py", cfg_path, "--dry-run", "--lsm")
        run("02_process_physics.py", cfg_path)
        run("03_train_model.py", cfg_path)
        run("04_explain_physics.py", cfg_path)
        run("05_generate_plots.py", cfg_path)

        raw = [out.relative_to(cfg.root).as_posix() for _, _, out in build_requests(cfg)]
        n_pl = sum("era5_pl_" in r for r in raw)
        assert n_pl == (4 if args.ivt_source == "computed" else 1), f"{n_pl} pressure-level files"
        assert not (cfg.raw_dir / "era5_sl_202202.nc").exists(), "months filter ignored"
        missing = [p for p in raw + EXPECTED if not (cfg.root / p).exists()]
        assert not missing, f"missing outputs: {missing}"

        splits = {s: load_split(cfg.processed_dir / f"{s}.npz") for s in ("train", "val", "test")}
        for s, d in splits.items():
            assert d["X"].shape[1:] == (cfg.patch_size, cfg.patch_size), s
            assert np.isfinite(d["X"]).all(), f"non-finite inputs in {s}"
            assert set(np.unique(d["y"])) <= {0, 1}
            assert np.all((d["M"] >= 0) & (d["M"] <= 1))
            assert np.array_equal(d["y"], (d["ar_frac"] >= cfg.pos_coverage).astype(np.int8))
        assert splits["train"]["time"].max() < splits["val"]["time"].min() \
            < splits["val"]["time"].max() < splits["test"]["time"].min(), "splits not chronological"
        gap = (splits["val"]["time"].min() - splits["train"]["label_time"].max()) / np.timedelta64(1, "h")
        assert gap >= cfg.min_buffer_hours, f"train/val gap {gap} h"
        assert len(np.unique(splits["train"]["y"])) == 2, "train split needs both classes"

        summary = json.loads((cfg.results_dir / "metrics.json").read_text())
        assert len(summary["test"]) == 5
        for r in summary["test"]:
            assert 0 <= r["brier"] <= 1, r
            assert np.isnan(r["auc"]) or 0 <= r["auc"] <= 1, r
            assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == len(splits["test"]["y"]), r
        clim = next(r for r in summary["test"] if r["model"] == "Climatology")
        assert abs(clim["auc"] - 0.5) < 1e-9, "climatology AUC must be 0.5"
        assert abs(clim["bss_ref"]) < 1e-9, "climatology BSS_ref must be 0"
        by_season = summary["test_by_season"]
        assert {r["season"] for r in by_season} == {"2022-23"}, by_season[0]
        assert sum(r["n"] for r in by_season if r["model"] == "SimpleCNN") == len(splits["test"]["y"])

        info = json.loads((cfg.processed_dir / "split_info.json").read_text())
        assert info["train"]["n_seasons"] == 1 and info["test"]["n_seasons"] == 1
        assert info["train"]["n_ar_objects"] > 0

        with np.load(cfg.results_dir / "test_predictions.npz") as z:
            for k in ("cnn", "logistic", "pixel_fraction", "climatology"):
                p = z[f"p_{k}"]
                assert p.shape == z["y_test"].shape and np.all((p >= 0) & (p <= 1)), k

        sal = json.loads((cfg.results_dir / "saliency_metrics.json").read_text())
        assert sal["n_positive_patches"] > 0
        assert np.isfinite(sal["scr"]["smoothgrad"]["mean"])

        ivt_stats = json.loads((cfg.results_dir / "ivt_verification.json").read_text())
        assert ivt_stats["r"] > 0.95, f"computed vs native IVT correlation {ivt_stats['r']}"

        if args.interpret:
            run_interpret(work, cfg_path, cfg)

        where = cfg.root if args.keep else "a temporary directory (removed)"
        print(f"\nSMOKE TEST PASSED (lead_hours={args.lead_hours}, ivt_source={args.ivt_source}); "
              f"outputs in {where}")
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
