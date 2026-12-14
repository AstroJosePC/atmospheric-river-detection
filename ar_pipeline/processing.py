"""Stage 02: ERA5 -> IVT -> geometric AR mask -> labeled patches + split."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

from . import io_era5, ivt, labeling, patches
from .config import PipelineConfig


CHECK_VARS = ("ivt", "ivt_native", "ivt_unmasked")
# Alternative patch-coverage thresholds reported to guide the choice of pos_coverage
COVERAGE_GRID = (0.05, 0.10, 0.25, 0.40)


def _label_vars(cfg: PipelineConfig) -> tuple:
    """(IVT magnitude, meridional IVT) names that feed the labels and the CNN."""
    return ("ivt", "ivt_v") if cfg.ivt_source == "computed" else ("ivt_native", "ivt_native_v")


def _tidy_times(ds: xr.Dataset, cfg: PipelineConfig) -> xr.Dataset:
    """Sort, de-duplicate and restrict to start..end and the configured months."""
    ds = ds.sortby("time")
    _, unique = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(unique))
    ds = ds.sel(time=slice(pd.Timestamp(cfg.start_date),
                           pd.Timestamp(cfg.end_date) + pd.Timedelta(hours=23)))
    keep = pd.DatetimeIndex(ds["time"].values).month.isin(sorted(cfg.month_set()))
    return ds.isel(time=np.flatnonzero(keep))


def compute_ivt_all(cfg: PipelineConfig) -> tuple:
    """Return (label fields, verification fields).

    Label fields hold the IVT magnitude and meridional component chosen by
    `cfg.ivt_source` for every configured month. Verification fields hold
    computed, native and unmasked IVT for the months with pressure-level data
    (None when there are none).
    """
    label_vars = _label_vars(cfg)
    parts, check_parts = [], []
    for ym, pl_file, sl_file in io_era5.find_monthly_files(cfg):
        with io_era5.open_dataset(sl_file, io_era5.SL_REQUIRED) as sl:
            if pl_file is None:
                print(f"  {ym}: {sl_file.name}")
                month = ivt.native_ivt(sl.load())
            else:
                print(f"  {ym}: {pl_file.name} + {sl_file.name}")
                with io_era5.open_dataset(pl_file, io_era5.PL_REQUIRED) as pl:
                    io_era5.check_same_grid(pl, sl)
                    levels = sorted(pl["level"].values.tolist(), reverse=True)
                    print(f"    levels (hPa): {levels}")
                    month = ivt.compute_ivt(pl.load(), sl.load(), cfg.gravity)
                check_parts.append(month[list(CHECK_VARS)])
        parts.append(month[list(label_vars)])

    ds = _tidy_times(xr.concat(parts, dim="time"), cfg)
    check = _tidy_times(xr.concat(check_parts, dim="time"), cfg) if check_parts else None

    steps = np.unique(np.diff(ds["time"].values) / np.timedelta64(1, "h"))
    if len(steps) != 1:
        print(f"  NOTE: time steps {steps} h (season gaps); lead-time labels skip missing times")
    return ds, check


def summarize(data: dict, cfg: PipelineConfig, objects: pd.DataFrame, times: np.ndarray,
              ar_any: np.ndarray) -> dict:
    """Class balance, event counts, and how the old pixel-fraction rule compares
    to the geometric labels.

    objects : ivt_objects table (one row per IVT object per time)
    times   : (T,) times of the full fields
    ar_any  : (T,) whether any geometric AR is present in the domain at each time
    """
    time_split = patches.assign_splits(times, cfg)
    ar_objects = objects[objects["is_ar"].astype(bool)] if len(objects) else objects
    obj_split = patches.assign_splits(ar_objects["time"].values, cfg) if len(ar_objects) else []
    info = {}
    for s, d in data.items():
        y = d["y"].astype(bool)
        naive = d["naive_frac"] >= cfg.naive_coverage
        tropical = d["lat"] < 25.0
        seasons = patches.season_labels(d["time"])
        in_split = time_split == s
        info[s] = {
            "n_patches": int(len(y)),
            "n_seasons": int(len(set(seasons))),
            "n_timesteps": int(len(np.unique(d["time"]))),
            # AR objects are counted per time step, so one long-lived AR counts many times
            "n_ar_objects": int(np.sum(np.asarray(obj_split) == s)),
            "ar_timestep_fraction": float(ar_any[in_split].mean()) if in_split.any() else float("nan"),
            "base_rate_by_season": {k: float(y[seasons == k].mean()) for k in sorted(set(seasons))},
            "first_time": str(d["time"].min()),
            "last_time": str(d["time"].max()),
            "n_ar": int(y.sum()),
            "base_rate": float(y.mean()),
            "naive_rule_base_rate": float(naive.mean()),
            "naive_pos_not_ar": int((naive & ~y).sum()),
            "naive_false_alarm_ratio": float((naive & ~y).sum() / max(naive.sum(), 1)),
            "naive_false_alarms_south_of_25N": int((naive & ~y & tropical).sum()),
            "ar_missed_by_naive": int((y & ~naive).sum()),
            "base_rate_by_coverage": {f"{c:.2f}": float((d["ar_frac"] >= c).mean())
                                      for c in COVERAGE_GRID},
        }
    return info


def run_processing(cfg: PipelineConfig) -> dict:
    print("Self-checks (IVT quadrature, geometric labeling)...")
    ivt.self_check(cfg.gravity)
    labeling.self_check(cfg)

    print("Computing IVT from monthly files...")
    ds, check = compute_ivt_all(cfg)
    lats = ds["latitude"].values
    lons = ds["longitude"].values
    times = ds["time"].values
    field_name, v_name = _label_vars(cfg)
    ivt_field = ds[field_name].values
    print(f"  {len(times)} times, grid {len(lats)} x {len(lons)}, source = {field_name}")

    if check is not None and check.sizes["time"]:
        diff = check["ivt"] - check["ivt_native"]
        print(f"  computed - native IVT over {check.sizes['time']} verification times: "
              f"mean {float(diff.mean()):.1f}, RMS {float(np.sqrt((diff ** 2).mean())):.1f} kg m-1 s-1")
        enc = {v: {"zlib": True, "complevel": 4} for v in check.data_vars}
        check.to_netcdf(cfg.processed_dir / "ivt_check.nc", encoding=enc)
    else:
        print("  WARNING: no pressure-level months in range; skipping the IVT verification")

    print("Geometric AR labeling on the full grid...")
    ar_mask, objects = labeling.label_fields(ivt_field, ds[v_name].values, times, lats, lons, cfg)
    naive_mask = np.nan_to_num(ivt_field) >= cfg.ivt_threshold
    n_obj = len(objects)
    n_ar = int(objects["is_ar"].sum()) if n_obj else 0
    print(f"  {n_obj} IVT objects, {n_ar} pass the AR geometry filter")
    print(f"  pixel fraction: naive {naive_mask.mean():.3f}, geometric AR {ar_mask.mean():.3f}")
    objects.to_csv(cfg.processed_dir / "ivt_objects.csv", index=False)

    fields = ds.assign(
        ar_mask=(("time", "latitude", "longitude"), ar_mask.astype(np.int8)),
        naive_mask=(("time", "latitude", "longitude"), naive_mask.astype(np.int8)),
    )
    fields.attrs.update(ivt_source=field_name, ivt_threshold=cfg.ivt_threshold)
    enc = {v: {"zlib": True, "complevel": 4} for v in fields.data_vars}
    fields.to_netcdf(cfg.processed_dir / "fields.nc", encoding=enc)

    print(f"Coarsening x{cfg.coarsen_factor} and extracting {cfg.patch_size}^2 patches...")
    f = cfg.coarsen_factor
    data = patches.build_patches(
        patches.coarsen_mean(ivt_field, f),
        patches.coarsen_mean(ar_mask.astype(np.float32), f),
        patches.coarsen_mean(naive_mask.astype(np.float32), f), times,
        patches.coarsen_coord(lats, f), patches.coarsen_coord(lons, f), cfg,
    )

    if len(np.unique(data["train"]["y"])) < 2:
        raise ValueError("Training split contains a single class; widen the train window")

    for s, d in data.items():
        patches.save_split(cfg.processed_dir / f"{s}.npz", d)

    info = summarize(data, cfg, objects, times, ar_mask.any(axis=(1, 2)))
    info["config"] = cfg.to_dict()
    (cfg.processed_dir / "split_info.json").write_text(json.dumps(info, indent=2))

    print("\nSplit summary")
    print(f"{'split':6s} {'seasons':>7s} {'steps':>6s} {'ARobj':>6s} {'patches':>8s} {'AR':>6s} "
          f"{'base':>6s} {'naive':>6s} {'naiveFAR':>9s}")
    for s in patches.SPLITS:
        r = info[s]
        print(f"{s:6s} {r['n_seasons']:7d} {r['n_timesteps']:6d} {r['n_ar_objects']:6d} "
              f"{r['n_patches']:8d} {r['n_ar']:6d} {r['base_rate']:6.3f} "
              f"{r['naive_rule_base_rate']:6.3f} {r['naive_false_alarm_ratio']:9.3f}")
    print("\nBase rate by season")
    for s in patches.SPLITS:
        print(f"{s:6s} " + "  ".join(f"{k} {v:.3f}" for k, v in info[s]["base_rate_by_season"].items()))
    print(f"\nBase rate vs pos_coverage (current {cfg.pos_coverage:.2f})")
    print(f"{'split':6s} " + " ".join(f"{c:>6.2f}" for c in COVERAGE_GRID))
    for s in patches.SPLITS:
        rates = info[s]["base_rate_by_coverage"]
        print(f"{s:6s} " + " ".join(f"{rates[f'{c:.2f}']:6.3f}" for c in COVERAGE_GRID))
    print(f"Saved splits, fields.nc and split_info.json to {cfg.processed_dir}")
    return info

