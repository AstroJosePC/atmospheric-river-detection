"""Coarsening, patch extraction, labels from the synoptic AR mask, and the
chronological train/val/test split.

The CNN input is only log1p(IVT) of the patch. The label comes from the
full-field geometric mask M_AR (computed before slicing), so it cannot be read
off a per-pixel threshold of the input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def coarsen_mean(a: np.ndarray, factor: int) -> np.ndarray:
    """Block-average the last two axes by `factor`, trimming the remainder."""
    if factor == 1:
        return np.asarray(a)
    *lead, ny, nx = a.shape
    ny2, nx2 = ny // factor, nx // factor
    a = np.asarray(a)[..., : ny2 * factor, : nx2 * factor]
    a = a.reshape(*lead, ny2, factor, nx2, factor)
    return a.mean(axis=(-3, -1))


def coarsen_coord(c: np.ndarray, factor: int) -> np.ndarray:
    n = len(c) // factor
    return np.asarray(c)[: n * factor].reshape(n, factor).mean(axis=1)


def window_starts(n: int, size: int, stride: int) -> list:
    starts = list(range(0, n - size + 1, stride))
    if not starts:
        raise ValueError(f"Grid of {n} cells is smaller than patch size {size}")
    return starts


def season_labels(times: np.ndarray) -> np.ndarray:
    """Cool-season label per time: Oct 2021 - Mar 2022 -> "2021-22" (July starts a season)."""
    t = pd.DatetimeIndex(times)
    start = np.where(t.month >= 7, t.year, t.year - 1)
    return np.array([f"{y}-{(y + 1) % 100:02d}" for y in start], dtype=object)


def assign_splits(times: np.ndarray, cfg) -> np.ndarray:
    """Split name for every time ('' when the time falls in a buffer gap)."""
    out = np.full(len(times), "", dtype=object)
    t = pd.DatetimeIndex(times)
    for name, (start, end) in cfg.split_windows().items():
        out[(t >= start) & (t <= end)] = name
    return out


def build_patches(ivt_c: np.ndarray, ar_frac_c: np.ndarray, naive_frac_c: np.ndarray,
                  times: np.ndarray, lats_c: np.ndarray, lons_c: np.ndarray, cfg) -> dict:
    """Slice coarse fields into patches and group them by split.

    ivt_c        : (T, Y, X) coarse IVT [kg m-1 s-1]
    ar_frac_c    : (T, Y, X) fraction of each coarse cell inside M_AR
    naive_frac_c : (T, Y, X) fraction of each coarse cell with native IVT >= threshold
    """
    P, S = cfg.patch_size, cfg.stride
    rows = window_starts(ivt_c.shape[1], P, S)
    cols = window_starts(ivt_c.shape[2], P, S)

    times = pd.DatetimeIndex(times)
    split_of = assign_splits(times.values, cfg)
    time_index = {ts: k for k, ts in enumerate(times)}
    lead = pd.Timedelta(hours=cfg.lead_hours)

    buckets = {s: {k: [] for k in ("X", "M", "y", "naive_frac", "ar_frac", "time",
                                   "label_time", "i", "j", "lat", "lon")} for s in SPLITS}
    for t, ts in enumerate(times):
        split = split_of[t]
        if not split:
            continue
        t_lab = time_index.get(ts + lead)
        # The label time must exist and stay in the same split window (no leakage)
        if t_lab is None or split_of[t_lab] != split:
            continue
        for i in rows:
            for j in cols:
                x = ivt_c[t, i:i + P, j:j + P]
                if not np.isfinite(x).all():
                    continue
                m = ar_frac_c[t_lab, i:i + P, j:j + P]
                b = buckets[split]
                b["X"].append(np.log1p(np.clip(x, 0, None)).astype(np.float32))
                b["M"].append(m.astype(np.float32))
                b["ar_frac"].append(float(m.mean()))
                b["y"].append(int(m.mean() >= cfg.pos_coverage))
                b["naive_frac"].append(float(naive_frac_c[t, i:i + P, j:j + P].mean()))
                b["time"].append(ts.to_datetime64())
                b["label_time"].append(times[t_lab].to_datetime64())
                b["i"].append(i)
                b["j"].append(j)
                b["lat"].append(float(lats_c[i:i + P].mean()))
                b["lon"].append(float(lons_c[j:j + P].mean()))

    out = {}
    for s, b in buckets.items():
        if not b["y"]:
            raise ValueError(f"Split '{s}' has no patches; check split windows vs. downloaded dates")
        out[s] = {
            "X": np.stack(b["X"]),
            "M": np.stack(b["M"]),
            "y": np.asarray(b["y"], dtype=np.int8),
            "naive_frac": np.asarray(b["naive_frac"], dtype=np.float32),
            "ar_frac": np.asarray(b["ar_frac"], dtype=np.float32),
            "time": np.asarray(b["time"], dtype="datetime64[ns]"),
            "label_time": np.asarray(b["label_time"], dtype="datetime64[ns]"),
            "i": np.asarray(b["i"], dtype=np.int16),
            "j": np.asarray(b["j"], dtype=np.int16),
            "lat": np.asarray(b["lat"], dtype=np.float32),
            "lon": np.asarray(b["lon"], dtype=np.float32),
        }
    check_no_leakage(out, cfg)
    return out


def check_no_leakage(data: dict, cfg) -> None:
    """Assert chronological order and >= min_buffer_hours between splits."""
    spans = []
    for s in SPLITS:
        t = np.concatenate([data[s]["time"], data[s]["label_time"]])
        spans.append((s, t.min(), t.max()))
    spans.sort(key=lambda x: x[1])
    for (a, _, end_a), (b, start_b, _) in zip(spans[:-1], spans[1:]):
        gap_h = (start_b - end_a) / np.timedelta64(1, "h")
        assert gap_h >= cfg.min_buffer_hours, f"{a}->{b} gap {gap_h:.0f} h < {cfg.min_buffer_hours} h"


def save_split(path, d: dict) -> None:
    np.savez_compressed(path, **d)


def load_split(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
