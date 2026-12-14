"""Per-patch physical concepts and concept masks (Phase 0).

The labeling rule is re-applied to the full native-grid fields in fields.nc
(the regenerated AR mask must equal the stored one), keeping the integer object
labels so every patch can be described by the objects it intersects:

* intensity of the input patch the network sees (coarse IVT);
* label geometry (AR coverage = the label variable, object counts);
* the primary AR object (largest part inside the patch): whole-object length,
  width, aspect, orientation, centroid, the fraction of it inside the patch
  (truncation), and the geometry of its in-patch segment alone;
* near-miss objects (IVT >= threshold objects that failed the geometric test)
  and which criterion they failed;
* context: dry-flank IVT in a 2-4 deg band outside the AR mask, landfall flags,
  patch position, month and winter.

Distances use degrees on the native grid (lon and lat treated alike), which is
adequate for band definitions of a few degrees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

from ..io_era5 import lsm_path, normalize
from ..labeling import label_objects, object_geometry
from ..patches import SPLITS, coarsen_mean, season_labels
from .common import load_data, patch_positions, write_json
from .config import InterpretConfig

MASK_LAYERS = ("ar", "nearmiss", "boundary", "flank", "land")
ROWS_PER_CHUNK = 256


def _load_lsm(cfg, lats: np.ndarray, lons: np.ndarray) -> np.ndarray | None:
    path = lsm_path(cfg.raw_dir)
    if not path.exists():
        print(f"WARNING: {path} not found (python 01_fetch_data.py --lsm); landfall concepts = NaN")
        return None
    ds = normalize(xr.open_dataset(path))
    lsm = ds["lsm"]
    if "time" in lsm.dims:
        lsm = lsm.isel(time=0)
    lsm = lsm.sel(latitude=lats, longitude=lons, method="nearest")
    assert np.allclose(lsm["latitude"].values, lats) and np.allclose(lsm["longitude"].values, lons), \
        "land-sea mask grid does not match fields.nc"
    return lsm.values >= 0.5


def _pixel_orientation(rows: np.ndarray, cols: np.ndarray) -> float:
    """Major-axis angle of a pixel set in the image frame (deg ccw from +col, north up)."""
    if len(rows) < 2:
        return float("nan")
    x, y = cols.astype(float), -rows.astype(float)
    cov = np.cov(np.vstack([x, y]), bias=True) + np.eye(2) / 12.0
    _, vec = np.linalg.eigh(cov)
    ang = float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])))
    return ang - 180.0 if ang > 90.0 else ang + 180.0 if ang <= -90.0 else ang


class _Field:
    """Everything about one map time that patches need."""

    def __init__(self, ivt, ivt_v, stored_ar, lats, lons, lsm, cfg, icfg):
        self.ivt = np.nan_to_num(ivt)
        self.labels, ar, objs = label_objects(ivt, ivt_v, lats, lons, cfg)
        assert np.array_equal(ar, stored_ar), "regenerated AR mask differs from fields.nc"
        self.ar = ar
        self.objs = {o["object_id"]: o for o in objs}
        failed = [o["object_id"] for o in objs if not o["is_ar"] and not o["too_small"]]
        self.nearmiss = np.isin(self.labels, failed) if failed else np.zeros_like(ar)
        self.sizes = np.bincount(self.labels.ravel(), minlength=len(objs) + 1)
        edge = np.unique(np.concatenate([self.labels[0], self.labels[-1],
                                         self.labels[:, 0], self.labels[:, -1]]))
        self.edge_ids = set(edge[edge > 0].tolist())
        dpx = abs(lats[1] - lats[0])
        if ar.any():
            out_d = ndimage.distance_transform_edt(~ar) * dpx     # distance outside the AR (deg)
            in_d = ndimage.distance_transform_edt(ar) * dpx       # distance inside to the edge
            lo, hi = icfg.flank_band_deg
            self.flank = (~ar) & (out_d > lo) & (out_d <= hi)
            bb = icfg.boundary_band_deg
            self.boundary = (ar & (in_d <= bb)) | (~ar & (out_d <= bb))
        else:
            self.flank = np.zeros_like(ar)
            self.boundary = np.zeros_like(ar)
        self.land = lsm


def _patch_row(F: _Field, r0: int, c0: int, size: int, factor: int, lats, lons, dlat, dlon,
               icfg) -> tuple:
    sl = (slice(r0, r0 + size), slice(c0, c0 + size))
    lab = F.labels[sl]
    ar = F.ar[sl]
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    ar_ids = [(int(k), int(c)) for k, c in zip(ids, counts) if F.objs[int(k)]["is_ar"]]
    nm_ids = [(int(k), int(c)) for k, c in zip(ids, counts)
              if not F.objs[int(k)]["is_ar"] and not F.objs[int(k)]["too_small"]]
    small = sum(1 for k in ids if F.objs[int(k)]["too_small"])
    row = {"n_ivt_objects": int(len(ids)), "n_ar_objects": len(ar_ids), "n_small_objects": int(small),
           "ar_pixel_frac": float(ar.mean())}

    nan = float("nan")
    keys = ["parent_length_km", "parent_width_km", "parent_aspect", "parent_orientation_deg",
            "parent_centroid_lat", "parent_centroid_lon", "parent_max_ivt", "parent_mean_ivt",
            "parent_inside_frac", "parent_touches_edge", "inpatch_length_km", "inpatch_width_km",
            "inpatch_aspect", "inpatch_orientation_deg", "inpatch_orientation_px",
            "inpatch_row", "inpatch_col", "parent_landfall"]
    row.update({k: nan for k in keys})
    row["has_ar"] = bool(ar_ids)
    if ar_ids:
        pid, pin = max(ar_ids, key=lambda t: t[1])
        o = F.objs[pid]
        row.update(parent_length_km=o["length_km"], parent_width_km=o["width_km"],
                   parent_aspect=o["aspect_ratio"], parent_orientation_deg=o["orientation_deg"],
                   parent_centroid_lat=o["centroid_lat"], parent_centroid_lon=o["centroid_lon"],
                   parent_max_ivt=o["max_ivt"], parent_mean_ivt=o["mean_ivt"],
                   parent_inside_frac=pin / F.sizes[pid],
                   parent_touches_edge=float(pid in F.edge_ids))
        rr, cc = np.nonzero(lab == pid)
        if len(rr) >= 2:
            g = object_geometry(lats[r0 + rr], lons[c0 + cc], dlat, dlon)
            row.update(inpatch_length_km=g["length_km"], inpatch_width_km=g["width_km"],
                       inpatch_aspect=g["aspect_ratio"], inpatch_orientation_deg=g["orientation_deg"])
        row.update(inpatch_orientation_px=_pixel_orientation(rr, cc),
                   inpatch_row=float(rr.mean()), inpatch_col=float(cc.mean()))
        if F.land is not None:
            row["parent_landfall"] = float((F.land & (F.labels == pid)).any())

    row["nearmiss_present"] = bool(nm_ids)
    row["nearmiss_frac"] = float(F.nearmiss[sl].mean())
    for k in ("nearmiss_fail_length", "nearmiss_fail_aspect", "nearmiss_fail_lat",
              "nearmiss_aspect", "nearmiss_length_km", "nearmiss_max_ivt"):
        row[k] = nan
    if nm_ids:
        nid, _ = max(nm_ids, key=lambda t: t[1])
        o = F.objs[nid]
        row.update(nearmiss_fail_length=float(o["fail_length"]),
                   nearmiss_fail_aspect=float(o["fail_aspect"]),
                   nearmiss_fail_lat=float(o["fail_lat"]),
                   nearmiss_aspect=o["aspect_ratio"], nearmiss_length_km=o["length_km"],
                   nearmiss_max_ivt=o["max_ivt"])

    ivt = F.ivt[sl]
    flank = F.flank[sl]
    row["core_ivt"] = float(ivt[ar].mean()) if ar.any() else nan
    row["flank_ivt"] = float(ivt[flank].mean()) if flank.any() else nan
    row["flank_contrast"] = (float(np.log1p(row["core_ivt"]) - np.log1p(row["flank_ivt"]))
                             if ar.any() and flank.any() else nan)
    row["flank_area_frac"] = float(flank.mean())
    if F.land is not None:
        land = F.land[sl]
        row["patch_land_frac"] = float(land.mean())
        row["inpatch_landfall"] = float((ar & land).any())
    else:
        row["patch_land_frac"] = row["inpatch_landfall"] = nan

    masks = []
    for layer in (F.ar, F.nearmiss, F.boundary, F.flank,
                  F.land if F.land is not None else np.zeros_like(F.ar)):
        coarse = coarsen_mean(layer[sl].astype(np.float32), factor) >= 0.5
        masks.append(np.packbits(coarse.ravel()))
    return row, np.stack(masks)


def build_concepts(icfg: InterpretConfig) -> pd.DataFrame:
    cfg = icfg.data_pipeline()
    fpath = cfg.processed_dir / "fields.nc"
    if not fpath.exists():
        raise FileNotFoundError(f"{fpath} missing: run 02_process_physics.py")
    ds = xr.open_dataset(fpath)
    name = ds.attrs.get("ivt_source", "ivt_native")
    v_name = f"{name}_v"
    lats, lons = ds["latitude"].values, ds["longitude"].values
    dlat, dlon = float(abs(lats[1] - lats[0])), float(abs(lons[1] - lons[0]))
    all_times = pd.DatetimeIndex(ds["time"].values)
    time_index = {t: k for k, t in enumerate(all_times)}
    lsm = _load_lsm(cfg, lats, lons)
    f, P = cfg.coarsen_factor, cfg.patch_size
    size = f * P

    data = {s: load_data(icfg, s) for s in SPLITS}
    # Every (split, row) grouped by the field time of its label
    jobs = []
    for s in SPLITS:
        for r, t in enumerate(pd.DatetimeIndex(data[s]["label_time"])):
            jobs.append((time_index[t], s, r))
    jobs.sort()
    need = sorted({j[0] for j in jobs})
    print(f"Concept table: {sum(len(data[s]['y']) for s in SPLITS)} patches over {len(need)} map times")

    rows = {s: [None] * len(data[s]["y"]) for s in SPLITS}
    masks = {s: np.zeros((len(data[s]["y"]), len(MASK_LAYERS), P * P // 8), np.uint8) for s in SPLITS}
    by_time: dict = {}
    for tk, s, r in jobs:
        by_time.setdefault(tk, []).append((s, r))
    for c0 in range(0, len(need), ROWS_PER_CHUNK):
        chunk = need[c0:c0 + ROWS_PER_CHUNK]
        sub = ds.isel(time=chunk)
        ivt_c, v_c, ar_c = sub[name].values, sub[v_name].values, sub["ar_mask"].values.astype(bool)
        for n, tk in enumerate(chunk):
            F = _Field(ivt_c[n], v_c[n], ar_c[n], lats, lons, lsm, cfg, icfg)
            for s, r in by_time[tk]:
                d = data[s]
                row, m = _patch_row(F, f * int(d["i"][r]), f * int(d["j"][r]), size, f,
                                    lats, lons, dlat, dlon, icfg)
                rows[s][r] = row
                masks[s][r] = m
        print(f"  {min(c0 + ROWS_PER_CHUNK, len(need))}/{len(need)} map times")

    frames = []
    for s in SPLITS:
        d = data[s]
        ivt = np.expm1(d["X"].astype(np.float64))
        base = pd.DataFrame({
            "split": s, "row": np.arange(len(d["y"])), "time": d["time"], "label_time": d["label_time"],
            "season": season_labels(d["time"]), "month": pd.DatetimeIndex(d["time"]).month,
            "i": d["i"], "j": d["j"], "pos": patch_positions(cfg, d["i"], d["j"]),
            "lat": d["lat"], "lon": d["lon"], "y": d["y"], "ar_frac": d["ar_frac"],
            "naive_frac": d["naive_frac"],
            "max_ivt": ivt.max(axis=(1, 2)), "mean_ivt": ivt.mean(axis=(1, 2)),
            "frac_ge250": (ivt >= 250).mean(axis=(1, 2)), "frac_ge500": (ivt >= 500).mean(axis=(1, 2)),
            "frac_ge750": (ivt >= 750).mean(axis=(1, 2)),
        })
        frames.append(pd.concat([base, pd.DataFrame(rows[s])], axis=1))
        # Coarse AR mask must agree with the label coverage M (>= half a coarse cell)
        ar_layer = unpack_masks(masks[s][:, 0], P)
        agree = (ar_layer == (d["M"] >= 0.5)).mean()
        assert agree > 0.999, f"{s}: concept AR mask agrees with M on only {agree:.4f} of pixels"
        np.savez_compressed(icfg.cache_dir / f"concept_masks_{s}.npz", masks=masks[s],
                            layers=np.array(MASK_LAYERS))
    table = pd.concat(frames, ignore_index=True)
    table["truncated"] = (table["parent_inside_frac"] < icfg.truncated_frac).where(table["has_ar"])
    out = icfg.phase_dir(0) / "concepts.parquet"
    table.to_parquet(out, index=False)
    print(f"Saved {out} ({len(table)} rows, {table.shape[1]} columns)")
    write_json(icfg.phase_dir(0) / "concepts_summary.json", {
        "n_rows": len(table), "columns": list(table.columns), "lsm": lsm is not None,
        "by_split": {s: {"n": int((table["split"] == s).sum()),
                         "has_ar": float(table.loc[table["split"] == s, "has_ar"].mean()),
                         "nearmiss_present": float(table.loc[table["split"] == s, "nearmiss_present"].mean()),
                         "truncated_given_ar": float(table.loc[(table["split"] == s) & table["has_ar"],
                                                               "truncated"].astype(float).mean())}
                     for s in SPLITS}})
    return table


def unpack_masks(packed: np.ndarray, P: int) -> np.ndarray:
    """(N, P*P/8) packed bits -> (N, P, P) bool."""
    return np.unpackbits(packed, axis=-1)[..., :P * P].reshape(*packed.shape[:-1], P, P).astype(bool)


def load_concepts(icfg: InterpretConfig) -> pd.DataFrame:
    path = icfg.phase_dir(0) / "concepts.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run 06_interp_freeze.py --steps concepts")
    return pd.read_parquet(path)


def load_masks(icfg: InterpretConfig, split: str, rows=None) -> dict:
    """{layer: (N, P, P) bool} concept masks for a split (optionally a row subset)."""
    with np.load(icfg.cache_dir / f"concept_masks_{split}.npz") as z:
        packed = z["masks"] if rows is None else z["masks"][rows]
        layers = [str(x) for x in z["layers"]]
    P = int(round(np.sqrt(packed.shape[-1] * 8)))
    return {name: unpack_masks(packed[:, k], P) for k, name in enumerate(layers)}


def region_masks(X: np.ndarray, masks: dict, core_ivt: float = 750.0) -> dict:
    """Concept masks for dissection/grading, from packed layers plus the input X = log1p(IVT)."""
    ivt = np.expm1(X.astype(np.float64))
    ge250 = ivt >= 250.0
    return {
        "ar": masks["ar"], "ivt250": ge250, "ivt250_not_ar": ge250 & ~masks["ar"],
        "core750": ivt >= core_ivt, "nearmiss": masks["nearmiss"], "boundary": masks["boundary"],
        "flank": masks["flank"], "land": masks["land"],
    }
