"""Full-field geometric AR identification (Rutz et al. 2014; Guan & Waliser 2015).

At each timestep the IVT >= threshold mask is segmented into 8-connected
objects on the native grid. Each object's shape is measured in kilometres:

* pixel centres are projected with a sinusoidal (equal-area) projection about
  the object's centroid, x = 111.3 cos(lat) (lon - lon_c), y = 111.3 lat;
* the area-weighted second-moment matrix (each pixel treated as a uniform
  rectangle, adding d^2/12 per axis) gives eigenvalues l1 >= l2;
* length = 4 sqrt(l1) and width = 4 sqrt(l2), the same moment definition used by
  skimage.measure.regionprops, but on a metric grid instead of index space.

An object is an AR if length >= min_length_km, length/width >= min_aspect_ratio
and centroid latitude >= min_centroid_lat (optionally also mean IVT_v > 0).
Objects touching the domain edge can be truncated, so their length is a lower
bound; this makes the filter conservative, never permissive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

KM_PER_DEG = 111.3
_STRUCTURE = np.ones((3, 3), dtype=bool)


def object_geometry(lat: np.ndarray, lon: np.ndarray, dlat: float, dlon: float,
                    weights: np.ndarray | None = None) -> dict:
    """Shape descriptors for the pixels (lat[i], lon[i]) of one object."""
    w = np.ones_like(lat, dtype=float) if weights is None else np.asarray(weights, float)
    w = w * np.cos(np.deg2rad(lat))                    # pixel area ~ cos(lat)
    w = w / w.sum()
    lat_c = float(np.sum(w * lat))
    lon_c = float(np.sum(w * lon))

    x = KM_PER_DEG * np.cos(np.deg2rad(lat)) * (lon - lon_c)
    y = KM_PER_DEG * (lat - lat_c)
    xm, ym = np.sum(w * x), np.sum(w * y)
    dx = KM_PER_DEG * np.cos(np.deg2rad(lat_c)) * dlon
    dy = KM_PER_DEG * dlat
    cxx = np.sum(w * (x - xm) ** 2) + dx ** 2 / 12.0
    cyy = np.sum(w * (y - ym) ** 2) + dy ** 2 / 12.0
    cxy = np.sum(w * (x - xm) * (y - ym))
    eig, vec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
    l2, l1 = max(eig[0], 1e-12), max(eig[1], 1e-12)
    # Major-axis direction, degrees counter-clockwise from east, in (-90, 90]
    ex, ey = vec[0, 1], vec[1, 1]
    orient = float(np.degrees(np.arctan2(ey, ex)))
    orient = orient - 180.0 if orient > 90.0 else orient + 180.0 if orient <= -90.0 else orient

    length = 4.0 * np.sqrt(l1)
    width = 4.0 * np.sqrt(l2)
    return {
        "centroid_lat": lat_c,
        "centroid_lon": lon_c,
        "length_km": float(length),
        "width_km": float(width),
        "aspect_ratio": float(length / width),
        "eccentricity": float(np.sqrt(1.0 - l2 / l1)),
        "orientation_deg": orient,
    }


def label_objects(ivt: np.ndarray, ivt_v: np.ndarray, lats: np.ndarray,
                  lons: np.ndarray, cfg) -> tuple:
    """Segment and classify one 2-D field.

    Returns (labels int (Y, X), ar_mask bool (Y, X), list of per-object dicts).
    `labels` holds the 8-connected IVT >= threshold components (0 = background);
    each object dict carries its `object_id` (the label value) and, besides the
    geometry, which criterion it failed (`fail_*` flags; `too_small` objects are
    below min_object_pixels and get no geometry).
    """
    dlat = float(abs(lats[1] - lats[0])) if len(lats) > 1 else 0.25
    dlon = float(abs(lons[1] - lons[0])) if len(lons) > 1 else 0.25

    candidate = np.nan_to_num(ivt) >= cfg.ivt_threshold
    labels, n = ndimage.label(candidate, structure=_STRUCTURE)
    ar_mask = np.zeros_like(candidate)
    objects = []
    if n == 0:
        return labels, ar_mask, objects

    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    slices = ndimage.find_objects(labels)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labels[slc] == idx
        n_pix = int(sub.sum())
        if n_pix < cfg.min_object_pixels:
            objects.append({"object_id": idx, "n_pixels": n_pix, "is_ar": False, "too_small": True})
            continue
        geo = object_geometry(lat2d[slc][sub], lon2d[slc][sub], dlat, dlon)
        mean_v = float(np.mean(ivt_v[slc][sub]))
        fails = {
            "fail_length": geo["length_km"] < cfg.min_length_km,
            "fail_aspect": geo["aspect_ratio"] < cfg.min_aspect_ratio,
            "fail_lat": geo["centroid_lat"] < cfg.min_centroid_lat,
            "fail_poleward": bool(cfg.require_poleward and mean_v <= 0),
        }
        is_ar = not any(fails.values())
        if is_ar:
            ar_mask[slc] |= sub
        objects.append({
            "object_id": idx, "n_pixels": n_pix, "mean_ivt": float(np.mean(ivt[slc][sub])),
            "max_ivt": float(np.max(ivt[slc][sub])), "mean_ivt_v": mean_v,
            "is_ar": bool(is_ar), "too_small": False, **geo, **fails,
        })
    return labels, ar_mask, objects


def label_timestep(ivt: np.ndarray, ivt_v: np.ndarray, lats: np.ndarray,
                   lons: np.ndarray, cfg) -> tuple:
    """Return (ar_mask bool (Y, X), list of per-object dicts) for one 2-D field."""
    _, ar_mask, objects = label_objects(ivt, ivt_v, lats, lons, cfg)
    keep = ("object_id", "n_pixels", "mean_ivt", "max_ivt", "mean_ivt_v", "is_ar",
            "centroid_lat", "centroid_lon", "length_km", "width_km", "aspect_ratio", "eccentricity")
    return ar_mask, [{k: o[k] for k in keep} for o in objects if not o["too_small"]]


def label_fields(ivt: np.ndarray, ivt_v: np.ndarray, times: np.ndarray,
                 lats: np.ndarray, lons: np.ndarray, cfg) -> tuple:
    """Apply label_timestep to every time. Returns (mask (T, Y, X), objects DataFrame)."""
    masks = np.zeros(ivt.shape, dtype=bool)
    rows = []
    for t in range(ivt.shape[0]):
        masks[t], objs = label_timestep(ivt[t], ivt_v[t], lats, lons, cfg)
        for o in objs:
            o["time"] = pd.Timestamp(times[t])
        rows.extend(objs)
    columns = ["time", "object_id", "n_pixels", "centroid_lat", "centroid_lon", "length_km",
               "width_km", "aspect_ratio", "eccentricity", "mean_ivt", "max_ivt",
               "mean_ivt_v", "is_ar"]
    return masks, pd.DataFrame(rows, columns=columns)


def self_check(cfg) -> None:
    """Planted-object checks of the geometric filter; raises AssertionError on failure."""
    lats = np.arange(60.0, 9.99, -0.25)
    lons = np.arange(-180.0, -109.99, 0.25)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    field = np.full(lat2d.shape, 50.0)

    # 1) Extratropical filament: ~3 deg wide band from (30N,-165) to (48N,-128), ~3800 km long
    t = np.clip(((lon2d + 165) * 37 + (lat2d - 30) * 18) / (37 ** 2 + 18 ** 2), 0, 1)
    dist = np.hypot(lon2d - (-165 + 37 * t), lat2d - (30 + 18 * t))
    field[dist < 1.5] = 500.0
    # 2) Tropical round blob centred at 15N (rejected by latitude and aspect ratio)
    field[np.hypot(lon2d + 150, lat2d - 15) < 5] = 450.0
    # 3) Compact midlatitude blob, round in km (rejected by length and aspect ratio)
    field[np.hypot((lon2d + 172) * np.cos(np.deg2rad(52)), lat2d - 52) < 3] = 600.0

    ivt_v = np.ones_like(field)
    mask, objs = label_timestep(field, ivt_v, lats, lons, cfg)
    df = pd.DataFrame(objs)
    assert len(df) == 3, f"expected 3 objects, found {len(df)}"
    fil = df.loc[df["centroid_lat"].between(35, 43)].iloc[0]
    tro = df.loc[df["centroid_lat"] < 20].iloc[0]
    com = df.loc[df["centroid_lat"] > 50].iloc[0]
    assert fil["is_ar"], f"filament rejected: {fil.to_dict()}"
    assert 3000 < fil["length_km"] < 4800, f"filament length {fil['length_km']:.0f} km"
    assert not tro["is_ar"], "tropical blob accepted"
    assert not com["is_ar"], "compact blob accepted"
    assert com["aspect_ratio"] < 1.3, f"round blob aspect {com['aspect_ratio']:.2f}"
    assert mask.sum() == fil["n_pixels"], "AR mask does not match the filament"
    # The filament runs ENE (dlon 37 deg, dlat 18 deg); in km its axis is ~35 deg north of east
    _, _, full = label_objects(field, ivt_v, lats, lons, cfg)
    ang = next(o for o in full if o["is_ar"])["orientation_deg"]
    assert 20 < ang < 50, f"filament orientation {ang:.1f} deg"
