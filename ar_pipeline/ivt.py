"""Integrated vapor transport (IVT) from pressure-level q, u, v.

    IVT_u = (1/g) * integral_{p_top}^{p_sfc} q u dp,   IVT_v likewise,
    IVT   = sqrt(IVT_u^2 + IVT_v^2)

ERA5 pressure-level fields are extrapolated below ground over high terrain, so a
plain trapezoid over all levels integrates "subterranean" air. The masked
quadrature below integrates only from the surface pressure upward:

* a layer [p_k, p_{k+1}] entirely above ground uses the trapezoid mean;
* the layer that contains the surface is cut at sp and uses the value at its
  upper (above-ground) level;
* if sp exceeds the lowest level (e.g. 1020 hPa over the ocean) the thin
  sp -> p_0 slab is added with the lowest-level value.

The unmasked trapezoid is kept alongside for the terrain-effect diagnostic.
"""

from __future__ import annotations

import numpy as np
import xarray as xr


def column_integral(f: np.ndarray, p_pa: np.ndarray, sp_pa: np.ndarray | None,
                    gravity: float) -> np.ndarray:
    """Vertically integrate f over pressure.

    f      : (T, L, Y, X) integrand, level axis 1
    p_pa   : (L,) level pressures in Pa
    sp_pa  : (T, Y, X) surface pressure in Pa, or None for the unmasked trapezoid
    returns: (T, Y, X) integral / g
    """
    order = np.argsort(p_pa)[::-1]          # surface (high p) first
    f = np.nan_to_num(np.asarray(f, dtype=np.float64)[:, order])
    p = np.asarray(p_pa, dtype=np.float64)[order]
    total = np.zeros((f.shape[0],) + f.shape[2:], dtype=np.float64)

    if sp_pa is None:
        for k in range(len(p) - 1):
            total += 0.5 * (f[:, k] + f[:, k + 1]) * (p[k] - p[k + 1])
        return total / gravity

    sp = np.asarray(sp_pa, dtype=np.float64)
    total += f[:, 0] * np.clip(sp - p[0], 0.0, None)
    for k in range(len(p) - 1):
        bottom = np.minimum(p[k], sp)
        thickness = np.clip(bottom - p[k + 1], 0.0, None)
        value = np.where(p[k] <= sp, 0.5 * (f[:, k] + f[:, k + 1]), f[:, k + 1])
        total += value * thickness
    return total / gravity


def compute_ivt(pl: xr.Dataset, sl: xr.Dataset, gravity: float) -> xr.Dataset:
    """IVT fields for one month of normalized ERA5 data (see io_era5.normalize)."""
    pl = pl.transpose("time", "level", "latitude", "longitude")
    sl = sl.transpose("time", "latitude", "longitude").reindex(time=pl["time"])
    if bool(sl["sp"].isnull().any()):
        raise ValueError("Single-level times do not cover the pressure-level times")

    p_pa = pl["level"].values.astype(np.float64) * 100.0
    q = pl["q"].values
    qu = q * pl["u"].values
    qv = q * pl["v"].values
    sp = sl["sp"].values

    ivt_u = column_integral(qu, p_pa, sp, gravity)
    ivt_v = column_integral(qv, p_pa, sp, gravity)
    ivt_u_raw = column_integral(qu, p_pa, None, gravity)
    ivt_v_raw = column_integral(qv, p_pa, None, gravity)

    dims = ("time", "latitude", "longitude")
    coords = {c: pl[c] for c in dims}
    as_da = lambda a: xr.DataArray(a.astype(np.float32), dims=dims, coords=coords)
    return xr.Dataset({
        "ivt_u": as_da(ivt_u),
        "ivt_v": as_da(ivt_v),
        "ivt": as_da(np.hypot(ivt_u, ivt_v)),
        "ivt_unmasked": as_da(np.hypot(ivt_u_raw, ivt_v_raw)),
        "sp": as_da(sp),
    }).merge(native_ivt(sl))


def native_ivt(sl: xr.Dataset) -> xr.Dataset:
    """ERA5's own vertically integrated moisture flux (viwve, viwvn) as IVT fields."""
    sl = sl.transpose("time", "latitude", "longitude")
    dims = ("time", "latitude", "longitude")
    coords = {c: sl[c] for c in dims}
    native_u = sl["viwve"].values
    native_v = sl["viwvn"].values
    as_da = lambda a: xr.DataArray(a.astype(np.float32), dims=dims, coords=coords)
    return xr.Dataset({
        "ivt_native_u": as_da(native_u),
        "ivt_native_v": as_da(native_v),
        "ivt_native": as_da(np.hypot(native_u, native_v)),
    })


def self_check(gravity: float = 9.80665) -> None:
    """Analytic checks of the quadrature; raises AssertionError on failure."""
    levels_hpa = np.array([300, 500, 700, 850, 925, 1000], dtype=float)
    p = levels_hpa * 100.0
    c = 0.05  # constant q*u in (kg/kg)(m/s)
    f = np.full((1, len(p), 1, 3), c)
    sp = np.array([[[100000.0, 85000.0, 101000.0]]])  # at 1000, at 850, below 1000 hPa

    got = column_integral(f, p, sp, gravity)[0, 0]
    expected = c * (np.minimum(sp[0, 0], 1e9) - 30000.0) / gravity
    assert np.allclose(got, expected), f"masked integral {got} != {expected}"

    got_raw = column_integral(f, p, None, gravity)[0, 0]
    assert np.allclose(got_raw, c * 70000.0 / gravity), "unmasked integral wrong"

    # Linear profile in p is integrated exactly by the trapezoid rule
    lin = (p / 1e5)[None, :, None, None] * np.ones((1, len(p), 1, 1))
    got_lin = column_integral(lin, p, None, gravity)[0, 0, 0]
    exp_lin = (1e5 ** 2 - 3e4 ** 2) / (2 * 1e5) / gravity
    assert np.isclose(got_lin, exp_lin), f"linear profile {got_lin} != {exp_lin}"

    # Level order must not matter
    shuffled = column_integral(f[:, ::-1], p[::-1], sp, gravity)[0, 0]
    assert np.allclose(shuffled, got), "integral depends on level order"
