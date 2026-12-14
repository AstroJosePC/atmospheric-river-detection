"""Synthetic ERA5-like files for smoke-testing the pipeline without CDS access.

Files mimic the new CDS NetCDF schema (valid_time, pressure_level, latitude,
longitude; q/u/v and sp/viwve/viwvn; scalar `number`, per-time `expver`) so the
real loading path is exercised. Each field contains:

* a tropical moisture belt near 12N whose trade-wind transport hovers around
  the 250 kg m-1 s-1 threshold (naive-rule false alarms);
* intermittent extratropical AR filaments pulsing every ~2.5 days and drifting east;
* occasional compact midlatitude moisture blobs (too short to be ARs);
* "terrain" east of 124W where surface pressure falls toward ~800 hPa.

The numbers are only plausible, not realistic; never use them for results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .config import PipelineConfig
from .io_era5 import lsm_path, month_chunks, pl_path, sl_path
from .ivt import column_integral


def _grid(cfg: PipelineConfig):
    n, w, s, e = cfg.area
    lats = np.arange(n, s - 1e-6, -0.25)
    lons = np.arange(w, e + 1e-6, 0.25)
    return lats, lons


def _surface_state(tau_h: float, lat2d, lon2d, rng):
    """Surface q (kg/kg) and winds (m/s) at hours-since-start tau_h."""
    day = tau_h / 24.0
    # Tropical belt and trade winds, strength pulsing on a ~4-day cycle
    trop = np.exp(-((lat2d - 12.0) / 7.0) ** 2)
    q = 0.003 + 0.0105 * trop
    u = -7.5 * trop * (1.0 + 0.35 * np.sin(2 * np.pi * day / 4.0)) \
        + 9.0 * np.clip(np.tanh((lat2d - 28.0) / 6.0), 0, None)
    v = np.zeros_like(lat2d)

    # AR filaments: pulses every 2.5 days, each drifting eastward
    phase = (day % 2.5) / 2.5
    amp = np.exp(-((phase - 0.5) / 0.22) ** 2)
    event = int(day // 2.5)
    erng = np.random.default_rng(1000 + event)
    lat0 = 24.0 + 6.0 * erng.random()
    lon0 = -172.0 + 10.0 * erng.random() + 12.0 * phase
    dlat, dlon = 14.0 + 6.0 * erng.random(), 30.0 + 10.0 * erng.random()
    proj = ((lon2d - lon0) * dlon + (lat2d - lat0) * dlat) / (dlon ** 2 + dlat ** 2)
    t = np.clip(proj, 0, 1)
    dist = np.hypot((lon2d - (lon0 + dlon * t)) * np.cos(np.deg2rad(lat2d)),
                    lat2d - (lat0 + dlat * t))
    core = amp * np.exp(-0.5 * (dist / 1.4) ** 2)
    q = q + 0.010 * core
    u = u + 14.0 * core
    v = v + 11.0 * core

    # Compact midlatitude blob on alternate days
    if int(day) % 2 == 0:
        blob = np.exp(-0.5 * (np.hypot((lon2d + 150 + 3 * np.sin(day)) * 0.6, lat2d - 50) / 2.0) ** 2)
        q = q + 0.009 * blob
        u = u + 15.0 * blob

    # Small large-scale noise
    kx, ky, ph = rng.uniform(0.02, 0.08), rng.uniform(0.02, 0.08), rng.uniform(0, 2 * np.pi)
    q = q * (1.0 + 0.08 * np.sin(kx * lon2d * 4 + ky * lat2d * 4 + ph))
    return q, u, v


def write_synthetic(cfg: PipelineConfig, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    lats, lons = _grid(cfg)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    levels = np.array(sorted(cfg.pressure_levels, reverse=True), dtype=float)
    shape_fac = (levels / 1000.0) ** 3                       # q decays with height
    wind_fac = 1.0 + 0.5 * (1.0 - levels / 1000.0)            # wind increases with height
    sp2d = 101500.0 - np.clip(lon2d + 124.0, 0, None) * 1500.0
    start = pd.Timestamp(cfg.start_date)

    # Land-sea mask: the synthetic "terrain" east of 124W is land
    lsm = (lon2d > -124.0).astype(np.float32)
    xr.Dataset({"lsm": (("valid_time", "latitude", "longitude"), lsm[None])},
               coords={"valid_time": [start], "latitude": lats, "longitude": lons}
               ).to_netcdf(lsm_path(cfg.raw_dir))
    written = [lsm_path(cfg.raw_dir)]
    for year, month, days in month_chunks(cfg.start_date, cfg.end_date, cfg.months):
        times = pd.DatetimeIndex([pd.Timestamp(f"{year}-{month:02d}-{d} {h}")
                                  for d in days for h in cfg.hours])
        T, L, Y, X = len(times), len(levels), len(lats), len(lons)
        q = np.empty((T, L, Y, X), np.float32)
        u = np.empty_like(q)
        v = np.empty_like(q)
        for k, ts in enumerate(times):
            qs, us, vs = _surface_state((ts - start) / pd.Timedelta(hours=1), lat2d, lon2d, rng)
            q[k] = qs[None] * shape_fac[:, None, None]
            u[k] = us[None] * wind_fac[:, None, None]
            v[k] = vs[None] * wind_fac[:, None, None]
        sp = np.broadcast_to(sp2d, (T, Y, X)).astype(np.float32)
        p_pa = levels * 100.0
        noise = lambda: 1.0 + 0.03 * rng.standard_normal((T, Y, X))
        viwve = (column_integral(q * u, p_pa, sp, cfg.gravity) * noise()).astype(np.float32)
        viwvn = (column_integral(q * v, p_pa, sp, cfg.gravity) * noise()).astype(np.float32)

        coords = {"valid_time": times, "latitude": lats, "longitude": lons}
        pl = xr.Dataset(
            {"q": (("valid_time", "pressure_level", "latitude", "longitude"), q),
             "u": (("valid_time", "pressure_level", "latitude", "longitude"), u),
             "v": (("valid_time", "pressure_level", "latitude", "longitude"), v)},
            coords={**coords, "pressure_level": levels, "number": 0,
                    "expver": ("valid_time", np.array(["0001"] * T))},
        )
        sl = xr.Dataset(
            {"sp": (("valid_time", "latitude", "longitude"), sp),
             "viwve": (("valid_time", "latitude", "longitude"), viwve),
             "viwvn": (("valid_time", "latitude", "longitude"), viwvn)},
            coords={**coords, "number": 0, "expver": ("valid_time", np.array(["0001"] * T))},
        )
        # Mirror fetch.build_requests: pressure levels only where they are needed
        out = [sl_path(cfg.raw_dir, year, month)]
        sl.to_netcdf(out[0])
        if cfg.needs_pl(year, month):
            out.append(pl_path(cfg.raw_dir, year, month))
            pl.to_netcdf(out[1])
        written += out
        print(f"  synthetic {year}-{month:02d}: {T} times -> {', '.join(o.name for o in out)}")
    return written
