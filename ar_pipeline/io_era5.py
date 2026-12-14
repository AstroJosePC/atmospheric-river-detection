"""Reading ERA5 NetCDF files from the CDS and normalizing their naming.

The new CDS (2024+) returns `valid_time` / `pressure_level` coordinates and
short names such as `q`, `u`, `v`, `sp`, `viwve`, `viwvn`; older files and GRIB
conversions may use long names or parameter codes (`p71.162`, `p72.162`). Every
dataset is mapped onto one canonical schema:

    dims   : time, level (hPa), latitude (descending), longitude (-180..180, ascending)
    vars   : q, u, v                (pressure levels)
             sp, viwve, viwvn       (single levels)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

NAME_MAP = {
    "valid_time": "time",
    "pressure_level": "level",
    "isobaricInhPa": "level",
    "lat": "latitude",
    "lon": "longitude",
    "specific_humidity": "q",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "surface_pressure": "sp",
    "vertical_integral_of_eastward_water_vapour_flux": "viwve",
    "vertical_integral_of_northward_water_vapour_flux": "viwvn",
    "p71.162": "viwve",
    "p72.162": "viwvn",
    "land_sea_mask": "lsm",
}
DROP_VARS = ["number", "expver", "step", "surface"]

PL_REQUIRED = ("q", "u", "v")
SL_REQUIRED = ("sp", "viwve", "viwvn")


def pl_path(raw_dir: Path, year: int, month: int) -> Path:
    return Path(raw_dir) / f"era5_pl_{year:04d}{month:02d}.nc"


def sl_path(raw_dir: Path, year: int, month: int) -> Path:
    return Path(raw_dir) / f"era5_sl_{year:04d}{month:02d}.nc"


def lsm_path(raw_dir: Path) -> Path:
    """Time-invariant ERA5 land-sea mask (fraction of land, 0..1)."""
    return Path(raw_dir) / "era5_lsm.nc"


def normalize(ds: xr.Dataset) -> xr.Dataset:
    """Rename to the canonical schema and fix coordinate order/convention."""
    ds = ds.rename({k: v for k, v in NAME_MAP.items() if k in ds.variables or k in ds.dims})
    ds = ds.drop_vars([v for v in DROP_VARS if v in ds.variables], errors="ignore")

    # Some CDS outputs keep a length-1 ensemble/expver dimension
    for dim in list(ds.dims):
        if dim not in ("time", "level", "latitude", "longitude") and ds.sizes[dim] == 1:
            ds = ds.squeeze(dim, drop=True)

    if "longitude" in ds.coords:
        lon = ds["longitude"].values
        if lon.max() > 180:
            ds = ds.assign_coords(longitude=((lon + 180.0) % 360.0) - 180.0)
        ds = ds.sortby("longitude")
    if "latitude" in ds.coords:
        ds = ds.sortby("latitude", ascending=False)
    if "level" in ds.coords:
        ds = ds.sortby("level", ascending=False)  # surface (high p) first
    if "time" in ds.coords:
        ds = ds.sortby("time")
    return ds


def open_dataset(path: Path, required: tuple) -> xr.Dataset:
    ds = normalize(xr.open_dataset(path))
    missing = [v for v in required if v not in ds]
    if missing:
        raise KeyError(
            f"{path} is missing variables {missing}; found {list(ds.data_vars)}. "
            "Re-download with 01_fetch_data.py."
        )
    return ds


def month_chunks(start: str, end: str, months=None) -> list:
    """[(year, month, [day strings])] covering start..end inclusive.

    `months` optionally restricts the calendar months kept (e.g. Oct-Mar).
    """
    keep = None if months is None else {int(m) for m in months}
    chunks: dict = {}
    for d in pd.date_range(start, end, freq="D"):
        if keep is not None and d.month not in keep:
            continue
        chunks.setdefault((d.year, d.month), []).append(f"{d.day:02d}")
    return [(y, m, days) for (y, m), days in sorted(chunks.items())]


def find_monthly_files(cfg) -> list:
    """Return sorted [(yyyymm, pl_file or None, sl_file)] for every configured month.

    The single-level file is required for every month in start..end x months.
    The pressure-level file is required where `cfg.needs_pl` is true and is
    otherwise ignored, even if present on disk.
    """
    raw_dir = Path(cfg.raw_dir)
    files, missing = [], []
    for year, month, _ in month_chunks(cfg.start_date, cfg.end_date, cfg.months):
        sl, pl = sl_path(raw_dir, year, month), pl_path(raw_dir, year, month)
        need_pl = cfg.needs_pl(year, month)
        if not sl.exists():
            missing.append(sl.name)
        if need_pl and not pl.exists():
            missing.append(pl.name)
        files.append((f"{year:04d}{month:02d}", pl if need_pl else None, sl))
    if missing:
        shown = ", ".join(missing[:6]) + (f" ... ({len(missing)} total)" if len(missing) > 6 else "")
        raise FileNotFoundError(f"Missing ERA5 files in {raw_dir}: {shown}. Run 01_fetch_data.py first.")
    return files


def check_same_grid(a: xr.Dataset, b: xr.Dataset) -> None:
    for c in ("latitude", "longitude"):
        assert a.sizes[c] == b.sizes[c] and np.allclose(a[c].values, b[c].values), \
            f"{c} grids differ between pressure-level and single-level files"
