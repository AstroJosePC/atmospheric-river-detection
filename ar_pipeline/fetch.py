"""ERA5 download through the Copernicus Climate Data Store (CDS).

Credentials are never stored in code. `cdsapi` reads them, in order, from the
CDSAPI_URL / CDSAPI_KEY environment variables, the file named by CDSAPI_RC, a
repository-local `.cdsapirc` (gitignored), or `~/.cdsapirc`.

Requests are split per calendar month and per dataset (pressure levels vs single
levels) to stay well under CDS request-size limits; each month is skipped when
its file already exists, so an interrupted fetch can simply be re-run.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import xarray as xr

from .config import PipelineConfig
from .io_era5 import lsm_path, month_chunks, pl_path, sl_path

PL_DATASET = "reanalysis-era5-pressure-levels"
SL_DATASET = "reanalysis-era5-single-levels"


def _common(cfg: PipelineConfig, year: int, month: int, days: list) -> dict:
    return {
        "product_type": ["reanalysis"],
        "year": [f"{year:04d}"],
        "month": [f"{month:02d}"],
        "day": days,
        "time": list(cfg.hours),
        "area": list(cfg.area),
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def build_requests(cfg: PipelineConfig, only_months=None) -> list:
    """Return [(dataset, request_dict, output_path)] for every month.

    Single levels are fetched for every month; pressure levels only where
    `cfg.needs_pl` says so (all months for computed IVT, else `pl_months`).
    `only_months` (list of "YYYY-MM") restricts the requests to those months.
    """
    keep = None if only_months is None else set(only_months)
    requests = []
    for year, month, days in month_chunks(cfg.start_date, cfg.end_date, cfg.months):
        if keep is not None and f"{year:04d}-{month:02d}" not in keep:
            continue
        if cfg.needs_pl(year, month):
            pl = _common(cfg, year, month, days)
            pl["variable"] = list(cfg.pl_variables)
            pl["pressure_level"] = [str(p) for p in cfg.pressure_levels]
            requests.append((PL_DATASET, pl, pl_path(cfg.raw_dir, year, month)))

        sl = _common(cfg, year, month, days)
        sl["variable"] = list(cfg.sl_variables)
        requests.append((SL_DATASET, sl, sl_path(cfg.raw_dir, year, month)))
    return requests


def lsm_request(cfg: PipelineConfig) -> tuple:
    """(dataset, request, path) for the time-invariant land-sea mask."""
    req = _common(cfg, 2023, 1, ["01"])
    req["time"] = ["00:00"]
    req["variable"] = ["land_sea_mask"]
    return SL_DATASET, req, lsm_path(cfg.raw_dir)


def _make_client():
    import cdsapi

    if "CDSAPI_RC" not in os.environ and Path(".cdsapirc").exists():
        os.environ["CDSAPI_RC"] = str(Path(".cdsapirc").resolve())

    has_env = "CDSAPI_URL" in os.environ and "CDSAPI_KEY" in os.environ
    rc = Path(os.environ.get("CDSAPI_RC", Path.home() / ".cdsapirc"))
    if not has_env and not rc.exists():
        raise RuntimeError(
            "No CDS credentials found. Create ~/.cdsapirc containing\n"
            "  url: https://cds.climate.copernicus.eu/api\n"
            "  key: <your-personal-access-token>\n"
            "or set CDSAPI_URL and CDSAPI_KEY."
        )
    return cdsapi.Client()


def _finalize_download(tmp: Path, target: Path) -> None:
    """Move a finished download into place, unpacking a zip if CDS sent one."""
    if zipfile.is_zipfile(tmp):
        with tempfile.TemporaryDirectory() as extract_dir:
            with zipfile.ZipFile(tmp) as zf:
                zf.extractall(extract_dir)
            members = sorted(Path(extract_dir).rglob("*.nc"))
            if not members:
                raise RuntimeError(f"Zip from CDS contained no .nc files: {tmp}")
            parts = [xr.open_dataset(m).load() for m in members]
            xr.merge(parts, compat="override", join="exact").to_netcdf(target)
        tmp.unlink()
    else:
        shutil.move(str(tmp), str(target))


def fetch(cfg: PipelineConfig, dry_run: bool = False, overwrite: bool = False,
          only_months=None, lsm_only: bool = False) -> list:
    """Download the configured months (or only `only_months`, or only the land-sea mask).

    With overwrite, an existing file is renamed to <name>.partial.bak before the
    new download, never deleted, so a frozen run's inputs stay recoverable.
    """
    if only_months is not None:
        bad = [m for m in only_months if not any(
            f"{y:04d}-{mo:02d}" == m for y, mo, _ in month_chunks(cfg.start_date, cfg.end_date, cfg.months))]
        if bad:
            raise ValueError(f"--only-months {bad} are outside the configured dates/months")
    requests = [lsm_request(cfg)] if lsm_only else build_requests(cfg, only_months)
    if dry_run:
        for dataset, req, out in requests:
            print(f"[dry-run] {dataset} -> {out}")
            for k, v in req.items():
                print(f"    {k}: {v}")
        return [out for _, _, out in requests]

    client = None
    written = []
    for dataset, req, out in requests:
        if out.exists() and not overwrite:
            print(f"Exists, skipping: {out}")
            written.append(out)
            continue
        if client is None:
            client = _make_client()
        if out.exists():
            backup = out.with_name(out.name + ".partial.bak")
            shutil.move(str(out), str(backup))
            print(f"  kept previous file as {backup}")
        tmp = out.with_suffix(".download")
        print(f"Requesting {dataset} {req['variable'][0] if lsm_only else req['year'][0] + '-' + req['month'][0]} -> {out}")
        client.retrieve(dataset, req, str(tmp))
        _finalize_download(tmp, out)
        written.append(out)
        print(f"  done: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return written
