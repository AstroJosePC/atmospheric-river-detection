"""Stage 01: download ERA5 pressure-level and single-level fields from the CDS.

Downloads q, u, v on 13 pressure levels plus surface pressure and ERA5's native
vertically integrated moisture fluxes, one file per month and dataset, into
data/raw/. Credentials come from ~/.cdsapirc (or CDSAPI_URL / CDSAPI_KEY);
nothing is stored in this repository.

    python 01_fetch_data.py --dry-run     # print requests only
    python 01_fetch_data.py               # download (skips existing months)
    python 01_fetch_data.py --synthetic   # write synthetic files (smoke tests only)
    python 01_fetch_data.py --only-months 2023-01 --overwrite   # refill one month
    python 01_fetch_data.py --lsm         # land-sea mask (dissection concepts)
"""

from ar_pipeline.cli import base_parser, config_from_args
from ar_pipeline.fetch import fetch


def main():
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print requests without downloading")
    parser.add_argument("--overwrite", action="store_true", help="re-download existing months")
    parser.add_argument("--only-months", nargs="+", default=None, metavar="YYYY-MM",
                        help="restrict the download to these months")
    parser.add_argument("--lsm", action="store_true",
                        help="download only the time-invariant land-sea mask")
    parser.add_argument("--synthetic", action="store_true",
                        help="write synthetic ERA5-like files instead of downloading")
    args = parser.parse_args()
    cfg = config_from_args(args)

    if args.synthetic:
        from ar_pipeline.synthetic import write_synthetic
        print(f"Writing SYNTHETIC data to {cfg.raw_dir} (not for scientific use)")
        write_synthetic(cfg, seed=cfg.seed)
        return

    print(f"ERA5 {cfg.start_date} -> {cfg.end_date}, area {cfg.area}, "
          f"{len(cfg.pressure_levels)} levels")
    fetch(cfg, dry_run=args.dry_run, overwrite=args.overwrite, only_months=args.only_months,
          lsm_only=args.lsm)


if __name__ == "__main__":
    main()
