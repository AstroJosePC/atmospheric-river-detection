"""Stage 02: compute IVT, label ARs geometrically on the full grid, build patches.

Reads data/raw/era5_{pl,sl}_YYYYMM.nc and writes to data/processed/:
    fields.nc          IVT (sp-masked, unmasked, ERA5 native), M_AR and naive masks
    ivt_objects.csv    geometry of every IVT >= 250 object and its AR verdict
    {train,val,test}.npz   log1p(IVT) patches, labels, patch masks, metadata
    split_info.json    class balance and naive-rule false-alarm statistics
"""

from ar_pipeline.cli import base_parser, config_from_args
from ar_pipeline.processing import run_processing


def main():
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--lead-hours", type=int, default=None,
                        help="label X_t with the AR mask at t + lead (multiple of 6)")
    args = parser.parse_args()
    cfg = config_from_args(args, lead_hours=args.lead_hours)
    run_processing(cfg)


if __name__ == "__main__":
    main()
