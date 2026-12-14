"""Phase 1: read the first convolutional layer exactly (effective IVT thresholds, H1).

Writes data/interpret/phase1/: filters.csv, summary.json, fig_filters.png,
fig_ivt_star_hist.png, fig_filter_drives.png and (when the processed train/val
splits exist) fig_logistic_boundary.png. Needs only checkpoints otherwise.
"""

from ar_pipeline.interpret.config import config_from_interp_args, interp_parser


def main():
    args = interp_parser(__doc__.splitlines()[0]).parse_args()
    icfg = config_from_interp_args(args)
    from ar_pipeline.interpret.filters import run_filters
    run_filters(icfg)


if __name__ == "__main__":
    main()
