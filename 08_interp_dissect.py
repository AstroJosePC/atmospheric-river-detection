"""Phase 2: channel dissection, channel ablation, and the dense head (H2).

Writes data/interpret/phase2/: dissection.csv, channel_ablation.csv,
head_unit_ablation.csv, head_unit_concepts.csv, head_maps_seed*.npz,
exemplars_primary.npz, summary.json and figures. Needs Phase 0 concepts.
"""

from ar_pipeline.interpret.config import config_from_interp_args, interp_parser


def main():
    args = interp_parser(__doc__.splitlines()[0]).parse_args()
    icfg = config_from_interp_args(args)
    from ar_pipeline.interpret.head import run_phase2
    run_phase2(icfg)


if __name__ == "__main__":
    main()
