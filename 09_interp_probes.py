"""Phase 3: linear probes with random-network controls, logit decomposition, TCAV (H3, H8).

Writes data/interpret/phase3/: probe_matrix.csv, tcav.csv, summary.json and
figures. Needs the Phase 0 concept table.
"""

from ar_pipeline.interpret.config import config_from_interp_args, interp_parser


def main():
    args = interp_parser(__doc__.splitlines()[0]).parse_args()
    icfg = config_from_interp_args(args)
    from ar_pipeline.interpret.probes import run_probes
    run_probes(icfg)


if __name__ == "__main__":
    main()
