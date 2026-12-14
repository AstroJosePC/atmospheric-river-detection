"""Phase 4: attribution maps with fidelity checks first, graded against the label rule (H4).

Writes data/interpret/phase4/: report_card.md, fidelity_report_card.csv,
relevance_budget.parquet, relevance_by_*.csv, storm_relative_composites.npz,
summary.json and figures. Needs Phase 0 (concepts, seed predictions); uses the
Phase 2 dissection for CRP channels and the Phase 3 TCAV result for H4.
"""

from ar_pipeline.interpret.config import config_from_interp_args, interp_parser


def main():
    args = interp_parser(__doc__.splitlines()[0]).parse_args()
    icfg = config_from_interp_args(args)
    from ar_pipeline.interpret import attribution
    from ar_pipeline.interpret.grading import run_attribution
    attribution.self_check()
    run_attribution(icfg)


if __name__ == "__main__":
    main()
