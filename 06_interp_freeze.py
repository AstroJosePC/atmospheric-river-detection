"""Phase 0: freeze and reproduce the 13-winter reference, train extra seeds, build
the concept table, and score the seed ensemble with block-bootstrap intervals.

Writes data/interpret/phase0/ (manifest, architecture, reproduced table, concept
table, seed predictions, five-seed scores, gate) and data/interpret/seeds/.

Run order on the full data (see README, "Dissection"):
    python 06_interp_freeze.py --steps freeze            # BEFORE refilling 2023-01
    python 06_interp_freeze.py --steps seeds,concepts,scores
    python 01_fetch_data.py --only-months 2023-01 --overwrite
    python 02_process_physics.py --config configs/filled_jan2023.json
    python 06_interp_freeze.py --steps filled
"""

from ar_pipeline.interpret.config import config_from_interp_args, interp_parser

STEPS = ("freeze", "seeds", "concepts", "scores", "filled")


def main():
    parser = interp_parser(__doc__.splitlines()[0])
    parser.add_argument("--steps", default="freeze,seeds,concepts,scores",
                        help=f"comma-separated subset of {','.join(STEPS)}")
    parser.add_argument("--overwrite-seeds", action="store_true", help="retrain existing seed checkpoints")
    args = parser.parse_args()
    icfg = config_from_interp_args(args)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(STEPS)
    assert not unknown, f"unknown steps {unknown}; choose from {STEPS}"

    from ar_pipeline.interpret import bootstrap, concepts, freeze
    from ar_pipeline import labeling
    bootstrap.self_check()
    labeling.self_check(icfg.pipeline())
    if "freeze" in steps:
        freeze.run_freeze(icfg)
    if "seeds" in steps:
        freeze.train_seeds(icfg, overwrite=args.overwrite_seeds)
    if "concepts" in steps:
        concepts.build_concepts(icfg)
    if "scores" in steps:
        freeze.run_scores(icfg)
    if "filled" in steps:
        freeze.run_filled_check(icfg)


if __name__ == "__main__":
    main()
