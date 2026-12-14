"""Stage 05: verification, physics and labeling figures into data/figures/.

ROC and reliability diagrams for all four models (read from the saved test
predictions), training history, IVT quadrature check, naive vs geometric label
maps, IVT object geometry, patch gallery and class-separation histograms.
"""

from ar_pipeline.cli import base_parser, config_from_args
from ar_pipeline.plotting import run_plots


def main():
    parser = base_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    run_plots(config_from_args(args))


if __name__ == "__main__":
    main()
