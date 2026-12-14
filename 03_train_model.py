"""Stage 03: train SimpleCNN and evaluate it against three baselines on the test split.

Writes data/models/simple_cnn.pth and, in data/results/, metrics.json,
metrics_table.md and test_predictions.npz (used by 05_generate_plots.py).
"""

from ar_pipeline.cli import base_parser, config_from_args
from ar_pipeline.train import run_training


def main():
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto | cpu | mps | cuda")
    parser.add_argument("--threshold-method", default=None, choices=["youden", "f1"])
    args = parser.parse_args()
    cfg = config_from_args(args, epochs=args.epochs, device=args.device,
                           threshold_method=args.threshold_method)
    run_training(cfg)


if __name__ == "__main__":
    main()
