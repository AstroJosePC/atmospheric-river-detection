"""Stage 04: SmoothGrad / Input x Gradient saliency, SCR, and model randomization check.

Writes data/results/saliency_metrics.json, data/results/saliency_scr.npz,
data/figures/fig_saliency_examples.png and data/figures/fig_saliency_scr.png.
"""

from ar_pipeline.cli import base_parser, config_from_args
from ar_pipeline.saliency import run_explain


def main():
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="auto | cpu | mps | cuda")
    parser.add_argument("--samples", type=int, default=None, help="SmoothGrad noise samples")
    args = parser.parse_args()
    cfg = config_from_args(args, device=args.device, smoothgrad_samples=args.samples)
    run_explain(cfg)


if __name__ == "__main__":
    main()
