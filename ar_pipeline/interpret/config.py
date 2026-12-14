"""Settings for the dissection phases, including the pre-registered criteria.

`InterpretConfig` wraps a `PipelineConfig` (the trained experiment) and adds the
interpretability settings. Decision thresholds for the hypotheses and the
attribution fidelity checks live here so they are fixed before any phase runs.

Variants: "primary" analyses the frozen processed data (1,412-step test set in
the 13-winter run); "filled" reads the processed data of `filled_config`
(January 2023 refilled) and writes to data/interpret_filled/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from ..config import PipelineConfig, load_config


@dataclass
class InterpretConfig:
    # --- Which experiment ----------------------------------------------------
    pipeline_config: str | None = None        # PipelineConfig JSON (None = defaults)
    pipeline_overrides: dict = field(default_factory=dict)
    variant: str = "primary"                  # primary | filled
    filled_config: str = "configs/filled_jan2023.json"
    seeds: list = field(default_factory=lambda: [42, 43, 44, 45, 46])
    primary_seed: int = 42                    # the frozen checkpoint of the article
    seed_epochs: int | None = None            # None = PipelineConfig.epochs
    device: str = "auto"                      # forward passes; gradients are device-checked
    batch_size: int = 512
    min_seeds_agree: int = 4                  # a claim must hold in >= this many seeds

    # --- Phase 0: bootstrap and gate -----------------------------------------
    n_boot: int = 2000
    block: str = "1D"                         # resample whole days of map times
    block_sensitivity: str = "5D"
    ci_level: float = 0.95
    gate_auc_range: float = 0.02              # seed AUC range above this -> ensemble unit

    # --- Concept table ---------------------------------------------------------
    flank_band_deg: list = field(default_factory=lambda: [2.0, 4.0])
    boundary_band_deg: float = 1.0
    core_ivt: float = 750.0
    truncated_frac: float = 0.5               # parent object < 50% inside -> truncated

    # --- Phase 1 ---------------------------------------------------------------
    level_index_level: float = 0.5            # |sum w| / sum |w| at or above -> "level"
    level_index_mixed: float = 0.2            # between mixed and level -> "mixed"
    h1_support_band: list = field(default_factory=lambda: [200.0, 312.5])
    h1_falsify_band: list = field(default_factory=lambda: [150.0, 400.0])

    # --- Phase 2 ---------------------------------------------------------------
    dissect_quantile: float = 0.995
    dissect_n_quantile_patches: int = 5000
    dissect_positions_per_patch: int = 256
    iou_floor: float = 0.04
    iou_floor_strict: float = 0.10
    n_exemplars: int = 9
    actmax_steps: int = 256
    actmax_lr: float = 0.05
    n_random_nets: int = 3

    # --- Phase 3 ---------------------------------------------------------------
    probe_alphas: list = field(default_factory=lambda: [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    probe_max_train_patches: int | None = None
    tcav_n_concept: int = 300
    tcav_n_random: int = 30
    tcav_n_targets: int = 500
    h8_acc_margin: float = 0.10
    h8_delta_r2: float = 0.01

    # --- Phase 4 ---------------------------------------------------------------
    attribution_methods: list = field(default_factory=lambda: [
        "occlusion", "ig_climatology", "ig_low_ivt", "lrp", "gradcam", "smoothgrad",
        "input_x_gradient"])
    ig_steps: int = 32
    ig_low_ivt: float = 50.0
    occlusion_window: int = 8                 # pixels (4 deg at 0.5 deg)
    occlusion_stride: int = 4
    smoothgrad_samples: int = 25
    smoothgrad_noise: float = 0.15
    n_fidelity_patches: int = 500
    deletion_steps: int = 20
    fid_random_spearman_max: float = 0.5
    fid_cross_seed_min: float = 0.5
    n_crp_patches: int = 500
    n_random_channels: int = 5
    max_grading_patches: int | None = None    # None = every test patch

    # ------------------------------------------------------------------------
    def pipeline(self) -> PipelineConfig:
        """The trained experiment (checkpoint, train/val data, seeds)."""
        cfg = load_config(self.pipeline_config, **self.pipeline_overrides)
        cfg.ensure_dirs()
        return cfg

    def data_pipeline(self) -> PipelineConfig:
        """Where the analysed processed data comes from (differs for "filled")."""
        if self.variant == "primary":
            return self.pipeline()
        cfg = load_config(self.filled_config)
        return cfg

    @property
    def processed_dir(self) -> Path:
        return self.data_pipeline().processed_dir

    @property
    def out_root(self) -> Path:
        name = "interpret" if self.variant == "primary" else "interpret_filled"
        return self.pipeline().root / name

    @property
    def seeds_dir(self) -> Path:
        d = self.pipeline().root / "interpret" / "seeds"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def cache_dir(self) -> Path:
        d = self.out_root / "cache"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def phase_dir(self, n: int) -> Path:
        d = self.out_root / f"phase{n}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def checkpoint(self, seed: int) -> Path:
        if int(seed) == int(self.primary_seed):
            return self.pipeline().checkpoint_path
        return self.seeds_dir / f"seed_{int(seed)}.pth"

    def available_seeds(self) -> list:
        have = [s for s in self.seeds if self.checkpoint(s).exists()]
        missing = sorted(set(self.seeds) - set(have))
        if missing:
            print(f"NOTE: no checkpoint yet for seeds {missing} (run 06_interp_freeze.py --steps seeds)")
        if int(self.primary_seed) not in have:
            raise FileNotFoundError(f"Frozen checkpoint {self.checkpoint(self.primary_seed)} not found")
        return have

    def validate(self) -> None:
        assert self.variant in ("primary", "filled"), self.variant
        assert int(self.primary_seed) in [int(s) for s in self.seeds], "primary_seed must be in seeds"
        assert 0 < self.dissect_quantile < 1
        assert self.min_seeds_agree >= 1
        assert self.flank_band_deg[0] < self.flank_band_deg[1]
        unknown = set(self.attribution_methods) - set(ATTRIBUTION_METHODS)
        assert not unknown, f"unknown attribution methods {unknown}"

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))


ATTRIBUTION_METHODS = ("occlusion", "ig_climatology", "ig_low_ivt", "lrp", "gradcam",
                       "smoothgrad", "input_x_gradient", "gradient")


def load_interpret_config(path: str | Path | None = None, **overrides) -> InterpretConfig:
    """Defaults, then an optional JSON file, then keyword overrides (None ignored)."""
    values = {}
    if path is not None:
        values.update(json.loads(Path(path).read_text()))
    values.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(InterpretConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown interpret config keys: {sorted(unknown)}")
    icfg = InterpretConfig(**values)
    icfg.validate()
    return icfg


def interp_parser(description: str):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/interpret_13winter.json",
                        help="InterpretConfig JSON (default configs/interpret_13winter.json)")
    parser.add_argument("--variant", choices=("primary", "filled"), default=None)
    parser.add_argument("--device", default=None, help="auto | cpu | mps | cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="restrict to these seeds (default: config seeds)")
    return parser


def config_from_interp_args(args) -> InterpretConfig:
    path = args.config if args.config and Path(args.config).exists() else None
    if args.config and path is None:
        print(f"NOTE: {args.config} not found; using InterpretConfig defaults")
    return load_interpret_config(path, variant=args.variant, device=args.device, seeds=args.seeds)
