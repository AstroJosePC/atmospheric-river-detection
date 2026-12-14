"""Single source of truth for every pipeline parameter.

All stages read a `PipelineConfig`. Defaults define the multi-season experiment:
13 October-March cool seasons (2010-11 to 2022-23) labeled with ERA5's native
vertically integrated moisture fluxes and split by whole seasons. The 51-day
base-rate-shift comparison experiment is kept in `configs/trackb_51day.json`. Any field can be overridden with a JSON
file passed through `--config` on the command line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import pandas as pd


def _default_splits() -> dict:
    # Whole cool seasons per split; the April-September gaps between seasons
    # (excluded by `months`) act as ~6-month buffers.
    return {
        "train": ["2010-10-01T00:00", "2019-03-31T18:00"],   # 9 seasons
        "val": ["2019-10-01T00:00", "2021-03-31T18:00"],     # 2 seasons
        "test": ["2021-10-01T00:00", "2023-03-31T18:00"],    # 2 seasons, incl. 2022-23
    }


@dataclass
class PipelineConfig:
    # --- Paths -------------------------------------------------------------
    data_dir: str = "data"
    # Read raw ERA5 files from here instead of <data_dir>/raw (lets a variant
    # run, such as configs/filled_jan2023.json, reuse the primary downloads)
    raw_data_dir: str | None = None

    # --- ERA5 request ------------------------------------------------------
    # CDS area convention: [North, West, South, East]
    area: list = field(default_factory=lambda: [60.0, -180.0, 10.0, -110.0])
    start_date: str = "2010-10-01"
    end_date: str = "2023-03-31"
    # Calendar months kept within start_date..end_date (cool season by default)
    months: list = field(default_factory=lambda: [10, 11, 12, 1, 2, 3])
    # "YYYY-MM" months that also get the pressure-level download, used to verify
    # computed against native IVT. Ignored (every month is needed) when
    # ivt_source == "computed".
    pl_months: list = field(default_factory=lambda: ["2023-01"])
    hours: list = field(default_factory=lambda: ["00:00", "06:00", "12:00", "18:00"])
    # Original 6 levels plus the lower-tropospheric levels resolving the low-level jet
    pressure_levels: list = field(default_factory=lambda: [
        1000, 975, 950, 925, 900, 850, 800, 750, 700, 600, 500, 400, 300,
    ])
    pl_variables: list = field(default_factory=lambda: [
        "specific_humidity", "u_component_of_wind", "v_component_of_wind",
    ])
    sl_variables: list = field(default_factory=lambda: [
        "surface_pressure",
        "vertical_integral_of_eastward_water_vapour_flux",
        "vertical_integral_of_northward_water_vapour_flux",
    ])

    # --- Physics -----------------------------------------------------------
    gravity: float = 9.80665
    # Which IVT field feeds labels and the CNN: "computed" (sp-masked quadrature)
    # or "native" (ERA5 vertical integrals)
    ivt_source: str = "native"

    # --- Geometric AR labeling (Rutz et al. 2014; Guan & Waliser 2015) ------
    ivt_threshold: float = 250.0
    min_length_km: float = 2000.0
    min_aspect_ratio: float = 2.0
    min_centroid_lat: float = 20.0
    require_poleward: bool = False
    min_object_pixels: int = 20

    # --- Patches -----------------------------------------------------------
    coarsen_factor: int = 2          # 0.25 deg -> 0.5 deg
    patch_size: int = 64             # 64 x 0.5 deg = 32 deg field of view
    stride: int = 32                 # 50% overlap between neighbouring patches
    pos_coverage: float = 0.25       # patch is AR if >= 25% overlaps M_AR
    naive_coverage: float = 0.10     # the old pixel-fraction labeling rule
    lead_hours: int = 0              # > 0 labels X_t with y_{t+lead}

    # --- Splits ------------------------------------------------------------
    splits: dict = field(default_factory=_default_splits)
    min_buffer_hours: float = 48.0

    # --- Training ----------------------------------------------------------
    seed: int = 42
    device: str = "auto"             # auto | cpu | mps | cuda
    epochs: int = 40
    patience: int = 8
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    threshold_method: str = "youden"  # youden | f1

    # --- Explainability ----------------------------------------------------
    smoothgrad_samples: int = 25
    smoothgrad_noise: float = 0.15
    n_saliency_examples: int = 4
    max_saliency_patches: int = 2000  # random subset of positive test patches

    # ----------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(self.data_dir)

    @property
    def raw_dir(self) -> Path:
        return Path(self.raw_data_dir) if self.raw_data_dir else self.root / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "processed"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def figures_dir(self) -> Path:
        return self.root / "figures"

    @property
    def checkpoint_path(self) -> Path:
        return self.models_dir / "simple_cnn.pth"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.models_dir,
                  self.results_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)

    def month_set(self) -> set:
        return {int(m) for m in self.months}

    def needs_pl(self, year: int, month: int) -> bool:
        """Whether the pressure-level file for this month is required."""
        return self.ivt_source == "computed" or f"{year:04d}-{month:02d}" in self.pl_months

    def split_windows(self) -> dict:
        """Return {name: (start, end)} as pandas Timestamps."""
        return {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in self.splits.items()}

    def validate(self) -> None:
        """Fail early on inconsistent settings."""
        n, w, s, e = self.area
        assert n > s and e > w, f"area must be [N, W, S, E], got {self.area}"
        assert pd.Timestamp(self.end_date) > pd.Timestamp(self.start_date)
        assert self.ivt_source in ("computed", "native"), self.ivt_source
        assert self.months and all(1 <= int(m) <= 12 for m in self.months), self.months
        assert self.ivt_source == "computed" or self.pl_months, \
            "pl_months needs at least one month for the IVT verification"
        for ym in self.pl_months:
            assert pd.Timestamp(ym + "-01").month in self.month_set(), \
                f"pl_month {ym} is outside months {self.months}"
        assert self.threshold_method in ("youden", "f1"), self.threshold_method
        assert self.patch_size % 8 == 0, "SimpleCNN pools 3x by 2: patch_size must be divisible by 8"
        assert self.lead_hours >= 0 and self.lead_hours % 6 == 0, "lead_hours must be a multiple of 6"
        assert set(self.splits) == {"train", "val", "test"}, "splits needs train, val and test"

        windows = sorted(self.split_windows().items(), key=lambda kv: kv[1][0])
        for name, (start, end) in windows:
            assert end >= start, f"split {name} ends before it starts"
            assert start >= pd.Timestamp(self.start_date), f"split {name} starts before start_date"
            assert end <= pd.Timestamp(self.end_date) + pd.Timedelta(hours=23), \
                f"split {name} ends after end_date"
        for (name_a, (_, end_a)), (name_b, (start_b, _)) in zip(windows[:-1], windows[1:]):
            gap_h = (start_b - end_a) / pd.Timedelta(hours=1)
            assert gap_h >= self.min_buffer_hours, (
                f"gap between {name_a} and {name_b} is {gap_h:.0f} h, "
                f"needs >= {self.min_buffer_hours:.0f} h"
            )

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def load_config(path: str | Path | None = None, **overrides) -> PipelineConfig:
    """Build a config from defaults, an optional JSON file, then keyword overrides."""
    values = {}
    if path is not None:
        values.update(json.loads(Path(path).read_text()))
    values.update({k: v for k, v in overrides.items() if v is not None})

    known = {f.name for f in fields(PipelineConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")

    cfg = PipelineConfig(**values)
    cfg.validate()
    return cfg
