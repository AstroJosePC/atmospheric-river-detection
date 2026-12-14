"""Atmospheric river detection pipeline.

The package holds the reusable pieces (data access, physics, labeling, models,
verification, explainability, plotting); the numbered scripts at the repository
root are thin command-line entry points that call one stage each.
"""

from .config import PipelineConfig, load_config

__all__ = ["PipelineConfig", "load_config"]
