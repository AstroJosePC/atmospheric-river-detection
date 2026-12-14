"""Shared argparse helpers for the numbered entry-point scripts."""

from __future__ import annotations

import argparse

from .config import PipelineConfig, load_config


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None,
                        help="JSON file overriding PipelineConfig fields")
    parser.add_argument("--data-dir", default=None,
                        help="Override the data directory (default: data)")
    return parser


def config_from_args(args: argparse.Namespace, **overrides) -> PipelineConfig:
    cfg = load_config(args.config, data_dir=args.data_dir, **overrides)
    cfg.ensure_dirs()
    return cfg
