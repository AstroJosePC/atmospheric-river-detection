"""Block bootstrap over map times.

The six overlapping patches of one map time (and consecutive 6-hourly maps of
one long-lived AR) are not independent, so intervals resample whole blocks of
time, by default calendar days, never individual patches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def block_ids(times: np.ndarray, block: str = "1D") -> np.ndarray:
    """Integer block id per row: times floored to `block` (e.g. "1D", "5D")."""
    t = pd.DatetimeIndex(times)
    if block.endswith("D") and block[:-1].isdigit():
        days = int(block[:-1])
        day = (t.normalize() - pd.Timestamp("1970-01-01")).days.values
        return np.asarray(day // days)
    return pd.factorize(t.floor(block))[0]


def block_bootstrap(times: np.ndarray, stat_fn, n_boot: int = 2000, block: str = "1D",
                    seed: int = 0, ci_level: float = 0.95) -> dict:
    """Percentile intervals for every statistic stat_fn(idx) returns.

    stat_fn(idx) -> {name: float}; idx indexes the rows of `times`. Returns
    {name: {"est", "lo", "hi", "se", "n_blocks"}} with est = stat_fn(all rows).
    Paired comparisons come for free: compute differences inside stat_fn.
    """
    ids = block_ids(times, block)
    order = np.argsort(ids, kind="stable")
    uniq, starts = np.unique(ids[order], return_index=True)
    groups = np.split(order, starts[1:])
    rng = np.random.default_rng(seed)
    est = stat_fn(np.arange(len(times)))
    draws = {k: np.empty(n_boot) for k in est}
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        vals = stat_fn(idx)
        for k in est:
            draws[k][b] = vals[k]
    a = (1.0 - ci_level) / 2.0
    out = {}
    for k, v in est.items():
        d = draws[k][np.isfinite(draws[k])]
        out[k] = {"est": float(v), "lo": float(np.quantile(d, a)) if len(d) else float("nan"),
                  "hi": float(np.quantile(d, 1 - a)) if len(d) else float("nan"),
                  "se": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
                  "n_blocks": int(len(groups))}
    return out


def self_check() -> None:
    times = pd.date_range("2022-01-01", periods=400, freq="6h").values
    const = block_bootstrap(times, lambda idx: {"c": 3.0}, n_boot=50)
    assert const["c"]["lo"] == const["c"]["hi"] == 3.0, "constant statistic must have zero width"
    x = np.random.default_rng(1).normal(size=len(times))
    m = block_bootstrap(times, lambda idx: {"mean": x[idx].mean()}, n_boot=300)["mean"]
    assert m["lo"] < x.mean() < m["hi"] and m["n_blocks"] == 100, m
    assert len(np.unique(block_ids(times, "5D"))) == 21
