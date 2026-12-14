"""Dissection of the trained SimpleCNN (pitch: docs ar-cnn-dissection-pitch, Phases 0-4).

One focused module per concern; the numbered scripts 06-10 at the repository
root are thin command-line entry points:

    06_interp_freeze.py       Phase 0  freeze, reproduce, seeds, concept table, bootstrap
    07_interp_filters.py      Phase 1  first-layer filters and effective IVT thresholds
    08_interp_dissect.py      Phase 2  channel dissection, ablation, dense head
    09_interp_probes.py       Phase 3  linear probes, logit decomposition, TCAV
    10_interp_attribution.py  Phase 4  attribution maps, fidelity checks, grading
"""

from .config import InterpretConfig, load_interpret_config

__all__ = ["InterpretConfig", "load_interpret_config"]
