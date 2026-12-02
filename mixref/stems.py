"""Stem separation for the analyzer, via the shared `stemsplit` package.

Modes:
  best: BS-RoFormer SW (vocals, keys, guitars, bass, drums, other in one pass), then HT-RoFormer
        splits the drums into kick, snare, toms, hi-hat, cymbals and percussion.   (default)
  fast: Demucs 6-stem, then MDX23C-DrumSep for the drum parts. A quick preview.

Stems keep their true level (no normalisation) and sum back to the song; results are cached on
disk by file hash, so a reference is only ever separated once.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("MIXREF_MODELS", Path.home() / ".cache" / "mixref" / "models"))
MODES = ("fast", "best")
MAIN = ("vocals", "keys", "guitars", "bass", "drums", "other")
PARTS = ("kick", "snare", "toms", "hihat", "cymbals", "percussion")


def separate(path: str, mode: str = "best", progress=None) -> dict[str, np.ndarray]:
    """Return MAIN + PARTS stems -> (2, n) float32 at 44.1 kHz. Drum parts sum to "drums"."""
    from stemsplit import separate_mix

    if mode == "quality":  # old name, kept so saved settings keep working
        mode = "best"
    return separate_mix(path, quality=mode, drum_parts=True, models_dir=MODELS, progress=progress)
