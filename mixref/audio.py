"""Audio loading helpers. Everything is decoded by ffmpeg to float32 stereo at a fixed rate."""
from __future__ import annotations

import subprocess

import numpy as np

SR = 44100


def load(path: str, sr: int = SR) -> np.ndarray:
    """Decode any format ffmpeg understands into a (2, n) float32 array at `sr`."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", path,
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T
    if x.shape[1] < sr:
        raise ValueError("Audio is shorter than one second.")
    return np.ascontiguousarray(x)
