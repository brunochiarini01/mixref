"""Single-track analysis: loudness, spectrum, band dynamics, stereo width, all over time.

Every spectral value is stored relative to the track's integrated loudness, so two tracks
mastered to different levels can be compared directly (loudness-matched comparison).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly, stft

from .audio import SR

N_FFT = 8192
HOP = 2048
SEG_SEC = 1.0  # resolution of the timeline used for timestamped notes

# Fine grid for the curve: 1/6-octave bands from 20 Hz to 20 kHz.
FINE_EDGES = 20.0 * 2.0 ** (np.arange(0, 60.0 + 1) / 6.0)
FINE_EDGES = FINE_EDGES[FINE_EDGES <= 20500]
FINE_CENTERS = np.sqrt(FINE_EDGES[:-1] * FINE_EDGES[1:])

# Broad bands, named the way engineers talk about them.
BROAD = [
    ("sub", "sub", 20, 60),
    ("low", "bass", 60, 150),
    ("lowmid", "low mids", 150, 400),
    ("mid", "mids", 400, 1500),
    ("highmid", "upper mids", 1500, 5000),
    ("presence", "presence", 5000, 10000),
    ("air", "air", 10000, 20000),
]


def _db(p: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, floor))


def _band_matrix(freqs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(n_bands, n_bins) matrix that sums STFT bin power into bands."""
    m = np.zeros((len(edges) - 1, len(freqs)), dtype=np.float32)
    for i in range(len(edges) - 1):
        sel = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not sel.any():  # very narrow low bands: take nearest bin
            sel = np.zeros_like(freqs, dtype=bool)
            sel[np.argmin(np.abs(freqs - np.sqrt(edges[i] * edges[i + 1])))] = True
        m[i, sel] = 1.0
    return m


@dataclass
class TrackAnalysis:
    name: str
    duration: float
    lufs: float
    true_peak_db: float
    lra: float
    plr: float
    short_term_lufs: list = field(default_factory=list)  # 1 value / second (3 s window)
    # Fine curve (1/6 octave), dB relative to integrated loudness
    curve: np.ndarray = None
    curve_p10: np.ndarray = None
    curve_p90: np.ndarray = None
    side_ratio_db: np.ndarray = None  # side energy minus mid energy per fine band
    # Broad bands over time, dB rel. loudness: (n_broad, n_segments)
    broad_timeline: np.ndarray = None
    broad_mean: np.ndarray = None
    broad_p10: np.ndarray = None
    broad_p90: np.ndarray = None
    broad_dynamics: np.ndarray = None  # p95 - p50 of frame levels per broad band
    broad_width: np.ndarray = None  # side/mid dB per broad band
    active: np.ndarray = None  # bool per segment: is the track actually playing

    def to_json(self) -> dict:
        f = lambda a: [round(float(v), 2) for v in a]  # noqa: E731
        return {
            "name": self.name,
            "duration": round(self.duration, 2),
            "lufs": round(self.lufs, 2),
            "true_peak_db": round(self.true_peak_db, 2),
            "lra": round(self.lra, 2),
            "plr": round(self.plr, 2),
            "short_term_lufs": f(self.short_term_lufs),
            "active": [bool(v) for v in self.active],
            "curve": f(self.curve),
            "curve_p10": f(self.curve_p10),
            "curve_p90": f(self.curve_p90),
            "side_ratio_db": f(self.side_ratio_db),
            "broad": [
                {
                    "key": k, "label": lab, "lo": lo, "hi": hi,
                    "mean": round(float(self.broad_mean[i]), 2),
                    "p10": round(float(self.broad_p10[i]), 2),
                    "p90": round(float(self.broad_p90[i]), 2),
                    "dynamics": round(float(self.broad_dynamics[i]), 2),
                    "width": round(float(self.broad_width[i]), 2),
                    "timeline": f(self.broad_timeline[i]),
                }
                for i, (k, lab, lo, hi) in enumerate(BROAD)
            ],
        }


def true_peak_db(x: np.ndarray) -> float:
    up = resample_poly(x, 4, 1, axis=1)
    return float(_db(np.max(np.abs(up)) ** 2))


def short_term_lufs(x: np.ndarray, meter: pyln.Meter) -> np.ndarray:
    """3 s windows every second, like a loudness meter's short-term readout."""
    win, hop = int(3 * SR), int(SR)
    n = x.shape[1]
    out = []
    for start in range(0, max(1, n - win + 1), hop):
        seg = x[:, start:start + win].T
        with np.errstate(divide="ignore"):
            v = meter.integrated_loudness(seg)
        out.append(v if np.isfinite(v) else -70.0)
    # pad so the timeline is one value per second of audio
    total = int(np.ceil(n / SR))
    out = out + [out[-1]] * (total - len(out))
    return np.array(out[:total])


def analyze(x: np.ndarray, name: str = "track", frames: dict | None = None,
            norm_lufs: float | None = None) -> TrackAnalysis:
    """Analyze a (2, n) float array.

    `norm_lufs` overrides the loudness that spectra are expressed relative to. For stems we
    pass the full mix's loudness, so a stem's curve shows how loud it sits *in the mix*.
    """
    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(x.T)
    if not np.isfinite(lufs):
        lufs = -70.0
    st = short_term_lufs(x, meter)
    gated = st[st > max(-70.0, lufs - 20.0)]
    lra = float(np.percentile(gated, 95) - np.percentile(gated, 10)) if len(gated) > 2 else 0.0
    tp = true_peak_db(x)

    fr = frames or stft_frames(x)
    freqs, pm, ps = fr["freqs"], fr["mid"], fr["side"]
    fine = _band_matrix(freqs, FINE_EDGES)
    broad_edges = [(lo, hi) for _, _, lo, hi in BROAD]
    broad = np.stack([
        ((freqs >= lo) & (freqs < hi)).astype(np.float32) for lo, hi in broad_edges
    ])

    total = pm + ps
    fine_t = fine @ total  # (bands, frames)
    broad_t = broad @ total
    # Frames where the track is basically silent would drag every statistic down.
    frame_energy = _db(total.sum(0))
    active_frames = frame_energy > (np.max(frame_energy) - 50.0)
    if active_frames.sum() < 4:
        active_frames[:] = True

    norm = lufs if norm_lufs is None else norm_lufs  # spectra relative to this loudness
    fine_db = _db(fine_t[:, active_frames]) - norm
    curve = _db(fine_t[:, active_frames].mean(1)) - norm
    side_ratio = _db((fine @ ps)[:, active_frames].mean(1)) - _db((fine @ pm)[:, active_frames].mean(1))

    broad_db_frames = _db(broad_t[:, active_frames]) - norm
    broad_mean = _db(broad_t[:, active_frames].mean(1)) - norm
    # p95 - p50: how far the loud moments rise above the typical level. Using the median
    # rather than a low percentile keeps arrangement gaps (a vocal that drops out) from
    # dominating.
    broad_dyn = np.percentile(broad_db_frames, 95, axis=1) - np.percentile(broad_db_frames, 50, axis=1)
    broad_width = _db((broad @ ps)[:, active_frames].mean(1)) - _db((broad @ pm)[:, active_frames].mean(1))

    # Timeline: average frames into 1 s segments.
    seg_frames = max(1, int(round(SEG_SEC * SR / HOP)))
    n_seg = int(np.ceil(broad_t.shape[1] / seg_frames))
    timeline = np.zeros((len(BROAD), n_seg))
    seg_active = np.zeros(n_seg, dtype=bool)
    for s in range(n_seg):
        sl = slice(s * seg_frames, (s + 1) * seg_frames)
        # Normalise each second by its own short-term loudness (3 s window centred on it),
        # so a quiet intro or breakdown is judged on its tonal shape, not on being quiet.
        st_here = st[min(max(s - 1, 0), len(st) - 1)]
        timeline[:, s] = _db(broad_t[:, sl].mean(1)) - st_here
        # Only compare sections that are near full level; sparse intros/outros and
        # breakdowns are arrangement choices, not mix problems.
        seg_active[s] = active_frames[sl].mean() > 0.5 and st_here > lufs - 6.0
    act_tl = timeline[:, seg_active] if seg_active.sum() > 2 else timeline

    return TrackAnalysis(
        name=name,
        duration=x.shape[1] / SR,
        lufs=float(lufs),
        true_peak_db=tp,
        lra=lra,
        plr=tp - float(lufs),
        short_term_lufs=st.tolist(),
        curve=curve,
        curve_p10=np.percentile(fine_db, 10, axis=1),
        curve_p90=np.percentile(fine_db, 90, axis=1),
        side_ratio_db=side_ratio,
        broad_timeline=timeline,
        broad_mean=broad_mean,
        broad_p10=np.percentile(act_tl, 10, axis=1),
        broad_p90=np.percentile(act_tl, 90, axis=1),
        broad_dynamics=broad_dyn,
        broad_width=broad_width,
        active=seg_active,
    )


def stft_frames(x: np.ndarray) -> dict:
    """Mid/side power spectrograms, shape (bins, frames)."""
    mid = 0.5 * (x[0] + x[1])
    side = 0.5 * (x[0] - x[1])
    f, _, zm = stft(mid, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann", boundary=None)
    _, _, zs = stft(side, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann", boundary=None)
    # scipy scales by window sum; undo so energies are comparable across signals
    scale = (np.hanning(N_FFT).sum()) ** 2
    return {"freqs": f, "mid": (np.abs(zm) ** 2 * scale).astype(np.float32),
            "side": (np.abs(zs) ** 2 * scale).astype(np.float32)}
