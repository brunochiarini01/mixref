"""Per-stem comparison against the reference's stems, and masking/clash detection.

Everything here works on separated stems of both tracks: vocals, keys, guitars, bass, drums, other,
plus the drum parts (kick, snare, toms, hihat, cymbals, percussion). Stems that are absent from both
tracks (e.g. no guitars) are skipped.
"""
from __future__ import annotations

import numpy as np

from .analysis import BROAD, FINE_CENTERS, FINE_EDGES, HOP, N_FFT, SEG_SEC, _band_matrix, _db, analyze, stft_frames
from .audio import SR
from .compare import _runs, _sev, fmt_time

LABEL = {"vocals": "vocal", "keys": "keys", "guitars": "guitars", "bass": "bass", "drums": "drums",
         "other": "other instruments", "kick": "kick", "snare": "snare", "toms": "toms", "hihat": "hi-hats",
         "cymbals": "cymbals", "percussion": "percussion"}
PLURAL = {"keys", "guitars", "drums", "other", "toms", "hihat", "cymbals"}
VERB = {s: ("have" if s in PLURAL else "has") for s in LABEL}
_NOISY = {"hihat", "cymbals", "percussion"}
_MAIN = ("vocals", "keys", "guitars", "bass", "drums", "other")
COMPARE = ("vocals", "keys", "guitars", "bass", "drums", "other", "kick", "snare", "toms", "hihat", "cymbals", "percussion")


def _is(s: str) -> str:
    return "are" if s in PLURAL else "is"


# Pairs worth checking, with the frequency region where each clash matters and what to do.
# Clash checks: (intruder, owner, lo, hi, symmetric, advice). The question each one asks is
# "how loud is the intruder relative to the owner in the owner's range, compared with the reference?"
# A plain overlap score fails here: a boosted muddy vocal *dominates* the band, which looks like less
# overlap, so we measure the intruder-to-owner ratio directly. Drum parts give the kick and the
# hi-hats/cymbals their own checks instead of treating the whole kit as one stem.
PAIRS = [
    ("vocals", "bass", 80, 350, False,
     "Try a high-pass on the vocal around {hp} Hz or a low shelf / dynamic cut around {f} Hz, so the bass owns that range."),
    ("vocals", "kick", 60, 250, False,
     "The vocal's low end is sitting on the kick. A high-pass or a gentle dip on the vocal around {f} Hz will clean that up."),
    ("keys", "vocals", 300, 5000, False,
     "Dip the keys 2–3 dB around {f} Hz, ideally with a dynamic EQ keyed from the vocal so they only duck while the vocal is in."),
    ("guitars", "vocals", 300, 5000, False,
     "Dip the guitars 2–3 dB around {f} Hz, ideally with a dynamic EQ keyed from the vocal so they only duck while the vocal is in."),
    ("other", "vocals", 300, 5000, False,
     "Dip the other instruments 2–3 dB around {f} Hz, ideally with a dynamic EQ keyed from the vocal so they only duck while the vocal is in."),
    ("hihat", "vocals", 3000, 12000, False,
     "The hi-hats are stepping on the vocal's presence and air around {f} Hz. Try a small dip on the hats there or a touch more vocal presence."),
    ("cymbals", "vocals", 2000, 10000, False,
     "The cymbals are stepping on the vocal's presence around {f} Hz. Try a small dip on the cymbals or overheads there."),
    ("snare", "vocals", 800, 5000, False,
     "The snare is fighting the vocal around {f} Hz. A small dip on the snare there, or a touch more vocal in that range, will separate them."),
    ("guitars", "keys", 200, 3000, True,
     "Guitars and keys balance around {f} Hz differs from the reference. Pick which one leads that range and carve a little out of the other."),
    ("bass", "kick", 35, 160, True,
     "Kick and bass balance around {f} Hz differs a lot from the reference. Decide which one owns that frequency and carve the other, or sidechain the bass to the kick."),
]


def _seg_band_power(stem: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """(bands, segments) power per 1 s segment."""
    fr = stft_frames(stem)
    p = mat @ (fr["mid"] + fr["side"])
    seg = max(1, int(round(SEG_SEC * SR / HOP)))
    n = int(np.ceil(p.shape[1] / seg))
    return np.stack([p[:, i * seg:(i + 1) * seg].mean(1) for i in range(n)], axis=1)


def band_powers(stems: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-segment band power for the stems the masking checks use."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    mat = _band_matrix(freqs, FINE_EDGES)
    used = {s for p in PAIRS for s in p[:2]}
    return {k: _seg_band_power(v, mat) for k, v in stems.items() if k in used}


def _region(lo: float, hi: float) -> np.ndarray:
    return (FINE_CENTERS >= lo) & (FINE_CENTERS < hi)


def _quiet(bp: dict, stem: str, floor_db: float = 35.0) -> bool:
    """True if the stem is more than `floor_db` below the loudest main stem."""
    loud = max(float(_db(bp[s].sum(0).mean())) for s in bp)
    return float(_db(bp[stem].sum(0).mean())) < loud - floor_db


def _active_segments(bp: dict[str, np.ndarray], stem: str) -> np.ndarray:
    lvl = _db(bp[stem].sum(0))
    return lvl > lvl.max() - 30


def _ratio_db(bp: dict, intruder: str, owner: str) -> np.ndarray:
    """(bands, segments) intruder level minus owner level, in dB."""
    return _db(bp[intruder]) - _db(bp[owner])


def masking(mix_bp: dict, ref_bp: dict) -> list[dict]:
    findings = []
    for intruder, owner, lo, hi, symmetric, advice in PAIRS:
        if not all(s in mix_bp and s in ref_bp for s in (intruder, owner)):
            continue
        # Skip stems that are (nearly) absent: an empty guitar stem is not "masking" anything.
        if any(_quiet(bp, s) for bp in (mix_bp, ref_bp) for s in (intruder, owner)):
            continue
        reg = _region(lo, hi)
        act_m = _active_segments(mix_bp, intruder) & _active_segments(mix_bp, owner)
        act_r = _active_segments(ref_bp, intruder) & _active_segments(ref_bp, owner)
        if act_m.sum() < 3 or act_r.sum() < 3:
            continue
        rm, rr = _ratio_db(mix_bp, intruder, owner), _ratio_db(ref_bp, intruder, owner)
        prof_m = np.median(rm[:, act_m], axis=1)
        prof_r = np.median(rr[:, act_r], axis=1)
        excess = prof_m - prof_r
        score = np.abs(excess) if symmetric else excess
        # Only bands where the pair is actually audible: intruder within 12 dB of the owner, and
        # the band carries real energy in the mix.
        tot = _db(sum(mix_bp.values())[:, act_m].mean(1))
        audible = (np.maximum(prof_m, prof_r) > -12) & (tot > tot.max() - 30)
        score = np.where(reg & audible, score, -np.inf)
        k = int(np.argmax(score))
        if not np.isfinite(score[k]) or score[k] < 3.0:
            continue
        f = float(FINE_CENTERS[k])
        near = reg & (np.abs(np.log2(FINE_CENTERS / f)) <= 0.5)  # half an octave each side
        series = rm[near].mean(0)
        ref_series = rr[near][:, act_r].mean(0)
        if symmetric and excess[k] < 0:
            mask = (series < np.percentile(ref_series, 10) - 2) & act_m
        else:
            mask = (series > np.percentile(ref_series, 90) + 2) & act_m
        runs = sorted(_runs(mask, min_len=2, max_gap=2), key=lambda r: -(r[1] - r[0]))[:4]
        times = [{"start": a, "end": b} for a, b in sorted(runs)]
        if not times and (intruder in _NOISY or owner in _NOISY):
            continue  # no sustained stretch: likely bleed in a cymbal/hat stem, not a real clash
        when = (" Most noticeable at " + ", ".join(f"{fmt_time(t['start'])}–{fmt_time(t['end'])}" for t in times) + ".") if times else ""
        a, b = LABEL[intruder], LABEL[owner]
        if symmetric and excess[k] < 0:
            rel = f"the {b} {_is(owner)} {abs(excess[k]):.1f} dB stronger against the {a} than in the reference"
        else:
            rel = f"the {a} {_is(intruder)} {excess[k]:.1f} dB {'stronger' if excess[k] > 0 else 'weaker'} against the {b} than in the reference"

        def against(v):
            return "level with" if abs(v) < 0.5 else f"{abs(v):.0f} dB {'under' if v < 0 else 'over'}"

        f_hz = int(round(f, -1))
        finding = {
            "category": "masking", "severity": "high" if score[k] >= 6 else "medium", "pair": [intruder, owner],
            "times": times,
            "values": {"freq_hz": f, "mix_ratio_db": float(prof_m[k]), "ref_ratio_db": float(prof_r[k])},
            "text": f"{a.capitalize()} vs {b} around {f_hz} Hz: {rel} "
                    f"(yours sits {against(prof_m[k])} the {b}, the reference {against(prof_r[k])})."
                    f"{when} " + advice.format(f=f_hz, hp=int(round(max(60, f * 0.6), -1))),
            "profile": {"freqs": [round(float(x), 1) for x in FINE_CENTERS[reg]],
                        "mix": [round(float(x), 2) for x in prof_m[reg]],
                        "ref": [round(float(x), 2) for x in prof_r[reg]]},
        }
        if times:
            finding["start"] = times[0]["start"]
        findings.append(finding)
    return findings


def stem_compare(mix_stems: dict, ref_stems: dict, mix_lufs: float, ref_lufs: float) -> dict:
    """Level, tone, width and dynamics of each stem vs the reference's matching stem."""
    out, findings = {}, []
    from .analysis import _db as db
    for s in COMPARE:
        if s not in mix_stems or s not in ref_stems:
            continue
        lm = float(db(np.mean(mix_stems[s] ** 2) + 1e-20))
        lr = float(db(np.mean(ref_stems[s] ** 2) + 1e-20))
        whole_m = float(db(np.mean(sum(mix_stems[k] for k in _MAIN if k in mix_stems) ** 2)))
        whole_r = float(db(np.mean(sum(ref_stems[k] for k in _MAIN if k in ref_stems) ** 2)))
        if lm - whole_m < -40 and lr - whole_r < -40:
            continue  # not in either track
        if lm - whole_m < -40 or lr - whole_r < -40:
            if s not in _MAIN:
                continue
            which = "your mix" if lm - whole_m < -40 else "the reference"
            findings.append({
                "category": "stem_level", "severity": "info", "stem": s, "values": {"delta_db": lm - whole_m - (lr - whole_r)},
                "text": f"There {'are' if s in PLURAL else 'is'} almost no {LABEL[s]} in {which}, so they can't be compared.",
            })
            continue
        m = analyze(mix_stems[s], s)  # shape relative to the stem's own loudness
        r = analyze(ref_stems[s], s)
        lvl_m, lvl_r = m.lufs - mix_lufs, r.lufs - ref_lufs
        if s == "drums":
            kit = (m.lufs, r.lufs)
        # Drum parts: judge their balance inside the kit, so a quiet drum bus isn't reported six times.
        in_kit = s not in _MAIN and "drums" in out
        if in_kit:
            lvl_m, lvl_r = m.lufs - kit[0], r.lufs - kit[1]
        offset = float(np.median(m.broad_mean - r.broad_mean))
        bands = []
        for i, (key, label, lo, hi) in enumerate(BROAD):
            d = float(m.broad_mean[i] - r.broad_mean[i]) - offset
            # only talk about bands where this stem actually has energy
            relevant = r.broad_mean[i] > r.broad_mean.max() - 25 or m.broad_mean[i] > m.broad_mean.max() - 25
            bands.append({"key": key, "label": label, "delta_db": round(d, 2), "relevant": bool(relevant)})
        out[s] = {
            "mix": m.to_json(), "ref": r.to_json(),
            "level_in_mix_db": round(lvl_m, 2), "ref_level_in_mix_db": round(lvl_r, 2),
            "level_relative_to": "drums" if in_kit else "mix",
            "bands": bands,
            "curve_delta": [round(float(v), 2) for v in (m.curve - r.curve - offset)],
        }
        name = LABEL[s]
        dl = lvl_m - lvl_r
        # Drum parts are noisier separations: wider level thresholds, and tone/width/dynamics only for
        # parts loud enough in the kit (within 20 dB of it in both tracks) for the split to be trustworthy.
        sev = _sev(dl, 6.0, 10.0) if s in _NOISY else _sev(dl, 3.0, 6.0) if in_kit else _sev(dl, 1.5, 3.0)
        # Hi-hats, cymbals and percussion pick up vocal sibilance and other bleed, so their tone and
        # width differences are mostly separation noise: only kick, snare and toms get those findings.
        detail = not in_kit or (s in ("kick", "snare", "toms") and lvl_m > -20 and lvl_r > -20)
        if sev:
            findings.append({
                "category": "stem_level", "severity": sev, "stem": s,
                "values": {"delta_db": dl},
                "text": f"The {name} {'sit' if s in PLURAL else 'sits'} {abs(dl):.1f} dB {'louder' if dl > 0 else 'quieter'} in your mix than in the "
                        + ("reference, relative to the rest of the drum kit." if in_kit else "reference (relative to the whole mix)."),
            })
        for b in bands:
            if not b["relevant"] or not detail:
                continue
            sev = _sev(b["delta_db"], 2.5, 5.0)
            if sev:
                lo, hi = next((lo, hi) for k, _, lo, hi in BROAD if k == b["key"])
                findings.append({
                    "category": "stem_tone", "severity": sev, "stem": s, "band": b["key"],
                    "values": {"delta_db": b["delta_db"]},
                    "text": f"Your {name} {VERB[s]} {abs(b['delta_db']):.1f} dB {'more' if b['delta_db'] > 0 else 'less'} "
                            f"{b['label']} ({lo}–{hi} Hz) than the reference's {name}, relative to its overall tone.",
                })
        dp = m.plr - r.plr
        sev = _sev(dp, 2.5, 5.0) if detail else None
        if sev:
            findings.append({
                "category": "stem_dynamics", "severity": sev, "stem": s,
                "values": {"mix_plr": m.plr, "ref_plr": r.plr},
                "text": f"Your {name} {VERB[s]} {abs(dp):.1f} dB {'more' if dp > 0 else 'less'} peak-to-loudness range than the "
                        f"reference's ({m.plr:.1f} vs {r.plr:.1f} dB), so {'they are' if s in PLURAL else 'it is'} "
                        f"{'less' if dp > 0 else 'more'} compressed.",
            })
        dw = float(np.average(m.broad_width - r.broad_width, weights=np.maximum(0, r.broad_mean - r.broad_mean.max() + 30) + 1e-3))
        sev = _sev(dw, 4.0, 8.0) if detail else None
        if sev:
            findings.append({
                "category": "stem_width", "severity": sev, "stem": s,
                "values": {"delta_db": dw},
                "text": f"Your {name} {_is(s)} {'wider' if dw > 0 else 'narrower'} than the reference's "
                        f"(side-to-mid {dw:+.1f} dB).",
            })
    return {"stems": out, "findings": findings}
