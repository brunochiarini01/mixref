"""Compare a mix analysis against a reference analysis and produce structured findings.

Findings are plain data (category, severity, band, time ranges, numbers, a template
sentence). The assistant layer can later rewrite them into friendlier mix notes.
"""
from __future__ import annotations

import numpy as np

from .analysis import BROAD, FINE_CENTERS, TrackAnalysis


def fmt_time(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def _runs(mask: np.ndarray, min_len: int, max_gap: int = 1) -> list[tuple[int, int]]:
    """Contiguous True runs (start, end_exclusive), bridging gaps of up to `max_gap`."""
    runs, start, gap = [], None, 0
    for i, v in enumerate(mask):
        if v:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                end = i - gap + 1
                if end - start >= min_len:
                    runs.append((start, end))
                start, gap = None, 0
    if start is not None:
        end = len(mask) - gap
        if end - start >= min_len:
            runs.append((start, end))
    return runs


def _sev(delta: float, moderate: float, strong: float) -> str | None:
    a = abs(delta)
    if a >= strong:
        return "high"
    if a >= moderate:
        return "medium"
    return None


def compare(mix: TrackAnalysis, ref: TrackAnalysis) -> dict:
    findings: list[dict] = []

    # --- Loudness and dynamics -------------------------------------------------------
    d_lufs = mix.lufs - ref.lufs
    if abs(d_lufs) >= 1.0:
        findings.append({
            "category": "loudness", "severity": "info" if abs(d_lufs) < 3 else "medium",
            "values": {"mix_lufs": mix.lufs, "ref_lufs": ref.lufs},
            "text": f"Your mix is {abs(d_lufs):.1f} LU {'louder' if d_lufs > 0 else 'quieter'} than the reference "
                    f"({mix.lufs:.1f} vs {ref.lufs:.1f} LUFS). Everything below is loudness-matched, so this "
                    f"only matters for the final master.",
        })
    if mix.true_peak_db > -1.0:
        findings.append({
            "category": "loudness", "severity": "medium",
            "values": {"true_peak_db": mix.true_peak_db},
            "text": f"True peak reaches {mix.true_peak_db:.1f} dBTP. Streaming encoders can clip above about -1 dBTP.",
        })
    d_plr = mix.plr - ref.plr
    sev = _sev(d_plr, 2.0, 4.0)
    if sev:
        more = d_plr > 0
        findings.append({
            "category": "dynamics", "severity": sev,
            "values": {"mix_plr": mix.plr, "ref_plr": ref.plr},
            "text": f"Your mix has {abs(d_plr):.1f} dB {'more' if more else 'less'} peak-to-loudness range than the "
                    f"reference ({mix.plr:.1f} vs {ref.plr:.1f} dB). It is "
                    f"{'less' if more else 'more'} compressed/limited overall.",
        })
    d_lra = mix.lra - ref.lra
    sev = _sev(d_lra, 2.0, 4.0)
    if sev:
        findings.append({
            "category": "dynamics", "severity": sev,
            "values": {"mix_lra": mix.lra, "ref_lra": ref.lra},
            "text": f"Loudness range is {mix.lra:.1f} LU vs {ref.lra:.1f} LU on the reference: sections in your mix "
                    f"{'jump around more' if d_lra > 0 else 'are flatter'} in level.",
        })

    # --- Tonal balance per broad band ------------------------------------------------
    # Loudness normalisation alone leaves an overall offset when one region dominates
    # (e.g. a huge low end pushes every other band down). Remove the median band offset
    # so the findings describe the *shape* difference: "low end too loud", not "everything
    # else too quiet".
    offset = float(np.median(mix.broad_mean - ref.broad_mean))
    band_rows = []
    for i, (key, label, lo, hi) in enumerate(BROAD):
        d = float(mix.broad_mean[i] - ref.broad_mean[i]) - offset
        band_rows.append({"key": key, "label": label, "lo": lo, "hi": hi, "delta_db": round(d, 2),
                          "dyn_delta_db": round(float(mix.broad_dynamics[i] - ref.broad_dynamics[i]), 2),
                          "width_delta_db": round(float(mix.broad_width[i] - ref.broad_width[i]), 2)})
        sev = _sev(d, 1.5, 3.5)
        if sev:
            findings.append({
                "category": "tonal", "severity": sev, "band": key,
                "values": {"delta_db": d, "lo": lo, "hi": hi},
                "text": f"The {label} range ({lo}–{hi} Hz) sits {abs(d):.1f} dB "
                        f"{'above' if d > 0 else 'below'} the reference on average.",
            })
        dd = band_rows[-1]["dyn_delta_db"]
        sev = _sev(dd, 4.0, 8.0)
        if sev:
            findings.append({
                "category": "band_dynamics", "severity": sev, "band": key,
                "values": {"delta_db": dd},
                "text": f"The {label} range moves {abs(dd):.1f} dB {'more' if dd > 0 else 'less'} than in the reference "
                        f"(level spread over time). "
                        + ("Consider compressing or riding that range." if dd > 0
                           else "That range may be over-compressed or static."),
            })
        wd = band_rows[-1]["width_delta_db"]
        # Low end width is a mono-compatibility issue; up top it's a vibe choice.
        thr = (3.0, 6.0) if key in ("sub", "low") else (4.0, 8.0)
        sev = _sev(wd, *thr)
        if sev:
            if key in ("sub", "low") and wd > 0:
                extra = " Wide low end can fall apart on mono systems and phones."
            else:
                extra = ""
            findings.append({
                "category": "width", "severity": sev, "band": key,
                "values": {"delta_db": wd},
                "text": f"The {label} range is {'wider' if wd > 0 else 'narrower'} than the reference "
                        f"(side-to-mid ratio {wd:+.1f} dB).{extra}",
            })

    # --- Narrow resonances / dips on the fine curve ----------------------------------
    diff = mix.curve - ref.curve - offset
    # remove the broad trend with a wide moving average so only local bumps stand out
    k = 7
    pad = np.pad(diff, k // 2, mode="edge")
    trend = np.convolve(pad, np.ones(k) / k, mode="valid")
    local = diff - trend
    for i in range(1, len(local) - 1):
        f = FINE_CENTERS[i]
        if f < 40 or f > 16000:
            continue
        if abs(local[i]) >= 3.0 and abs(local[i]) >= abs(local[i - 1]) and abs(local[i]) >= abs(local[i + 1]):
            up = local[i] > 0
            findings.append({
                "category": "resonance", "severity": "medium" if abs(local[i]) < 5 else "high",
                "values": {"freq_hz": float(f), "delta_db": float(local[i])},
                "text": f"A narrow {'bump' if up else 'dip'} of about {abs(local[i]):.1f} dB around {f:.0f} Hz "
                        f"compared to the reference. "
                        + ("Try a narrow cut there." if up else "Something may be scooped or masked there."),
            })

    # --- Timestamped deviations ------------------------------------------------------
    timeline_notes = []
    n_seg = mix.broad_timeline.shape[1]
    global_dir = {f["band"]: (f["values"]["delta_db"] > 0) for f in findings if f["category"] == "tonal"}
    for i, (key, label, lo, hi) in enumerate(BROAD):
        tl = mix.broad_timeline[i] - offset
        over = (tl > ref.broad_p90[i] + 2.5) & mix.active
        under = (tl < ref.broad_p10[i] - 2.5) & mix.active
        for mask, direction in ((over, "over"), (under, "under")):
            if key in global_dir and global_dir[key] == (direction == "over"):
                continue  # the whole-song tonal note already says this
            for s, e in _runs(mask, min_len=3, max_gap=1):
                if (e - s) > 0.7 * mix.active.sum():
                    continue  # whole-song deviation: already covered by the tonal finding
                seg = tl[s:e]
                excess = float(np.mean(seg - ref.broad_p90[i])) if direction == "over" \
                    else float(np.mean(ref.broad_p10[i] - seg))
                if direction == "under" and excess > 8.0:
                    continue  # a part dropping out entirely is arrangement, not mix balance
                note = {
                    "category": "timeline", "severity": "high" if excess > 4 else "medium", "band": key,
                    "start": s, "end": min(e, n_seg),
                    "values": {"excess_db": excess},
                    "text": f"{fmt_time(s)}–{fmt_time(e)}: the {label} range ({lo}–{hi} Hz) is {excess:.1f} dB "
                            f"{'above' if direction == 'over' else 'below'} where the reference usually sits.",
                }
                timeline_notes.append(note)
    # keep the most significant ones so notes stay readable
    timeline_notes.sort(key=lambda n: -(n["values"]["excess_db"] * (n["end"] - n["start"]) ** 0.5))
    findings.extend(sorted(timeline_notes[:12], key=lambda n: n["start"]))

    order = {"high": 0, "medium": 1, "info": 2}
    findings.sort(key=lambda f: (order.get(f["severity"], 3), f.get("start", -1)))
    for j, fnd in enumerate(findings):
        fnd["id"] = j
        for kk, vv in list(fnd.get("values", {}).items()):
            fnd["values"][kk] = round(float(vv), 2)

    return {
        "bands": band_rows,
        "curve_freqs": [round(float(f), 1) for f in FINE_CENTERS],
        "curve_delta": [round(float(v), 2) for v in diff],
        "offset_db": round(offset, 2),
        "findings": findings,
    }
