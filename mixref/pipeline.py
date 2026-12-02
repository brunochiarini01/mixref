"""End-to-end analysis: full-mix comparison, then stems, then masking."""
from __future__ import annotations

import time

from .analysis import analyze
from .audio import load
from .compare import compare

SEVERITY = {"high": 0, "medium": 1, "info": 2}


def run(mix_path: str, ref_path: str, names=("Your mix", "Reference"), stems: str = "best",
        progress=lambda msg: None) -> dict:
    t0 = time.time()
    progress("Analyzing loudness and spectrum…")
    mix_audio, ref_audio = load(mix_path), load(ref_path)
    m, r = analyze(mix_audio, names[0]), analyze(ref_audio, names[1])
    comparison = compare(m, r)
    out = {"mix": m.to_json(), "reference": r.to_json(), "comparison": comparison, "stems": None}

    if stems != "off":
        from .stemcompare import band_powers, masking, stem_compare
        from .stems import separate

        progress("Separating your mix into stems…")
        ms = separate(mix_path, mode=stems, progress=lambda s: progress("Your mix: " + s))
        progress("Separating the reference into stems…")
        rs = separate(ref_path, mode=stems, progress=lambda s: progress("Reference: " + s))
        progress("Comparing stems and checking for masking…")
        sc = stem_compare(ms, rs, m.lufs, r.lufs)
        mk = masking(band_powers(ms), band_powers(rs))
        out["stems"] = {"mode": stems, "per_stem": sc["stems"]}
        comparison["findings"].extend(sc["findings"] + mk)
        comparison["findings"].sort(key=lambda f: (SEVERITY.get(f["severity"], 3), f.get("start", -1)))
        for j, f in enumerate(comparison["findings"]):
            f["id"] = j
            for k, v in list(f.get("values", {}).items()):
                f["values"][k] = round(float(v), 2)

    from .notes import available, write_notes

    out["notes"] = None
    if available():
        progress("Writing mix notes…")
        out["notes"] = write_notes(out)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out
