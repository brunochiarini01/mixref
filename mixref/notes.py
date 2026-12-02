"""Turn structured findings into prioritised, plain-language mix notes with Claude.

Optional: if no Anthropic credentials are configured, the app still works and shows the
rule-based findings as they are.
"""
from __future__ import annotations

import json
import os

SYSTEM = """You are a senior mix engineer giving notes to a producer. You get measurements comparing
their mix to a reference track they chose (loudness-matched, so level differences are about balance,
not volume), plus per-stem comparisons and masking checks from stem separation.

Write the notes the way an engineer would in a session:
- Start with a 1–2 sentence overall read of the mix vs the reference.
- Then a numbered list of the 3–7 most important moves, most impactful first. Each one: what you
  hear/measure, where (timestamps like 1:23 when available, frequency in Hz), and a concrete move
  (e.g. "high-pass the vocal at ~120 Hz", "cut 2–3 dB at 250 Hz on the vocal bus", "sidechain the bass
  to the kick"). Merge findings that point to the same cause; e.g. a low-mid bump in the full mix
  plus extra low end on the vocal plus vocal/bass masking is one note about the vocal.
- Finish with a short "Leave alone" line naming what already matches the reference well, if anything.
- Measurements come from automatic stem separation, which leaks a little; phrase small stem
  differences as "check" rather than certainties. Never invent numbers or timestamps that aren't
  in the data. Plain language, no hype, under 350 words. Markdown is fine."""


def _compact(result: dict) -> dict:
    """Keep only what the model needs; curves and timelines are too bulky."""
    m, r = result["mix"], result["reference"]
    c = result["comparison"]
    out = {
        "mix": {k: m[k] for k in ("name", "duration", "lufs", "true_peak_db", "plr", "lra")},
        "reference": {k: r[k] for k in ("name", "duration", "lufs", "true_peak_db", "plr", "lra")},
        "bands_vs_reference": c["bands"],
        "findings": [{k: v for k, v in f.items() if k not in ("profile", "id")} for f in c["findings"]],
    }
    if result.get("stems"):
        out["stems"] = {
            s: {"level_in_mix_db": d["level_in_mix_db"], "ref_level_in_mix_db": d["ref_level_in_mix_db"],
                "level_relative_to": d.get("level_relative_to", "mix"),
                "bands_vs_ref_stem": [b for b in d["bands"] if b["relevant"]]}
            for s, d in result["stems"]["per_stem"].items()
        }
    return out


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def write_notes(result: dict) -> str | None:
    if not available():
        return None
    import anthropic

    client = anthropic.Anthropic()
    try:
        resp = client.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=16000,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": "Measurements:\n```json\n"
                       + json.dumps(_compact(result), indent=1) + "\n```"}],
        )
    except anthropic.APIConnectionError:
        return None
    except anthropic.APIStatusError as exc:
        return f"_Couldn't write notes ({exc.status_code}). The findings below are still accurate._"
    if resp.stop_reason == "refusal":
        return None
    return "".join(b.text for b in resp.content if b.type == "text").strip() or None
