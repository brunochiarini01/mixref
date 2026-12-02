# Mix Reference Analyzer

Upload a bounced mix and a reference track; get a loudness-matched comparison and timestamped mix notes.

## Run on a Mac (recommended)

    ./run_mac.sh

Sets up a virtualenv the first time, then opens the app. Stem separation runs locally on the
Apple GPU.

## Run elsewhere

Requires Python 3.10+ and ffmpeg on PATH.

    pip install -r requirements.txt
    uvicorn mixref.server:app --port 8765

Open http://localhost:8765.

## What it measures (step 1)

- Integrated loudness, true peak, PLR, LRA
- 1/6-octave tonal curve vs the reference's average and 10th–90th percentile range
- Per band (sub, bass, low mids, mids, upper mids, presence, air): level, movement over time, stereo width
- Narrow resonances and dips relative to the reference
- A per-second timeline that flags where a band leaves the range the reference uses

## Stems, masking and notes

Separation comes from the shared [stemsplit](https://github.com/brunochiarini01/stemsplit) package
(`run_mac.sh` installs it from `../stemsplit` on every launch if that folder exists, otherwise from GitHub).

- Modes: **Best** (default: BS-RoFormer SW for vocals, keys, guitars, bass, drums, other, then
  HT-RoFormer splits the drums into kick, snare, toms, hi-hat, cymbals, percussion) and **Fast**
  (Demucs 6-stem + MDX23C-DrumSep, a quick preview). Stems are cached by file hash, so a reference is
  only ever separated once.
- Per-stem level, tone, dynamics and width vs the reference's matching stem. Drum parts are judged by
  their balance inside the kit. Stems missing from both tracks (e.g. no guitars) are skipped.
- Masking: intruder-vs-owner level in the owner's range, compared with the reference, with timestamps:
  vocal low end vs bass and kick, keys / guitars / other vs vocal mids, hi-hats, cymbals and snare vs
  vocal presence, guitars vs keys, kick vs bass.
- Written mix notes: set `ANTHROPIC_API_KEY` and Claude turns the findings into a prioritised list.
  Without a key the page shows the findings only.
