"""Time each stem mode on this machine: python bench_stems.py song.wav"""
import sys, time
from mixref.stems import separate
for mode in ("fast", "best"):
    t = time.time()
    separate(sys.argv[1], mode)
    print(f"{mode}: {time.time() - t:.1f}s (first run includes model download)", flush=True)
