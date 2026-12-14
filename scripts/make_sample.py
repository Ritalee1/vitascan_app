"""Generate a synthetic cough-like wav for smoke-testing VitaScan.

The clip is shaped noise, not a real cough, and carries no health meaning.
Usage: python scripts/make_sample.py [output.wav]
"""
import sys

import numpy as np
import soundfile as sf

sr = 16_000
rng = np.random.default_rng(42)
t = np.arange(int(1.2 * sr)) / sr
envelope = np.exp(-((t - 0.25) ** 2) / 0.01) + 0.6 * np.exp(-((t - 0.7) ** 2) / 0.02)
tone = np.sin(2 * np.pi * 180 * t) + 0.5 * np.sin(2 * np.pi * 420 * t)
y = (envelope * (0.6 * tone + 0.4 * rng.standard_normal(len(t)))).astype(np.float32)
y = y / (np.max(np.abs(y)) + 1e-9) * 0.8
out = sys.argv[1] if len(sys.argv) > 1 else "sample_cough.wav"
sf.write(out, y, sr)
print(f"Wrote {out} ({len(y)/sr:.2f}s @ {sr} Hz)")
