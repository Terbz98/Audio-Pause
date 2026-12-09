"""
Level check: is the sustained sound as loud as the sound before the pause?

For every 0.1 s pause point in each file, compare the RMS level of the frozen
sound (first 0.5 s) with
  - the RMS level of the last 20 ms before the pause (what was just heard), and
  - the RMS level of the whole analysis frame that ends at the pause point.

Usage (from the Final Project folder):
  .venv/bin/python scripts/evaluate_levels.py file1.wav [file2.wav ...]
"""

import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from audiopause.freeze import FreezeModel  # noqa: E402


def main():
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        sys.exit(1)
    print(f"{'':26s} {'':6s} {'vs last 20 ms':>29s}   {'vs whole frame':>16s}")
    print(f"{'file':26s} {'pauses':>6s} {'median dB':>9s} {'worst dB':>8s} "
          f"{'within 3 dB':>11s}   {'worst dB':>8s} {'within 3 dB':>11s} {'analysis ms':>11s}")
    for path in files:
        x, fs = sf.read(path, always_2d=True)
        x = x[:, 0]
        diffs, frame_diffs, times = [], [], []
        for t in np.arange(0.2, len(x) / fs - 0.05, 0.1):
            p = int(t * fs)
            t0 = time.perf_counter()
            m = FreezeModel(x, fs, p, seed=0)
            times.append(time.perf_counter() - t0)
            ref = np.sqrt(np.mean(x[p - int(0.02 * fs):p] ** 2))
            ref_frame = np.sqrt(np.mean(x[p - m.n:p] ** 2))
            if ref < 1e-6 or ref_frame < 1e-6:
                continue
            level = np.sqrt(np.mean(m.render(fs // 2) ** 2))
            diffs.append(20 * np.log10(level / ref))
            frame_diffs.append(20 * np.log10(level / ref_frame))
        d, df = np.array(diffs), np.array(frame_diffs)
        print(f"{os.path.basename(path):26s} {len(d):6d} {np.median(d):9.1f} "
              f"{d[np.argmax(np.abs(d))]:8.1f} {np.mean(np.abs(d) <= 3) * 100:10.0f}%   "
              f"{df[np.argmax(np.abs(df))]:8.1f} {np.mean(np.abs(df) <= 3) * 100:10.0f}% "
              f"{np.median(times) * 1000:11.1f}")


if __name__ == "__main__":
    main()
