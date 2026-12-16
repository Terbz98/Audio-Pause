"""
Compare our Sine + Noise hold with two simpler ways to hold a sound
(see audiopause/baselines.py):

  sine+noise    our method (freeze.py)
  loop 50 ms    repeat the last 50 ms (cross-faded)
  random phase  Paulstretch-style: one 250 ms spectrum, random phases

For every pause point (every 0.2 s) in each file it measures, on the held
sound from 0.1 to 1.1 s after the pause:
  - level error: its RMS against the RMS of the last 20 ms before the
    pause, in dB. (Our method scales to exactly this, so it is favoured.)
  - spectrum error: its 1/3-octave band levels (63 Hz - 8 kHz) against
    those of the last 100 ms before the pause, as the RMS difference over
    the bands, in dB, after removing the overall level difference. Bands
    more than 60 dB below the loudest band are left out. (Methods that
    copy the last 50-250 ms of audio are favoured: they replay that
    spectrum, while our model rebuilds it from peaks and a smoothed noise
    envelope.)
  - level wobble: the standard deviation of its 10 ms RMS levels, in dB.
    A held sound should be steady; a loop wobbles at its repeat rate and
    random phases make the level fluctuate. (Our steady sines are
    favoured.)
Lower is better for all three. It prints the median and the 90th
percentile. None of these says how good the hold sounds; that needs
listening (scripts/listening_test.py).

For one pause point per file (the time after the colon, or the middle of
the file) it also writes, into the output folder,
  <name>_<method>.wav    1 s before the pause + 2 s of the held sound
  <name>_compare.png     their spectrograms side by side

Usage (from the Final Project folder):
  .venv/bin/python scripts/compare_baselines.py file1.wav[:time] ... [--out DIR]
"""

import os
import sys

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from audiopause.baselines import loop_hold, random_phase_hold, sine_noise_hold  # noqa: E402

METHODS = {
    "sine+noise": lambda x, fs, p, n: sine_noise_hold(x, fs, p, n, seed=0),
    "loop 50 ms": lambda x, fs, p, n: loop_hold(x, fs, p, n),
    "random phase": lambda x, fs, p, n: random_phase_hold(x, fs, p, n, seed=0),
}


def band_levels(y, fs, f_lo=63.0, f_hi=8000.0):
    """1/3-octave band levels (dB) of mono signal y."""
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / fs)
    centres = f_lo * 2 ** (np.arange(0, 3 * np.log2(min(f_hi, fs / 2.2) / f_lo) + 1) / 3)
    out = []
    for fc in centres:
        sel = (f >= fc * 2 ** (-1 / 6)) & (f < fc * 2 ** (1 / 6))
        out.append(10 * np.log10(spec[sel].sum() + 1e-20) if sel.any() else -200.0)
    return np.array(out)


def errors(x, fs, p, held):
    """(level error dB, spectrum error dB) of a held sound (mono)."""
    ref20 = x[p - int(0.02 * fs):p]
    seg = held[int(0.1 * fs):int(1.1 * fs)]
    level = 20 * np.log10((np.sqrt(np.mean(seg ** 2)) + 1e-12)
                          / (np.sqrt(np.mean(ref20 ** 2)) + 1e-12))
    a = band_levels(x[p - int(0.1 * fs):p], fs)
    b = band_levels(seg, fs)
    # compare shapes: remove the overall level difference first
    use = a > a.max() - 60
    d = (b - a)[use]
    spectrum = np.sqrt(np.mean((d - d.mean()) ** 2))
    return level, spectrum


def wobble(held, fs):
    """Standard deviation (dB) of the 10 ms RMS levels of a held sound."""
    seg = held[int(0.1 * fs):int(1.1 * fs)]
    w = int(0.01 * fs)
    levels = [np.sqrt(np.mean(seg[i:i + w] ** 2)) for i in range(0, len(seg) - w + 1, w)]
    return float(np.std(20 * np.log10(np.array(levels) + 1e-9)))


def evaluate(x, fs):
    mono = x.mean(axis=1)
    res = {m: [] for m in METHODS}
    n = int(1.2 * fs)
    for t in np.arange(0.3, len(mono) / fs - 0.05, 0.2):
        p = int(t * fs)
        if np.sqrt(np.mean(mono[p - int(0.1 * fs):p] ** 2)) < 1e-4:
            continue                                   # silence: nothing to hold
        for m, fn in METHODS.items():
            held = fn(mono, fs, p, n)[:, 0]
            res[m].append((*errors(mono, fs, p, held), wobble(held, fs)))
    return {m: np.array(v) for m, v in res.items()}


def example(x, fs, t, name, out_dir):
    p = int(t * fs)
    before = x[max(0, p - fs):p]
    hold = 2 * fs
    f = int(0.03 * fs)
    fade_in = np.sin(0.5 * np.pi * np.linspace(0, 1, f))[:, None]
    fig, ax = plt.subplots(1, len(METHODS), figsize=(4 * len(METHODS), 3.2), sharey=True)
    for i, (m, fn) in enumerate(METHODS.items()):
        held = fn(x, fs, p, hold + f)
        after = x[p:p + f]
        after = np.pad(after, ((0, f - len(after)), (0, 0)))
        y = np.concatenate([before, after * (1 - fade_in) + held[:f] * fade_in, held[f:]])
        peak = np.abs(y).max()
        sf.write(os.path.join(out_dir, f"{name}_{m.replace(' ', '_')}.wav"),
                 y * (0.99 / peak if peak > 0.99 else 1.0), fs)
        ax[i].specgram(y[:, 0], NFFT=1024, Fs=fs, noverlap=768, cmap="viridis", vmin=-120)
        ax[i].axvline(len(before) / fs, color="w", lw=1)
        ax[i].set_ylim(0, min(fs / 2, 8000))
        ax[i].set_title(m)
        ax[i].set_xlabel("Time (s)")
    ax[0].set_ylabel("Frequency (Hz)")
    fig.suptitle(f"{name}: pause at {t:g} s (white line), then 2 s held")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_compare.png"), dpi=120)
    plt.close(fig)


def summary(v):
    cols = [np.abs(v[:, 0]), v[:, 1], v[:, 2]]
    return "".join(f" {np.median(c):10.1f} {np.percentile(c, 90):11.1f}  " for c in cols)


def main():
    args = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "..", "results", "baselines")
    if "--out" in args:
        i = args.index("--out")
        out_dir = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(__doc__)
        sys.exit(1)
    os.makedirs(out_dir, exist_ok=True)
    print(f"{'':24s} {'level error (dB)':>22s}   {'spectrum error (dB)':>22s}"
          f"   {'level wobble (dB)':>22s}")
    print(f"{'file / method':24s}" + f" {'median':>10s} {'90th pct':>11s}  " * 3)
    totals = {m: [] for m in METHODS}
    for arg in args:
        path, _, t = arg.partition(":")
        x, fs = sf.read(path, always_2d=True)
        name = os.path.splitext(os.path.basename(path))[0]
        res = evaluate(x, fs)
        print(f"{name} ({len(res['sine+noise'])} pauses)")
        for m, v in res.items():
            totals[m].append(v)
            print(f"  {m:22s}" + summary(v))
        example(x, fs, float(t) if t else len(x) / fs / 2, name, out_dir)
    if len(args) > 1:
        print("all files")
        for m, vs in totals.items():
            v = np.concatenate(vs)
            print(f"  {m:22s}" + summary(v))
    print(f"WAVs and figures in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
