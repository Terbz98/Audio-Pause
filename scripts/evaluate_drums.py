"""
Test the drum-aware pause (audiopause/hpss.py) on a made-up song: a steady
A major chord (8 harmonics per note) with a kick and a snare on alternate
beats (every 0.5 s) and a hi-hat between the beats.

Because the chord is known, the held sound can be compared with the held
sound of the chord alone at the same pause point. The pause points are 5,
20, 60, 150 and 240 ms after each beat. It prints, for the plain hold (with
"Hold hits" on and off) and the drum-aware hold:
  - level difference from the chord-alone hold (dB)
  - band error: RMS difference of the 1/3-octave band levels (dB)

It also writes results/drum_test.wav (the song, to try in the player) and
results/drum_test_hold_<method>.wav (1 s of the song, then 2 s held at
2.27 s, 20 ms after a kick).

Usage (from the Final Project folder):
  .venv/bin/python scripts/evaluate_drums.py
"""

import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from audiopause.freeze import MultiChannelFreeze  # noqa: E402
from audiopause.hpss import harmonic_part  # noqa: E402
from compare_baselines import band_levels  # noqa: E402

FS = 44100
SECONDS = 6.0
BEAT = 0.5


def make_song(seed=3):
    """(chord alone, chord + drums), both scaled by the same factor."""
    t = np.arange(int(SECONDS * FS)) / FS
    rng = np.random.default_rng(seed)
    chord = sum(0.08 / k * np.sin(2 * np.pi * f * k * t + rng.uniform(0, 2 * np.pi))
                for f in (220.0, 277.18, 329.63) for k in range(1, 9))
    drums = np.zeros_like(t)
    for i, bt in enumerate(np.arange(0.25, SECONDS, BEAT)):
        n0, L = int(bt * FS), int(0.25 * FS)
        tt = np.arange(L) / FS
        if i % 2 == 0:      # kick: a sine falling from 150 to 50 Hz
            hit = 0.9 * np.sin(2 * np.pi * (50 + 100 * np.exp(-tt / 0.03)) * tt) \
                * np.exp(-tt / 0.08)
        else:               # snare: noise and a 190 Hz tone
            hit = (0.5 * rng.standard_normal(L) + 0.3 * np.sin(2 * np.pi * 190 * tt)) \
                * np.exp(-tt / 0.05)
        drums[n0:n0 + L] += hit[:len(drums) - n0]
        hh, Lh = int((bt + BEAT / 2) * FS), int(0.05 * FS)       # hi-hat
        if hh + Lh < len(drums):
            drums[hh:hh + Lh] += 0.15 * np.diff(np.r_[0, rng.standard_normal(Lh)]) \
                * np.exp(-np.arange(Lh) / FS / 0.01)
    song = chord + drums
    scale = 0.9 / np.abs(song).max()
    return chord * scale, song * scale


def hold(signal, p, drum_aware, hold_hits=True, seconds=1.0):
    x = signal[:, None]
    if drum_aware:
        x, start = harmonic_part(x, FS, p)
        p -= start
    return MultiChannelFreeze(x, FS, p, hold_hits=hold_hits, seed=0).render(int(seconds * FS))[:, 0]


def main():
    out_dir = os.path.join(HERE, "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    chord, song = make_song()
    sf.write(os.path.join(out_dir, "drum_test.wav"), song, FS)
    methods = {"plain, Hold hits on": dict(drum_aware=False, hold_hits=True),
               "plain, Hold hits off": dict(drum_aware=False, hold_hits=False),
               "drum-aware": dict(drum_aware=True, hold_hits=True)}
    res = {m: [] for m in methods}
    pauses = [bt + a for bt in np.arange(1.25, SECONDS - 0.5, BEAT)
              for a in (0.005, 0.02, 0.06, 0.15, 0.24)]
    skip = int(0.1 * FS)
    for tp in pauses:
        p = int(tp * FS)
        ref = hold(chord, p, False)[skip:]
        ref_bands, ref_db = band_levels(ref, FS), 20 * np.log10(np.sqrt(np.mean(ref ** 2)))
        use = ref_bands > ref_bands.max() - 40
        for m, kw in methods.items():
            y = hold(song, p, **kw)[skip:]
            level = 20 * np.log10(np.sqrt(np.mean(y ** 2))) - ref_db
            d = (band_levels(y, FS) - ref_bands)[use]
            res[m].append((level, np.sqrt(np.mean(d ** 2))))
    print(f"{len(pauses)} pause points, 5-240 ms after a drum hit; "
          "held sound vs the held chord alone")
    print(f"{'method':22s} {'level diff (dB)':>20s}   {'band error (dB)':>20s}")
    print(f"{'':22s} {'median':>9s} {'worst':>10s}   {'median':>9s} {'90th pct':>10s}")
    for m, v in res.items():
        v = np.array(v)
        lv = np.abs(v[:, 0])
        print(f"{m:22s} {np.median(lv):9.1f} {lv.max():10.1f}   "
              f"{np.median(v[:, 1]):9.1f} {np.percentile(v[:, 1], 90):10.1f}")
    # listening examples
    p = int(2.27 * FS)
    f = int(0.03 * FS)
    fade = np.sin(0.5 * np.pi * np.linspace(0, 1, f))
    for name, kw in (("plain", dict(drum_aware=False)), ("drum_aware", dict(drum_aware=True))):
        h = hold(song, p, seconds=2.0 + 0.03, **kw)
        y = np.concatenate([song[p - FS:p], song[p:p + f] * (1 - fade) + h[:f] * fade, h[f:]])
        sf.write(os.path.join(out_dir, f"drum_test_hold_{name}.wav"), y, FS)
    print(f"wrote drum_test.wav and drum_test_hold_*.wav in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
