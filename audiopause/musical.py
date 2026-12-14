"""
Audio Pause - note and key of the paused sound, for musicians.

  - Held note: the pitch of the sound at the pause point. The sines of the
    50 ms frame that ends there are found with the same peak picking as the
    freeze (a longer frame than the freeze often uses, for a more exact
    frequency). The fundamental is the strong sine that the other sines are
    whole-number multiples of (harmonics). Shown as a note name and how
    many cents it is off from equal temperament (A4 = 440 Hz).
  - Key: the key of the last few seconds before the pause, with the
    Krumhansl-Schmuckler method: add up how much of each of the 12 pitch
    classes (C, C#, ... B) is in the sound (a chroma vector), then correlate
    it with the Krumhansl-Kessler major and minor key profiles in all 12
    transpositions. The key with the highest correlation wins.
"""

import numpy as np

from audiopause.freeze import _segment, analyze_sines, frame_length

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler probe-tone profiles, starting from the tonic (C).
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def note_name(f):
    """'A4 +3¢' style name of frequency f (Hz)."""
    midi = 69 + 12 * np.log2(f / 440.0)
    m = int(round(midi))
    cents = int(round(100 * (midi - m)))
    return f"{NAMES[m % 12]}{m // 12 - 1} {cents:+d}¢"


def fundamental(amps, freqs, f_lo=50.0, f_hi=2000.0, tol=0.03, min_rel=0.1):
    """Fundamental frequency of a set of sines, or None.

    Candidates are the sines between f_lo and f_hi with at least min_rel of
    the largest amplitude. Each candidate f0 scores the amplitudes of the
    sines within tol of a harmonic k*f0, divided by sqrt(k) (so a higher
    harmonic that fits only some of the sines scores lower than f0).
    """
    amps, freqs = np.asarray(amps, float), np.asarray(freqs, float)
    if len(amps) == 0:
        return None
    strong = (amps >= min_rel * amps.max()) & (freqs >= f_lo) & (freqs <= f_hi)
    best, best_score = None, 0.0
    for f0 in freqs[strong]:
        k = np.round(freqs / f0)
        ok = (k >= 1) & (np.abs(freqs / f0 - k) < tol * k)
        score = np.sum(amps[ok] / np.sqrt(k[ok]))
        if score > best_score:
            best, best_score = f0, score
    return best


def chroma(x, fs, f_lo=55.0, f_hi=2000.0):
    """12-value chroma vector of mono signal x: spectral power summed per
    pitch class, averaged over ~90 ms frames. Power (not magnitude) lets
    the played notes count more than their weaker harmonics."""
    nfft = int(2 ** round(np.log2(0.09 * fs)))
    hop = nfft // 2
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    win = np.hanning(nfft)
    starts = np.arange(0, len(x) - nfft + 1, hop)
    frames = np.stack([x[s:s + nfft] * win for s in starts])
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    use = (f >= f_lo) & (f <= f_hi)
    pc = np.round(69 + 12 * np.log2(f[use] / 440.0)).astype(int) % 12
    return np.bincount(pc, weights=power[use], minlength=12)


def key_of(x, fs):
    """(key name, correlation) of mono signal x, e.g. ('C major', 0.82).
    Returns (None, 0.0) for silence."""
    c = chroma(x, fs)
    if c.sum() <= 0:
        return None, 0.0
    best = (None, -2.0)
    for tonic in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(c, np.roll(prof, tonic))[0, 1]
            if r > best[1]:
                best = (f"{NAMES[tonic]} {mode}", r)
    return best


def held_note(x, fs, end, seconds=0.05):
    """(frequency, name) of the note in the frame of `seconds` that ends at
    sample index `end`, or (None, None) when no pitch is found."""
    x = np.asarray(x, float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = frame_length(fs, seconds)
    amps, freqs, _, _ = analyze_sines(_segment(x, end, n), fs, 4 * n)
    f0 = fundamental(amps, freqs)
    return (f0, note_name(f0)) if f0 else (None, None)


def key_before(x, fs, end, seconds=10.0):
    """Key of the last `seconds` of x (samples, or samples x channels)
    before sample index `end`."""
    x = np.asarray(x, float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    start = max(0, end - int(seconds * fs))
    return key_of(x[start:end], fs)
