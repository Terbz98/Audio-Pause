"""
Audio Pause - note of the paused sound, for musicians.

  - Held note: the pitch of the sound at the pause point. The sines of the
    50 ms frame that ends there are found with the same peak picking as the
    freeze (a longer frame than the freeze often uses, for a more exact
    frequency). The fundamental is the strong sine that the other sines are
    whole-number multiples of (harmonics). Shown as a note name and how
    many cents it is off from equal temperament (A4 = 440 Hz).
"""

import numpy as np

from audiopause.freeze import _segment, analyze_sines, frame_length

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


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

