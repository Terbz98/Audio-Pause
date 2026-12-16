"""
Audio Pause - simpler ways to hold a sound, to compare our method against.

  - loop_hold: repeat the last 50 ms before the pause, with a 10 ms
    cross-fade at each repeat so the loop has no click. The simplest
    possible "freeze"; it buzzes at the loop rate (20 Hz for 50 ms).
  - random_phase_hold: the Paulstretch idea (Nasca, 2006): keep the
    magnitude spectrum of one long window (250 ms) before the pause and
    resynthesize it again and again with random phases, by overlap-add.
    Smooth, but it does not separate tones from noise, so tones get a
    "washed", chorus-like sound and short frames smear.

Both return `hold` samples of the held sound, shape (hold, channels).
"""

import numpy as np

from audiopause.freeze import MultiChannelFreeze, _segment, periodic_hann


def _channels(x):
    return np.atleast_2d(np.asarray(x, dtype=np.float64).T).T


def loop_hold(x, fs, pause_index, hold, loop_seconds=0.05, xfade_seconds=0.01):
    x = _channels(x)
    L = max(2, int(round(loop_seconds * fs)))
    X = max(1, min(int(round(xfade_seconds * fs)), L // 2))
    out = []
    for c in range(x.shape[1]):
        seg = _segment(x[:, c], pause_index, L + X)       # X extra samples before
        unit = seg[X:].copy()
        t = np.linspace(0, 1, X)
        # The end of the loop fades into the samples just before its start,
        # so jumping back to the start continues the waveform.
        unit[-X:] = unit[-X:] * np.cos(0.5 * np.pi * t) + seg[:X] * np.sin(0.5 * np.pi * t)
        reps = int(np.ceil(hold / L)) + 1
        out.append(np.tile(unit, reps)[:hold])
    return np.stack(out, axis=1)


def random_phase_hold(x, fs, pause_index, hold, window_seconds=0.25, seed=None):
    x = _channels(x)
    n = int(2 ** round(np.log2(window_seconds * fs)))
    h = n // 2
    w = np.sqrt(periodic_hann(n))          # sqrt-Hann twice at 50 % overlap sums to 1
    rng = np.random.default_rng(seed)
    out = []
    for c in range(x.shape[1]):
        frame = _segment(x[:, c], pause_index, n)
        mag = np.abs(np.fft.rfft(frame * w))
        y = np.zeros(hold + n)
        for start in range(0, hold + h, h):
            ph = rng.uniform(0, 2 * np.pi, len(mag))
            ph[0] = 0.0
            g = np.fft.irfft(mag * np.exp(1j * ph), n) * w
            y[start:start + n] += g[:len(y) - start]
        y = y[h:h + hold]                  # skip the first, half-filled hop
        # Same level as the window it came from
        target = np.sqrt(np.mean(frame ** 2))
        level = np.sqrt(np.mean(y ** 2)) + 1e-12
        out.append(y * target / level)
    return np.stack(out, axis=1)


def sine_noise_hold(x, fs, pause_index, hold, seed=None, **kw):
    """Our method (freeze.py), for the same interface."""
    return MultiChannelFreeze(_channels(x), fs, pause_index, seed=seed, **kw).render(hold)
