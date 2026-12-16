"""
Audio Pause - drum-aware pause.

When music with drums is paused, the last frame often contains part of a
drum hit, and the Sine + Noise freeze would hold that hit as a loud hiss or
thud. Here the sound just before the pause is first split into a harmonic
part (tones) and a percussive part (drums) by median filtering, as in

  D. FitzGerald, "Harmonic/Percussive Separation using Median Filtering",
  Proc. DAFx-10, Graz, 2010.

In the spectrogram, tones are steady in time (horizontal lines) and drum
hits are spread over frequency (vertical lines). A median along time keeps
the tones and removes the hits; a median along frequency keeps the hits and
removes the tones. Where the time median H is larger than the frequency
median P, the bin belongs to the harmonic part (a binary mask). Only the
harmonic part is then frozen. (A soft mask H^2 / (H^2 + P^2) was also
tried: on a test chord with drums it held the chord 2.0 dB too quiet
(median), the binary mask 1.1 dB.)

Unlike the paper, the median along time looks only backwards (the frames
before each frame), because nothing after the pause point is known.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

SEGMENT = 0.5          # seconds before the pause that are separated
TIME_MEDIAN = 0.2      # seconds, median along time (FitzGerald: 200 ms)
FREQ_MEDIAN = 500.0    # Hz, median along frequency (FitzGerald: 500 Hz)


def harmonic_mask(mag, hop_s, df):
    """Binary mask of the harmonic part for a magnitude spectrogram
    (bins x frames)."""
    kt = max(3, int(round(TIME_MEDIAN / hop_s)))
    kf = max(3, int(round(FREQ_MEDIAN / df)) | 1)      # odd
    # backward-looking median along time
    padded = np.concatenate([np.repeat(mag[:, :1], kt - 1, axis=1), mag], axis=1)
    H = np.median(sliding_window_view(padded, kt, axis=1), axis=2)
    P = median_filter(mag, size=(kf, 1), mode="nearest")
    return (H > P).astype(float)


def harmonic_part(x, fs, end, seconds=SEGMENT):
    """The harmonic part of the `seconds` before sample `end` of x
    (samples x channels). Returns (segment, start index in x)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64).T).T
    start = max(0, end - int(round(seconds * fs)))
    seg = x[start:end]
    n = int(2 ** round(np.log2(0.046 * fs)))          # ~46 ms (2048 at 44.1 kHz)
    hop = n // 4
    out = np.zeros_like(seg)
    if len(seg) < n:
        return seg.copy(), start
    for c in range(seg.shape[1]):
        _, _, X = stft(seg[:, c], fs, window="hann", nperseg=n, noverlap=n - hop)
        mask = harmonic_mask(np.abs(X), hop / fs, fs / n)
        _, y = istft(X * mask, fs, window="hann", nperseg=n, noverlap=n - hop)
        out[:, c] = y[:len(seg)] if len(y) >= len(seg) else np.pad(y, (0, len(seg) - len(y)))
    return out, start
