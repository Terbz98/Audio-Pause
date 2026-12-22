"""
Audio Pause - slow motion with the same Sine + Noise model.

The pause holds ONE analysis frame forever. Slow motion moves through the
sound slowly instead: every synthesis hop of R samples, the analysis
position moves only speed * R samples, and that frame is resynthesized as

  1. Sinusoidal part: the peaks of the frame (same analysis as the pause),
     synthesized frame by frame with overlap-add (Hann window, 50% overlap)
     as in HW4's AdditiveSynth. Each peak is connected to the nearest peak
     of the previous frame, and its phase continues it with the corrected
     rule from lecture 7 (phases match in the middle of the overlap):
         phi_new = phi_prev + (3 * w_prev - w_new) / 2 * R
  2. Stationary noise part: random noise with the residual's spectral
     envelope and level, overlap-added with sqrt-Hann windows.

Pitch does not change; only time is stretched. speed -> 0 approaches the
pause (one frame held), speed = 1 resynthesizes at the original speed.
"""

import numpy as np

from audiopause.freeze import (analyze_sines, choose_frame_seconds, frame_length,
                               periodic_hann, residual_power, smooth, _segment)


def choose_slowmo_frame_seconds(x, fs, n_points=8, **kw):
    """One frame length for the whole file: the most common automatic choice
    over n_points pause points spread through the louder part of the file."""
    if len(x) < fs // 10:
        return 0.05
    # Slow motion follows the sound as it changes, so it does not stop at a
    # long frame that is good enough to hold one instant (enough=inf).
    kw = {"max_peaks": 100, "min_sep_hz": 30.0, "range_db": 70.0,
          "enough": np.inf, **kw}
    hop = fs // 100
    rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2))
                    for i in range(0, len(x) - hop, hop)])
    loud = np.flatnonzero(rms > 0.1 * rms.max()) if rms.max() > 0 else []
    if len(loud) == 0:
        return 0.05
    picks = loud[np.linspace(0, len(loud) - 1, n_points).astype(int)]
    choices = [choose_frame_seconds(x, fs, int(i * hop + hop), **kw) for i in picks]
    values, counts = np.unique(choices, return_counts=True)
    best = values[counts == counts.max()]
    return float(best.max())                      # tie -> the longer frame


class SlowMotion:
    """Slow-motion Sine + Noise resynthesis of one channel, starting at
    sample `start`. render(n) returns the next n output samples; `speed`
    may be changed between calls; `pos` is the current position in x."""

    def __init__(self, x, fs, start, speed=0.5, frame_seconds=0.05,
                 max_peaks=100, min_sep_hz=30.0, range_db=70.0,
                 max_jump_hz=100.0, seed=None):
        self.x, self.fs = np.asarray(x, dtype=np.float64), fs
        self.n = n = frame_length(fs, frame_seconds)
        self.R = n // 2                             # synthesis hop
        self.nfft = 4 * n
        self.kw = dict(max_peaks=max_peaks, min_sep_hz=min_sep_hz, range_db=range_db)
        self.max_jump = 2 * np.pi * max_jump_hz / fs
        self.speed = speed
        self.win = periodic_hann(n)                 # sines: Hann OLA sums to 1
        self.nwin = np.sqrt(periodic_hann(n))       # noise: power sums to 1
        self.nn = np.arange(n)
        self.rng = np.random.default_rng(seed)
        self.prev_omega = np.zeros(0)
        self.prev_phase = np.zeros(0)
        self.tail = np.zeros(self.R)
        self.buf = np.zeros(0)
        # Prime the overlap-add with one frame just before `start`, so the
        # first output is not a fade-in.
        self.pos = float(start) - speed * self.R
        self._hop()

    # -- one synthesis frame --
    def _phases(self, omega, amps, measured):
        """Phase at the start of the new frame (nn = 0) for each peak."""
        R = self.R
        # Peaks not connected to the previous frame (births) use the measured
        # phase, moved from the frame centre back to nn = 0.
        phase = measured - omega * (self.n // 2)
        po = self.prev_omega
        if len(po) == 0 or len(omega) == 0:
            return phase
        nearest = np.argmin(np.abs(po[None, :] - omega[:, None]), axis=1)
        close = np.abs(po[nearest] - omega) <= self.max_jump
        # Resolve splits: if several new peaks connect to the same previous
        # peak, the loudest one continues it and the others are born.
        for i in np.unique(nearest[close]):
            cand = np.flatnonzero(close & (nearest == i))
            j = cand[np.argmax(amps[cand])]
            phase[j] = self.prev_phase[i] + (3 * po[i] - omega[j]) / 2 * R
        return phase

    def _hop(self):
        n, R, fs = self.n, self.R, self.fs
        c = int(round(self.pos))
        frame = _segment(self.x, c - n // 2 + n, n)    # centred at c
        frame_out = np.zeros(n)
        if np.any(frame):
            an = analyze_sines(frame, fs, self.nfft, **self.kw)
            amps, freqs, measured = an[0], an[1], an[2]
            omega = 2 * np.pi * freqs / fs
            phase = self._phases(omega, amps, measured)
            if len(amps):
                frame_out += (amps[:, None] * np.cos(omega[:, None] * self.nn
                                                     + phase[:, None])).sum(0) * self.win
            self.prev_omega, self.prev_phase = omega, phase

            # Noise: residual envelope and level of this frame
            p, w = residual_power(frame, fs, self.nfft, analysis=an, **self.kw)
            target = np.sqrt(p[1:-1].sum() * 2 / (self.nfft * np.sum(w ** 2)))
            env = smooth(np.sqrt(p), 4 * 5)
            env = np.interp(np.arange(n // 2 + 1) * fs / n,
                            np.arange(self.nfft // 2 + 1) * fs / self.nfft, env)
            spec = env * (self.rng.standard_normal(n // 2 + 1)
                          + 1j * self.rng.standard_normal(n // 2 + 1))
            noise = np.fft.irfft(spec, n)
            noise *= target / (np.sqrt(np.mean(noise ** 2)) + 1e-12)
            frame_out += noise * self.nwin
        else:
            self.prev_omega, self.prev_phase = np.zeros(0), np.zeros(0)
        out = self.tail + frame_out[:R]
        self.tail = frame_out[R:].copy()
        self.pos += self.speed * R
        return out

    def render(self, count):
        while len(self.buf) < count:
            self.buf = np.concatenate([self.buf, self._hop()])
        out, self.buf = self.buf[:count], self.buf[count:]
        return out


class MultiChannelSlowMotion:
    """One SlowMotion per channel. x has shape (samples, channels)."""

    def __init__(self, x, fs, start, speed=0.5, **kw):
        x = np.atleast_2d(x.T).T
        self.models = [SlowMotion(x[:, c], fs, start, speed, **kw)
                       for c in range(x.shape[1])]

    @property
    def pos(self):
        return self.models[0].pos

    def set_speed(self, speed):
        for m in self.models:
            m.speed = speed

    def render(self, count):
        return np.stack([m.render(count) for m in self.models], axis=1)


def slow_down(x, fs, speed, start=0.0, end=None, **kw):
    """Offline: the part of x from `start` to `end` seconds, played at `speed`."""
    x = np.atleast_2d(np.asarray(x).T).T
    a = int(start * fs)
    b = len(x) if end is None else int(end * fs)
    m = MultiChannelSlowMotion(x, fs, a, speed, **kw)
    return m.render(int((b - a) / speed))
