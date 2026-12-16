"""
Audio Pause - core analysis and synthesis.

When the user pauses, the short piece of audio just before the pause point is
split into two parts (Sine + Noise decomposition):

  1. Sinusoidal part: spectral peaks of one frame (amplitude, frequency and
     phase), found with the same peak picking and parabolic interpolation as
     HW4's mySinAnalysis2026.m. They are then synthesized forever with
     constant amplitude and frequency.
  2. Stationary noise part: what is left of the spectrum after the peaks are
     removed (the residual). Its magnitude envelope is averaged over a few
     frames, and new noise with that envelope is synthesized forever.

  3. Level match: both parts are scaled to the level of the last 20 ms
     before the pause, so a sound that starts or stops inside the frame is
     held at the level that was just heard.

Sustaining both parts is like slowing the sound down indefinitely.

The noise part can instead be modelled by linear prediction, as in HW6
(noise_model="lpc"): an all-pole filter 1/A(z) of order 8 is fitted to the
residual, and white noise is passed through it.
"""

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.ndimage import percentile_filter
from scipy.signal import lfilter, peak_prominences


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def frame_length(fs, seconds=0.05):
    """Analysis frame length: the power of two closest to `seconds`."""
    return int(2 ** round(np.log2(seconds * fs)))


def periodic_hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def _segment(x, end, n):
    """The n samples ending at index `end`, zero-padded at the start."""
    start = end - n
    if start >= 0:
        return x[start:end].astype(np.float64)
    out = np.zeros(n)
    if end > 0:
        out[-end:] = x[:end]
    return out


# ----------------------------------------------------------------------------
# Sinusoidal analysis (port of HW4 mySinAnalysis2026.m)
# ----------------------------------------------------------------------------

def find_peaks(mag_db, max_peaks, min_sep_bins, floor_db, min_prom_db,
               lobe_bins):
    """Indices of spectral peaks in mag_db, largest first.

    A local maximum counts as a sinusoid when
      - it is above floor_db,
      - it stands at least min_prom_db above the valleys on both sides
        (prominence), and
      - it is not a window sidelobe of a bigger peak: Hann sidelobes are
        31 dB or more below their main peak, so a peak within 3 * lobe_bins
        of a peak that is 25 dB bigger is dropped.
    As in mySinAnalysis2026.m, a larger peak removes smaller peaks closer
    than min_sep_bins.
    """
    m = mag_db
    is_peak = np.zeros(len(m), dtype=bool)
    is_peak[1:-1] = (m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > floor_db)
    idx = np.flatnonzero(is_peak)
    if len(idx) == 0:
        return idx
    prom = peak_prominences(m, idx, wlen=8 * lobe_bins + 1)[0]
    idx = idx[prom >= min_prom_db]
    idx = idx[np.argsort(m[idx])[::-1]]          # sort by magnitude, descending
    kept = []
    for i in idx:
        ok = True
        for j in kept:
            d = abs(i - j)
            if d <= min_sep_bins or (d <= 3 * lobe_bins and m[j] - m[i] > 25):
                ok = False
                break
        if ok:
            kept.append(i)
            if len(kept) == max_peaks:
                break
    return np.array(kept, dtype=int)


def analyze_sines(frame, fs, nfft, max_peaks=100, min_sep_hz=30.0, range_db=70.0,
                  min_prom_db=6.0, above_noise_db=10.0):
    """Amplitudes (linear), frequencies (Hz) and phases (rad) of the
    sinusoids in one frame. Phase is measured at the centre of the frame.

    Returns (amps, freqs, phases, info) where info holds the spectrum for
    plotting.
    """
    n = len(frame)
    w = np.hanning(n + 2)[1:-1]                  # symmetric Hann, no zero ends
    # Zero-phase windowing: put the frame centre at index 0, so the phase of
    # each peak is the phase at the frame centre.
    buf = np.zeros(nfft)
    half = n // 2
    xw = frame * w
    buf[:n - half] = xw[half:]
    buf[-half:] = xw[:half]
    X = np.fft.rfft(buf)
    mag = np.abs(X)
    mag_db = 20 * np.log10(mag + 1e-12)

    df = fs / nfft
    lobe_bins = int(np.ceil(2 * nfft / n))       # Hann main lobe half-width
    # Local noise level: for a noise-only spectrum the 20th percentile of the
    # power lies 6.5 dB below its mean (exponential distribution). Taking a
    # low percentile also works between dense harmonics, where the median
    # would sit on the peaks. A sinusoid must stand above_noise_db above it.
    noise_db = percentile_filter(mag_db, 20, size=max(int(300 / df), 8 * lobe_bins) | 1,
                                 mode="nearest") + 6.5
    floor_db = np.maximum(mag_db.max() - range_db, noise_db + above_noise_db)
    pk = find_peaks(mag_db, max_peaks, int(np.ceil(min_sep_hz / df)),
                    floor_db[1:-1], min_prom_db, lobe_bins)
    pk = pk[(pk > 0) & (pk < len(mag) - 1)]

    # Parabolic interpolation on the dB spectrum (same formula as HW4)
    l0 = mag_db[pk]
    lm = mag_db[pk - 1]
    lp = mag_db[pk + 1]
    a = (lm + lp - 2 * l0) / 2
    b = (lp - lm) / 2
    a = np.where(a == 0, -1e-9, a)
    q = -b / (2 * a)
    peak_db = l0 - b ** 2 / (4 * a)
    freqs = (pk + q) * df
    # A sinusoid of amplitude A gives a peak of A * sum(w) / 2
    amps = 10 ** (peak_db / 20) / (w.sum() / 2)
    phases = np.angle(X[pk])

    order = np.argsort(freqs)
    info = {"X": X, "mag_db": mag_db, "df": df, "peak_bins": pk[order],
            "window": w}
    return amps[order], freqs[order], phases[order], info


# ----------------------------------------------------------------------------
# Residual (stationary noise) analysis
# ----------------------------------------------------------------------------

def residual_power(frame, fs, nfft, max_peaks=100, min_sep_hz=30.0,
                   range_db=70.0, lobe_bins=None, analysis=None):
    """Power spectrum of one frame with the sinusoidal part removed.

    Step 1: the measured sinusoids are synthesized and subtracted from the
    frame in the time domain (residual = frame - sinusoidal part).
    Step 2: what is left under each peak's main lobe is replaced by a straight
    line (in dB) between the bins just outside the lobe, so the noise floor
    stays continuous.
    `analysis` can pass in the result of analyze_sines for this frame.
    """
    n = len(frame)
    if analysis is None:
        analysis = analyze_sines(frame, fs, nfft, max_peaks, min_sep_hz, range_db)
    amps, freqs, phases, info = analysis
    # Phases are measured at the frame centre (index n // 2)
    t = np.arange(n) - n // 2
    sines = (amps[:, None] * np.cos(2 * np.pi * freqs[:, None] / fs * t
                                    + phases[:, None])).sum(0) if len(amps) else 0
    w = info["window"]
    R = np.fft.rfft((frame - sines) * w, nfft)
    p_db = 20 * np.log10(np.abs(R) + 1e-12)      # 20log10|R| = 10log10|R|^2
    if lobe_bins is None:
        lobe_bins = int(np.ceil(2 * nfft / n)) + 1   # Hann main lobe = +-2 bins
    nb = len(p_db)
    for k in info["peak_bins"]:
        lo, hi = max(k - lobe_bins, 0), min(k + lobe_bins, nb - 1)
        p_db[lo:hi + 1] = np.linspace(p_db[lo], p_db[hi], hi - lo + 1)
    return 10 ** (p_db / 10), w


def spectral_flatness(power, fs, f_lo=100.0, f_hi=10000.0):
    """Geometric mean / arithmetic mean of a power spectrum between f_lo and
    f_hi: near 1 for white noise and clicks, near 0 for tones."""
    f = np.arange(len(power)) * fs / 2 / (len(power) - 1)
    v = power[(f > f_lo) & (f < min(fs / 2, f_hi))] + 1e-30
    return float(np.exp(np.mean(np.log(v))) / np.mean(v))


def smooth(v, width):
    if width <= 1:
        return v
    k = np.ones(width) / width
    pad = width // 2
    vp = np.pad(v, pad, mode="edge")
    return np.convolve(vp, k, mode="same")[pad:pad + len(v)]


# ----------------------------------------------------------------------------
# The frozen sound
# ----------------------------------------------------------------------------

def sine_energy_fraction(x, fs, pause_index, frame_seconds, **kw):
    """Share of the frame's energy that the detected sinusoids explain."""
    n = frame_length(fs, frame_seconds)
    frame = _segment(x, pause_index, n)
    amps = analyze_sines(frame, fs, 4 * n, **kw)[0]
    total = np.mean(frame ** 2)
    return float(np.sum(amps ** 2) / 2 / total) if total > 0 else 0.0


def choose_frame_seconds(x, fs, pause_index, max_peaks, min_sep_hz, range_db,
                         candidates=(0.05, 0.02, 0.01), margin=0.1):
    """Pick the analysis frame length for this pause point.

    Long frames resolve close harmonics (voices, instruments); short frames
    follow fast frequency sweeps (bird chirps). Keep the longest frame unless
    a shorter one explains clearly more of the energy with sinusoids.
    """
    kw = dict(max_peaks=max_peaks, min_sep_hz=min_sep_hz, range_db=range_db)
    best = candidates[0]
    best_frac = sine_energy_fraction(x, fs, pause_index, best, **kw)
    for c in candidates[1:]:
        frac = sine_energy_fraction(x, fs, pause_index, c, **kw)
        if frac > best_frac + margin:
            best, best_frac = c, frac
    return best


class FreezeModel:
    """Sine + Noise model of the sound at one pause point, for one channel.

    render(n) returns the next n samples of the sustained sound, for as long
    as you keep calling it.
    """

    def __init__(self, x, fs, pause_index, max_peaks=100, min_sep_hz=30.0,
                 range_db=70.0, noise_seconds=0.1, frame_seconds="auto",
                 use_sines=True, use_noise=True, hold_hits=True,
                 hit_seconds=0.25, level_seconds=0.02, max_boost_db=12.0,
                 max_cut_db=30.0, noise_model="envelope", lpc_order=8, seed=None):
        self.fs = fs
        if frame_seconds == "auto":
            frame_seconds = choose_frame_seconds(x, fs, pause_index, max_peaks,
                                                 min_sep_hz, range_db)
        self.frame_seconds = frame_seconds
        n = frame_length(fs, frame_seconds)
        nfft = 4 * n
        self.n = n

        # ---- 1. Sinusoidal part: the frame that ends at the pause point ----
        frame = _segment(x, pause_index, n)
        amps, freqs, phases, info = analyze_sines(frame, fs, nfft, max_peaks,
                                                  min_sep_hz, range_db)
        self.amps, self.freqs = amps, freqs
        self.info = info
        omega = 2 * np.pi * freqs / fs
        # Phase was measured at the frame centre; move it to the pause point
        # so the frozen sines continue the original waveform without a jump.
        self.phase = phases + omega * (n - n // 2)
        self.omega = omega

        # ---- 2. Stationary noise part: residual of several frames ----
        # Median over frames, not mean, so one short event in an earlier frame
        # (a chirp, a click) does not end up in the sustained noise. For noise
        # the power in a bin is exponentially distributed, and its median is
        # ln(2) times its mean, hence the 1 / ln(2) correction.
        hop = n // 4
        n_frames = max(1, int(noise_seconds * fs / hop))
        frames = []
        for i in range(n_frames):
            seg = _segment(x, pause_index - i * hop, n)
            p, w = residual_power(seg, fs, nfft, max_peaks, min_sep_hz, range_db)
            frames.append(p)
        if n_frames >= 3:
            res_pow = np.median(frames, axis=0) / np.log(2)
        else:
            res_pow = np.mean(frames, axis=0)

        def rms_of(pw):
            # Mean power per sample (Parseval, corrected for the window)
            return np.sqrt(pw[1:-1].sum() * 2 / (nfft * np.sum(w ** 2)))

        # If the sound just got quieter (pause right after a loud note), the
        # earlier frames would make the noise too loud. Cap it at 3 dB above
        # the residual of the frame that ends at the pause point.
        cap = rms_of(frames[0]) * np.sqrt(2)
        if rms_of(res_pow) > cap:
            res_pow = res_pow * (cap / rms_of(res_pow)) ** 2

        # ---- Hold hits: a click or drum hit just before the pause ----
        # The median above ignores short events, so pausing just after a
        # click or a snare would sustain (almost) silence. Hold the hit when
        #   - the sinusoids explain less than half of the last frame,
        #   - one residual frame in the last hit_seconds is more than 6 dB
        #     louder than the steady estimate, and
        #   - that frame is broadband (spectral flatness above 0.2), as clicks
        #     and drum hits are. Bird chirps and voiced speech are narrowband
        #     and stay as they were.
        # The hit is then held as a hiss with its own colour, at the RMS level
        # of the samples in that frame.
        self.hit = False
        if hold_hits:
            # (a silent last frame counts as "no sinusoids": a gap between clicks)
            sine_frac = (np.sum(amps ** 2) / 2 / np.mean(frame ** 2)
                         if np.mean(frame ** 2) > 0 else 0.0)
            n_hit = max(n_frames, int(hit_seconds * fs / hop))
            hit_frames = list(frames)
            for i in range(n_frames, n_hit):
                seg = _segment(x, pause_index - i * hop, n)
                hit_frames.append(residual_power(seg, fs, nfft, max_peaks,
                                                 min_sep_hz, range_db)[0])
            levels = [rms_of(pw) for pw in hit_frames]
            k = int(np.argmax(levels))
            if (sine_frac < 0.5 and levels[k] > 2 * rms_of(res_pow)
                    and spectral_flatness(hit_frames[k], fs) > 0.2):
                # The window weights a click at the frame centre more than the
                # rest of the frame, so set the level from the raw samples.
                raw = _segment(x, pause_index - k * hop, n)
                target = min(np.sqrt(np.mean(raw ** 2)), levels[k])
                res_pow = hit_frames[k] * (target / levels[k]) ** 2
                self.hit = True
        self.noise_rms = rms_of(res_pow)
        # Noise envelope at the synthesis resolution (frame length n)
        env = np.sqrt(res_pow)
        env = smooth(env, 4 * 5)                 # ~5 bins at frame resolution
        f_an = np.arange(nfft // 2 + 1) * fs / nfft
        f_syn = np.arange(n // 2 + 1) * fs / n
        self.noise_env = np.interp(f_syn, f_an, env)
        self.res_pow, self.f_an = res_pow, f_an

        # LPC noise (HW6): fit A(z) to the residual's autocorrelation, which
        # is the inverse FFT of its power spectrum (Levinson-Durbin).
        self.noise_model = noise_model
        if noise_model == "lpc":
            r = np.fft.irfft(res_pow)[:lpc_order + 1]
            if r[0] > 0:
                a = solve_toeplitz(r[:lpc_order], r[1:lpc_order + 1])
                self.lpc_a = np.concatenate([[1.0], -a])
            else:
                self.lpc_a = np.array([1.0])
            self._lpc_roots = np.roots(self.lpc_a)
            self._lpc_cache = (1.0, (1.0, self.lpc_a))
            self._zi = np.zeros(len(self.lpc_a) - 1)

        self.use_sines, self.use_noise = use_sines, use_noise
        # Playback controls, changed while the sound is held (see hold.py):
        # pitch ratio (2.0 = one octave up) and the gains of the two parts.
        self.ratio = 1.0
        self.sine_gain = 1.0
        self.noise_gain = 1.0
        self._env_ratio, self._env = 1.0, None
        self.rng = np.random.default_rng(seed)
        self._ola_win = np.sqrt(periodic_hann(n))    # sqrt-Hann, 50% overlap
        self._noise_buf = np.zeros(0)
        self._tail = np.zeros(n // 2)
        self._noise_gain = 1.0
        self._noise_gain = self._calibrate_noise()

        # ---- 3. Level match ----
        # The Hann window weights the middle of the frame, so the model has
        # the level of the sound about half a frame before the pause. When a
        # sound starts or stops inside the frame, that is not what was heard
        # just before the pause. Scale the held sound to the RMS level of the
        # last level_seconds. A boost is limited to max_boost_db: if a sound
        # starts right at the pause, the frame holds mostly the sound before
        # it, and boosting that a lot would make a loud sound of the wrong
        # colour. A held hit (above) keeps its own level.
        self.level_gain = 1.0
        L = min(int(round(level_seconds * fs)), pause_index)
        if L > 0 and not self.hit:
            target = np.sqrt(np.mean(np.asarray(x[pause_index - L:pause_index],
                                                dtype=np.float64) ** 2))
            model = np.sqrt(np.sum(amps ** 2) / 2 * use_sines
                            + self.noise_rms ** 2 * use_noise)
            if model > 0:
                g = np.clip(target / model, 10 ** (-max_cut_db / 20),
                            10 ** (max_boost_db / 20))
                self.level_gain = float(g)
                self.amps = self.amps * g
                self.noise_rms *= g
                self._noise_gain *= g

    # -- noise synthesis by overlap-add of random-phase frames --
    def _shifted_env(self):
        """Noise envelope moved up or down in frequency by self.ratio."""
        if self.ratio == 1.0:
            return self.noise_env
        if self._env is None or self._env_ratio != self.ratio:
            f = np.arange(len(self.noise_env))
            self._env = np.interp(f / self.ratio, f, self.noise_env, right=0.0)
            self._env_ratio = self.ratio
        return self._env

    def _noise_frame(self):
        n = self.n
        spec = self._shifted_env() * (self.rng.standard_normal(n // 2 + 1)
                                 + 1j * self.rng.standard_normal(n // 2 + 1))
        return np.fft.irfft(spec, n) * self._ola_win

    def _next_noise_hop(self):
        h = self.n // 2
        f = self._noise_frame()
        out = self._tail + f[:h]
        self._tail = f[h:].copy()
        return out

    @staticmethod
    def _power_gain(b, a):
        """Output power of b/A(z) for unit-power white noise."""
        imp = np.zeros(8192)
        imp[0] = 1.0
        return float(np.sum(lfilter(b, a, imp) ** 2))

    def _lpc_for_ratio(self):
        """(b, A(z)) with the poles rotated by the pitch ratio, which moves
        the noise spectrum up or down in frequency. Poles moved past the
        Nyquist frequency are dropped, and b keeps the noise as loud as
        at ratio 1."""
        if self._lpc_cache[0] != self.ratio:
            roots = self._lpc_roots
            ang = np.angle(roots) * self.ratio
            keep = np.abs(ang) < np.pi
            a = np.real(np.poly(np.abs(roots[keep]) * np.exp(1j * ang[keep])))
            if not hasattr(self, "_lpc_power"):
                self._lpc_power = self._power_gain([1.0], self.lpc_a)
            b = np.sqrt(self._lpc_power / self._power_gain([1.0], a))
            self._lpc_cache = (self.ratio, (b, a))
        return self._lpc_cache[1]

    def _noise(self, count):
        if self.noise_model == "lpc":
            b, a = self._lpc_for_ratio()
            if len(self._zi) != len(a) - 1:
                self._zi = np.zeros(len(a) - 1)
            out, self._zi = lfilter([b], a, self.rng.standard_normal(count), zi=self._zi)
            return out * self._noise_gain
        while len(self._noise_buf) < count:
            self._noise_buf = np.concatenate([self._noise_buf,
                                              self._next_noise_hop()])
        out, self._noise_buf = self._noise_buf[:count], self._noise_buf[count:]
        return out * self._noise_gain

    def _calibrate_noise(self):
        """Scale so the synthesized noise has the measured residual RMS."""
        state = (self.rng.bit_generator.state, self._tail.copy())
        zi = self._zi.copy() if self.noise_model == "lpc" else None
        test = self._noise(self.fs)
        self.rng.bit_generator.state, self._tail = state[0], state[1]
        if zi is not None:
            self._zi = zi
        self._noise_buf = np.zeros(0)
        rms = np.sqrt(np.mean(test ** 2)) + 1e-12
        return self.noise_rms / rms

    def render(self, count):
        out = np.zeros(count)
        if self.use_sines and len(self.amps):
            t = np.arange(count)
            omega = self.omega * self.ratio
            amps = np.where(omega < np.pi, self.amps, 0.0) * self.sine_gain
            out += (amps[:, None] *
                    np.cos(omega[:, None] * t + self.phase[:, None])).sum(0)
            # Each sine keeps its own running phase, so a change of pitch
            # between blocks continues the waveform without a jump.
            self.phase = np.mod(self.phase + omega * count, 2 * np.pi)
        if self.use_noise:
            noise = self._noise(count)
            if self.noise_gain != 1.0:
                noise = noise * self.noise_gain
            out += noise
        return out


class MultiChannelFreeze:
    """One FreezeModel per channel. x has shape (samples, channels)."""

    def __init__(self, x, fs, pause_index, **kw):
        x = np.atleast_2d(x.T).T
        self.models = [FreezeModel(x[:, c], fs, pause_index, **kw)
                       for c in range(x.shape[1])]

    def render(self, count):
        return np.stack([m.render(count) for m in self.models], axis=1)


# ----------------------------------------------------------------------------
# Offline helper: insert an "audio pause" into a file
# ----------------------------------------------------------------------------

def equal_power_fade(n):
    t = np.linspace(0, 1, n)
    return np.sin(0.5 * np.pi * t), np.cos(0.5 * np.pi * t)   # (in, out)


def pause_offline(x, fs, pause_time, hold_seconds, fade_seconds=0.03, **kw):
    """Return the signal with an audio pause of hold_seconds at pause_time.

    Output = original up to the pause, cross-fade into the frozen sound,
    frozen sound, cross-fade back, original from the pause point onwards.
    """
    x = np.atleast_2d(x.T).T
    p = int(round(pause_time * fs))
    f = max(1, int(round(fade_seconds * fs)))
    hold = int(round(hold_seconds * fs))
    model = MultiChannelFreeze(x, fs, p, **kw)
    frozen = model.render(hold + f)

    fin, fout = equal_power_fade(f)
    head = x[:p]
    # Fade from the original (continuing past p) into the frozen sound
    orig_after = x[p:p + f]
    if len(orig_after) < f:
        orig_after = np.pad(orig_after, ((0, f - len(orig_after)), (0, 0)))
    into = orig_after * fout[:, None] + frozen[:f] * fin[:, None]
    middle = frozen[f:hold]
    # Fade from the frozen sound back into the original from the pause point
    back_orig = x[p:p + f]
    if len(back_orig) < f:
        back_orig = np.pad(back_orig, ((0, f - len(back_orig)), (0, 0)))
    back = frozen[hold:hold + f] * fout[:, None] + back_orig * fin[:, None]
    tail = x[p + f:]
    y = np.concatenate([head, into, middle, back, tail])
    return y, model
