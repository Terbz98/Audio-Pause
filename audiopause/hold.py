"""
Audio Pause - one held sound and what you can do to it while it is held.

A Layer is the sound held at one pause. It uses the Sine + Noise freeze of
freeze.py and adds the player's hold controls:

  - Pitch: shift the held sound by whole semitones. All sine frequencies are
    multiplied by 2^(semitones/12), and the noise envelope is moved up or
    down by the same factor. With "Snap to key" the held note is moved to the
    nearest note of the detected key instead, exactly in tune (0 cents).
  - Sines / noise mix: the gains of the two parts, to hear each on its own.
  - Livelier hold: besides the frame at the pause point, a few earlier frames
    (60 ms apart) are analysed as well, and the held sound slowly cross-fades
    between them, so it moves a little instead of being perfectly static.
    Each earlier frame is scaled to the level of the pause-point frame, so
    only the colour of the sound moves, not its loudness.
  - Fade gain: a layer fades in and out over 30 ms when it is added to or
    removed from a stack of layered holds (no clicks).
  - Drum-aware: the sound before the pause is split into tones and drums
    first (hpss.py), and only the tones are held.
  - LPC noise: the noise part is made by linear prediction (freeze.py).
"""

import threading

import numpy as np

from audiopause.freeze import MultiChannelFreeze
from audiopause.hpss import SEGMENT, harmonic_part
from audiopause.musical import held_note, key_before, note_name

MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
MINOR_STEPS = (0, 2, 3, 5, 7, 8, 10)          # natural minor
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

LIVELY_FRAMES = 4         # the pause point and 3 earlier frames
LIVELY_SPACING = 0.06     # seconds between them
LIVELY_SEGMENT = 0.7      # seconds to cross-fade from one frame to the next
PITCH_GLIDE = 0.05        # seconds for a pitch change to settle
LAYER_FADE = 0.03         # seconds for a layer to fade in or out


def model_rms(m):
    """RMS level a FreezeModel plays at (sines plus noise)."""
    return np.sqrt(np.sum(m.amps ** 2) / 2 + m.noise_rms ** 2)


def scale_of(key):
    """Pitch classes (0 = C) of a key name such as 'A minor'."""
    tonic, mode = key.split()
    steps = MAJOR_STEPS if mode == "major" else MINOR_STEPS
    return {(NAMES.index(tonic) + s) % 12 for s in steps}


def snap_shift(f0, semitones, key):
    """Shift in semitones (not always whole) that moves note f0, raised by
    `semitones`, onto the nearest note of `key`, exactly in tune."""
    m0 = 69 + 12 * np.log2(f0 / 440.0)
    want = m0 + semitones
    pcs = scale_of(key)
    notes = [n for n in range(int(round(want)) - 2, int(round(want)) + 3)
             if n % 12 in pcs]
    return min(notes, key=lambda n: abs(n - want)) - m0


class Layer:
    """The held sound of one pause. render(count, controls) gives the next
    samples, shape (count, channels). `controls` has the attributes pitch
    (semitones), snap (bool) and mix (0 = sines only, 0.5 = both, 1 = noise
    only)."""

    def __init__(self, x, fs, pause_index, hold_hits=True, lively=False,
                 noise_model="envelope", drums=False):
        self.fs = fs
        self.key, _ = key_before(x, fs, pause_index)
        if drums:
            # Hold only the tones: the freezes (and the note) are made from
            # the harmonic part of the sound just before the pause.
            seconds = SEGMENT + LIVELY_FRAMES * LIVELY_SPACING
            x, start = harmonic_part(x, fs, pause_index, seconds)
            pause_index -= start
        self.src, self.src_index = x, pause_index
        self.freeze_kw = dict(hold_hits=hold_hits, noise_model=noise_model)
        self.variants = [MultiChannelFreeze(x, fs, pause_index, **self.freeze_kw)]
        self.weights = np.array([1.0])
        self.f0, _ = held_note(x, fs, pause_index)
        self.shift = 0.0              # semitones applied right now
        self.ratio = 1.0
        self.gain, self.target = 1.0, 1.0
        self.t = 0                    # samples rendered so far
        self.lively = False
        self._building = False
        self.set_lively(lively)

    # ---- livelier hold ----
    def set_lively(self, on):
        self.lively = on
        if on and not self._building and len(self.variants) == 1:
            self._building = True
            threading.Thread(target=self._build_variants, daemon=True).start()

    def _build_variants(self):
        # Analysed in the background, so the pause itself is not delayed.
        main = self.variants[0].models
        for j in range(1, LIVELY_FRAMES):
            p = self.src_index - int(j * LIVELY_SPACING * self.fs)
            if p <= 0:
                break
            v = MultiChannelFreeze(self.src, self.fs, p, **self.freeze_kw)
            for m, m0 in zip(v.models, main):
                g = model_rms(m0) / model_rms(m) if model_rms(m) > 0 else 0.0
                m.amps = m.amps * g
                m.noise_rms *= g
                m._noise_gain *= g
            self.variants.append(v)

    def _target_weights(self, m):
        """Weights of the m frames: ping-pong 0, 1, ..., m-1, ..., 1, 0 with
        a smooth cross-fade between neighbours."""
        w = np.zeros(m)
        if not self.lively or m == 1:
            w[0] = 1.0
            return w
        path = list(range(m)) + list(range(m - 2, 0, -1))
        u = self.t / (LIVELY_SEGMENT * self.fs)
        i = int(u) % len(path)
        frac = u - int(u)
        frac = frac * frac * (3 - 2 * frac)            # smoothstep
        w[path[i]] += 1 - frac
        w[path[(i + 1) % len(path)]] += frac
        return w

    # ---- note shown in the window ----
    def note_now(self):
        """(held note, note after the pitch shift or None)."""
        if not self.f0:
            return None, None
        before = note_name(self.f0)
        if abs(self.shift) < 1e-6:
            return before, None
        return before, note_name(self.f0 * 2 ** (self.shift / 12))

    # ---- synthesis ----
    def render(self, count, controls):
        fs = self.fs
        # Pitch: target shift, then a short glide towards it
        if controls.snap and self.f0 and self.key:
            target = snap_shift(self.f0, controls.pitch, self.key)
        else:
            target = float(controls.pitch)
        a = min(1.0, count / (PITCH_GLIDE * fs))
        self.shift += (target - self.shift) * a
        if abs(target - self.shift) < 1e-3:
            self.shift = target
        ratio = 2 ** (self.shift / 12)
        sine_gain = min(1.0, 2 * (1 - controls.mix))
        noise_gain = min(1.0, 2 * controls.mix)

        variants = list(self.variants)                 # may grow in a thread
        m = len(variants)
        if len(self.weights) < m:
            self.weights = np.concatenate([self.weights, np.zeros(m - len(self.weights))])
        # Move the weights towards the schedule (at most a full swap in 0.3 s)
        step = count / (0.3 * fs)
        self.weights += np.clip(self._target_weights(m) - self.weights, -step, step)
        self.weights = np.clip(self.weights, 0, None)
        self.weights /= self.weights.sum()

        out = None
        for v, w in zip(variants, self.weights):
            if w < 1e-4:
                continue
            for model in v.models:
                model.ratio = ratio
                model.sine_gain = sine_gain
                model.noise_gain = noise_gain
            part = v.render(count) * np.sqrt(w)        # equal-power mix
            out = part if out is None else out + part
        self.t += count

        # Layer fade
        if self.gain != self.target or self.gain != 1.0:
            step = count / (LAYER_FADE * fs)
            new = self.gain + np.clip(self.target - self.gain, -step, step)
            out = out * np.linspace(self.gain, new, count)[:, None]
            self.gain = new
        return out

    @property
    def done(self):
        """Faded out completely; can be removed."""
        return self.target == 0.0 and self.gain == 0.0

    @property
    def sine_count(self):
        return len(self.variants[0].models[0].amps)
