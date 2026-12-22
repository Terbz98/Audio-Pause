"""
Audio Pause - the held sound of one pause.

A Layer holds the sound at one pause point with the Sine + Noise freeze of
freeze.py, and adds what the player's hold bar can change:

  - Sines / noise mix: the gains of the two parts, to hear each on its own.
  - Drum-aware: the sound before the pause is split into tones and drums
    first (hpss.py), and only the tones are held.

It also finds the note at the pause point (musical.py), for the badge on
the spectrogram.
"""

import numpy as np

from audiopause.freeze import MultiChannelFreeze
from audiopause.hpss import SEGMENT, harmonic_part
from audiopause.musical import held_note


class Layer:
    """The held sound of one pause. render(count, mix) gives the next
    samples, shape (count, channels); mix 0 = sines only, 0.5 = both,
    1 = noise only."""

    def __init__(self, x, fs, pause_index, hold_hits=True, drums=False):
        # What this hold was made from, so that Save hold can make it again.
        self.made_from = (x, fs, pause_index, hold_hits, drums)
        self._gains = None           # (sine, noise) gains of the last render
        if drums:
            # Hold only the tones: the freeze (and the note) are made from
            # the harmonic part of the sound just before the pause.
            x, start = harmonic_part(x, fs, pause_index, SEGMENT)
            pause_index -= start
        self.freeze = MultiChannelFreeze(x, fs, pause_index, hold_hits=hold_hits)
        _, self.note = held_note(x, fs, pause_index)

    def render(self, count, mix=0.5):
        new = (min(1.0, 2 * (1 - mix)), min(1.0, 2 * mix))
        old, self._gains = self._gains or new, new
        # When the mix has changed, move to it over this block: a sudden
        # step in the gain would be heard as a click.
        sine_gain, noise_gain = (
            b if a == b else np.linspace(a, b, count) for a, b in zip(old, new))
        for model in self.freeze.models:
            model.sine_gain = sine_gain
            model.noise_gain = noise_gain
        return self.freeze.render(count)

    @property
    def sine_count(self):
        return len(self.freeze.models[0].amps)
