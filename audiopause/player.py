"""
Audio Pause - live player.

Press Rec and make a sound; press Stop rec (or the space bar) and the
last instant of the recording is held until you press Stop (silence) or
Play (replays the recording). Or open a sound file and press Play.
Press Pause (or the space bar):
  - "Sustain on pause" ON : the sound sustains (Sine + Noise freeze) until you
                       press Play again, then playback continues from the
                       pause point.
  - "Sustain on pause" OFF: an ordinary pause (the sound just stops).
  - "Hold hits" ON   : if you pause just after a click or drum hit, the hit
                       is held as a hiss at its own loudness instead of
                       fading to (almost) silence.
Speed below 1.0 plays in slow motion with the same Sine + Noise model
(pitch stays the same). Under the waveform is the spectrogram of the whole
sound (the opened file or the recording), with the play position on it.
While paused, a badge on the spectrogram shows the note at the pause point and
the key of the last 10 s before it (see musical.py). The hold bar under Play
changes the held sound (see hold.py): how much of it covers the sound, the
sines / noise mix, its pitch (optionally snapped to the key), layering several
holds, a livelier hold that moves a little, holding only the tones of
music with drums (Drum-aware) and making the noise part by linear prediction
(LPC noise). Save hold... writes 5 s of the held sound to a WAV file.
Live listens to the microphone: Space holds what it hears now, Space again
lets it go.

Run from the Final Project folder:
  .venv/bin/python -m audiopause.player [file.wav]
"""

import os
import sys
import threading
from types import SimpleNamespace
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import numpy as np
import sounddevice as sd
import soundfile as sf

from audiopause.hold import Layer
from audiopause.musical import held_note, key_before
from audiopause.slowmo import MultiChannelSlowMotion, choose_slowmo_frame_seconds

BLOCK = 512            # samples per audio callback
FADE_SECONDS = 0.03    # cross-fade between the original and the frozen sound
LIVE_SECONDS = 10.0    # live mode keeps this much of the microphone
SAVE_SECONDS = 5.0     # length of a saved held sound


class Engine:
    """Audio side. Runs the sounddevice callback; the GUI only calls the
    public methods below."""

    def __init__(self):
        self.x = None
        self.fs = 44100
        self.pos = 0                 # read position in the file (samples)
        self.state = "stopped"       # stopped | playing | frozen | paused
        self.freeze = None           # hold.Layer while frozen
        self.layers = []             # earlier holds still sounding (Layer holds)
        self.layering = False
        self.lively = False
        self.pitch = 0               # semitones, for the held sound
        self.snap = False            # snap the held note to the detected key
        self.mix = 0.5               # 0 = sines only, 0.5 = both, 1 = noise only
        self.hold_amount = 1.0       # 1 = full hold; below 1 the sound goes on
        self._amount_now = 1.0       #   underneath at (1 - amount)
        self._limit = 1.0            # gain of the output limiter
        self.fade = None             # (kind, index, length) during a cross-fade
        self.audio_pause = True
        self.hold_hits = True
        self.noise_model = "envelope"  # or "lpc" (noise part by linear prediction)
        self.drums = False           # drum-aware: hold only the tones
        self.resume_pos = 0
        self.speed = 1.0             # < 1: slow motion
        self.slow = None             # MultiChannelSlowMotion while slowed
        self.src_fade = None         # (index, length, old source) when the speed
                                     # switches between original and slow motion
        self.slow_frame = 0.05       # slow-motion frame length for this sound
        self.lock = threading.Lock()
        self.stream = None
        self.in_stream = None
        self.recording = False
        self.rec_blocks = []
        self.rec_fs = 44100
        self.live = False            # live microphone mode
        self.live_buf = None         # the last LIVE_SECONDS of the microphone
        self.monitor = False         # play the microphone through (headphones!)

    def new_layer(self, x, fs, p, lively=None):
        """The held sound at sample p of x, with the current settings."""
        return Layer(x, fs, p, hold_hits=self.hold_hits,
                     lively=self.lively if lively is None else lively,
                     noise_model=self.noise_model, drums=self.drums)

    def held_sound(self, seconds=SAVE_SECONDS):
        """`seconds` of the sound held right now, with the hold bar's pitch,
        mix and livelier setting, as (samples, fs) for saving; None when
        nothing is held. It is made again from the same pause point, so the
        sound that is playing is not disturbed."""
        with self.lock:
            if self.freeze is None or self.state not in ("frozen", "live"):
                return None
            x, fs, p = self.x, self.fs, self.resume_pos
            controls = SimpleNamespace(pitch=self.pitch, snap=self.snap, mix=self.mix)
            lively = self.lively
        layer = self.new_layer(x, fs, p, lively=False)
        if lively:
            layer.lively = True
            layer._build_variants()            # here, not in a thread
        n = int(seconds * fs)
        y = np.concatenate([layer.render(min(4096, n - i), controls)
                            for i in range(0, n, 4096)])
        f = int(0.01 * fs)                     # 10 ms fade in and out
        ramp = np.sin(0.5 * np.pi * np.linspace(0, 1, f))[:, None]
        y[:f] *= ramp
        y[-f:] *= ramp[::-1]
        peak = np.abs(y).max()
        return (y * 0.99 / peak if peak > 0.99 else y), fs

    # ---------------- live microphone ----------------
    def live_start(self):
        """Live mode: listen to the microphone; live_hold() holds what is
        sounding right now, live_release() lets it go."""
        self.stop_stream()
        fs = int(sd.query_devices(kind="input")["default_samplerate"])
        with self.lock:
            self.state = "live"
            self.fs = fs
            self.freeze = None
            self.layers = []
            self.fade = None
            self.slow = None
            self.src_fade = None
            self.live_buf = np.zeros(int(LIVE_SECONDS * fs))
            self.live_idx = 0              # next write position in live_buf
            self.live_filled = 0           # samples written so far (up to the size)
            self.live = True
        self.stream = sd.Stream(samplerate=fs, blocksize=BLOCK, channels=(1, 1),
                                callback=self._live_callback)
        self.stream.start()

    def _live_snapshot(self):
        """The microphone so far (at most LIVE_SECONDS), oldest first."""
        b, i = self.live_buf, self.live_idx
        x = np.concatenate([b[i:], b[:i]])
        return x[len(x) - self.live_filled:]

    def _live_callback(self, indata, outdata, frames, time, status):
        with self.lock:
            outdata[:] = self._live_render(indata[:, 0].astype(np.float64))

    def _live_render(self, mic):
        n, b = len(mic), self.live_buf
        i = self.live_idx
        first = min(n, len(b) - i)                 # ring buffer write
        b[i:i + first] = mic[:first]
        b[:n - first] = mic[first:]
        self.live_idx = (i + n) % len(b)
        self.live_filled = min(len(b), self.live_filled + n)
        out = np.zeros((n, 1))
        held = 0.0
        for layer in self.layers:
            out = out + layer.render(n, self)
            held = max(held, layer.gain)
        self.layers = [layer for layer in self.layers if not layer.done]
        if self.monitor:                           # the hold covers the mic
            out = out + mic[:, None] * (1.0 - held)
        return self._limiter(out)

    def live_hold(self):
        """Hold what the microphone is sounding right now."""
        with self.lock:
            if not self.live or self.live_filled < 0.1 * self.fs:
                return
            x = self._live_snapshot()[:, None]
            fs = self.fs
        layer = self.new_layer(x, fs, len(x))      # analysis outside the lock
        layer.gain, layer.target = 0.0, 1.0        # 30 ms fade in
        with self.lock:
            if not self.live:
                return
            if self.freeze is not None and not self.layering:
                self.freeze.target = 0.0           # the previous hold fades out
            self.layers.append(layer)
            playing = [l for l in self.layers if l.target > 0]
            for old in playing[:-5]:               # at most 4 layers + this one
                old.target = 0.0
            self.freeze = layer
            self.x, self.resume_pos, self.pos = x, len(x), len(x)

    def live_release(self):
        """Let the held sound go (with Layer holds on it keeps sounding as a
        layer, and the next hold is added on top)."""
        with self.lock:
            if self.freeze is not None and not self.layering:
                self.freeze.target = 0.0
            self.freeze = None

    def live_silence(self):
        """Fade out every held sound and keep listening."""
        with self.lock:
            for layer in self.layers:
                layer.target = 0.0
            self.freeze = None

    def live_stop(self):
        """End live mode. The last LIVE_SECONDS of the microphone become the
        current sound, so it can be played, paused and saved like a file.
        Returns that sound's length in seconds."""
        self.stop_stream()
        with self.lock:
            self.live = False
            x = self._live_snapshot()[:, None]
            if len(x) == 0:
                x = np.zeros((1, 1))
            self.x = x
            self.pos = self.resume_pos = 0
            self.state = "stopped"
            self.freeze = None
            self.layers = []
            self.fade = None
        self.slow_frame = choose_slowmo_frame_seconds(x[:, 0], self.fs)
        self._start_output(self.fs, 1)
        return len(x) / self.fs

    # ---------------- file ----------------
    def load(self, path):
        x, fs = sf.read(path, always_2d=True, dtype="float32")
        x = x.astype(np.float64)
        slow_frame = choose_slowmo_frame_seconds(x.mean(axis=1), fs)
        self.stop_stream()
        with self.lock:
            self.live = False
            self.x = x
            self.fs = fs
            self.pos = 0
            self.resume_pos = 0
            self.state = "stopped"
            self.freeze = None
            self.layers = []
            self.fade = None
            self.slow = None
            self.src_fade = None
            self.slow_frame = slow_frame
        self._start_output(fs, x.shape[1])

    def _start_output(self, fs, channels):
        self.stream = sd.OutputStream(samplerate=fs, channels=channels,
                                      blocksize=BLOCK, callback=self._callback)
        self.stream.start()

    def stop_stream(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    # ---------------- microphone ----------------
    def record_start(self):
        """Start recording from the microphone. Playback is stopped first so
        the speakers do not feed back into the microphone."""
        self.stop_stream()
        with self.lock:
            self.live = False
            self.state = "stopped"
            self.freeze = None
            self.layers = []
            self.fade = None
            self.slow = None
            self.src_fade = None
        self.rec_fs = int(sd.query_devices(kind="input")["default_samplerate"])
        self.rec_blocks = []
        self.in_stream = sd.InputStream(samplerate=self.rec_fs, channels=1,
                                        blocksize=BLOCK, callback=self._in_callback)
        self.in_stream.start()
        self.recording = True

    def _in_callback(self, indata, frames, time, status):
        self.rec_blocks.append(indata.copy())

    def recorded_seconds(self):
        return sum(len(b) for b in self.rec_blocks) / self.rec_fs if self.recording else 0.0

    def record_stop(self):
        """Stop recording. The last instant of the recording is held (Audio
        Pause) until Play (replays the recording) or Stop is pressed.
        Returns the peak level of the recording (0 means nothing came in)."""
        self.in_stream.stop()
        self.in_stream.close()
        self.in_stream = None
        self.recording = False
        x = (np.concatenate(self.rec_blocks) if self.rec_blocks
             else np.zeros((1, 1))).astype(np.float64)
        return self.finish_recording(x, self.rec_fs)

    def finish_recording(self, x, fs):
        slow_frame = choose_slowmo_frame_seconds(x.mean(axis=1), fs)
        with self.lock:
            self.x, self.fs = x, fs
            self.pos = len(x)
            self.resume_pos = len(x)
            self.state = "stopped"
            self.freeze = None
            self.fade = None
            self.slow = None
            self.src_fade = None
            self.slow_frame = slow_frame
            use_freeze = self.audio_pause
        if use_freeze and len(x) > 0.1 * fs:
            model = self.new_layer(x, fs, len(x))
            with self.lock:
                self.freeze = model
                # fade from the (silent) end of the recording into the hold
                self.fade = ("into_freeze", 0, self._fade_len())
                self.state = "frozen"
        self._start_output(fs, x.shape[1])
        return float(np.abs(x).max())

    def stop(self):
        """Silence everything (also ends a held sound); Play starts again
        from the beginning."""
        with self.lock:
            if self.x is None:
                return
            self.state = "stopped"
            self.freeze = None
            self.layers = []
            self.fade = None
            self.slow = None
            self.src_fade = None
            self.pos = 0
            self.resume_pos = 0

    def clear_layers(self):
        """Fade out the earlier holds (Layer holds)."""
        with self.lock:
            for layer in self.layers:
                layer.target = 0.0

    def set_lively(self, on):
        with self.lock:
            self.lively = on
            if self.freeze is not None:
                self.freeze.set_lively(on)

    # ---------------- controls ----------------
    def _new_slow(self, start):
        return MultiChannelSlowMotion(self.x, self.fs, start, self.speed,
                                      frame_seconds=self.slow_frame)

    def play(self):
        with self.lock:
            if self.x is None:
                return
            if self.state == "frozen" and self.layering:
                # Keep the held sound going as a layer under the playback.
                layer = self.freeze
                layer.gain = min(layer.gain, self._amount_now)
                layer.target = 1.0
                self.layers.append(layer)
                for old in self.layers[:-4]:          # at most 4 layers
                    old.target = 0.0
                self.freeze = None
                self.fade = (("fade_in", 0, self._fade_len())
                             if self._amount_now >= 1 else None)
            elif self.state == "frozen":
                self.fade = ("out_of_freeze", 0, self._fade_len())
            elif self.state == "paused":
                self.fade = ("fade_in", 0, self._fade_len())
            if self.pos >= len(self.x):
                self.pos = 0
            self.src_fade = None
            self.slow = self._new_slow(self.pos) if self.speed < 1 else None
            self.state = "playing"

    def set_speed(self, speed):
        """1.0 = the original; below 1 = slow motion (Sine + Noise)."""
        with self.lock:
            self.speed = speed = float(speed)
            if self.x is None or self.state != "playing":
                return              # used the next time Play is pressed
            L = self._fade_len()
            if speed < 1 and self.slow is None:
                self.slow = self._new_slow(self.pos)
                self.src_fade = (0, L, "orig")
            elif speed < 1:
                self.slow.set_speed(speed)
            elif self.slow is not None:
                self.pos = int(self.slow.pos)
                self.src_fade = (0, L, self.slow)
                self.slow = None

    def pause(self):
        if self.x is None:
            return
        with self.lock:
            if self.state != "playing":
                return
            p = self.pos
            use_freeze = self.audio_pause
        if use_freeze:
            # Analysis takes a few ms; do it outside the lock.
            model = self.new_layer(self.x, self.fs, p)
            with self.lock:
                if self.state != "playing":
                    return
                # Playback moved on while we analysed; advance the frozen
                # sines by the same amount so their phase matches the
                # original at the current position.
                if self.pos > p and self.slow is None:
                    model.render(self.pos - p, self)
                self.freeze = model
                # The pause takes effect at the current position: cross-fade
                # from what is playing into the frozen sound, and resume
                # later from p.
                self.fade = ("into_freeze", 0, self._fade_len())
                self.resume_pos = p
                self.state = "frozen"
        else:
            with self.lock:
                self.fade = ("fade_out", 0, self._fade_len())
                self.resume_pos = self.pos
                self.state = "paused"

    def seek(self, fraction):
        with self.lock:
            if self.x is None:
                return
            self.pos = int(fraction * len(self.x))
            if self.state in ("frozen", "paused"):
                self.resume_pos = self.pos
            elif self.state == "playing" and self.slow is not None:
                self.slow = self._new_slow(self.pos)
                self.src_fade = None

    def position(self):
        if self.x is None:
            return 0.0, 0.0
        return self.pos / self.fs, len(self.x) / self.fs

    def _fade_len(self):
        return max(1, int(FADE_SECONDS * self.fs))

    # ---------------- audio callback ----------------
    def _original(self, start, count):
        out = np.zeros((count, self.x.shape[1]))
        seg = self.x[start:start + count]
        out[:len(seg)] = seg
        return out

    def _source(self, src, count):
        if isinstance(src, str):                  # "orig": the file itself
            out = self._original(self.pos, count)
            self.pos += count
            return out
        return src.render(count)                  # slow motion

    def _moving(self, count):
        """The next samples of what is playing: the original, or slow motion,
        with a cross-fade when the speed has just switched between them."""
        cur = self.slow if self.slow is not None else "orig"
        if self.src_fade is None:
            out = self._source(cur, count)
        else:
            i, L, old = self.src_fade
            g = gains(i, count, L)
            new = self._source(cur, count)
            prev = self._source(old, count)
            out = prev * (1 - g)[:, None] + new * g[:, None]
            self.src_fade = None if i + count >= L else (i + count, L, old)
        if self.slow is not None and (self.src_fade is None
                                      or not isinstance(self.src_fade[2], str)):
            self.pos = int(self.slow.pos)
        return out

    def _end_motion(self):
        self.slow = None
        self.src_fade = None

    def _callback(self, outdata, frames, time, status):
        with self.lock:
            outdata[:] = self._render(frames)

    def _render(self, frames):
        if self.x is None:
            return np.zeros((frames, outdata_channels(self)))
        out = self._render_main(frames)
        # Earlier holds (Layer holds) sound on top of everything else.
        for layer in self.layers:
            out = out + layer.render(frames, self)
        self.layers = [layer for layer in self.layers if not layer.done]
        return self._limiter(out)

    def _limiter(self, out):
        """Keep the sum of layers below full scale: the gain drops at once
        when a block would clip, and comes back up over about a second."""
        peak = np.abs(out).max() if out.size else 0.0
        # Only when the sum would really clip: a file that peaks at full
        # scale plays untouched.
        need = 0.98 / peak if peak > 1.0 else 1.0
        new = min(need, self._limit + len(out) / self.fs)
        g = np.linspace(self._limit, new, len(out)) if new != self._limit else new
        g = np.minimum(g, need)
        self._limit = new
        return out * (g[:, None] if np.ndim(g) else g)

    def _render_main(self, frames):
        if self.state == "stopped":
            return np.zeros((frames, self.x.shape[1]))
        fade = self.fade
        if self.state == "playing":
            out = self._moving(frames)
            if fade and fade[0] == "out_of_freeze":
                kind, i, L = fade
                g = gains(i, frames, L)
                a = self._amount_now
                frozen = self.freeze.render(frames, self)
                wet = (a * (1 - g))[:, None]
                out = frozen * wet + out * (1 - wet)
                self._advance_fade(frames)
                if self.fade is None:
                    self.freeze = None
            elif fade and fade[0] == "fade_in":
                g = gains(fade[1], frames, fade[2])
                out = out * g[:, None]
                self._advance_fade(frames)
            if self.pos >= len(self.x):
                self.state = "stopped"
                self.pos = len(self.x)
                self._end_motion()
            return out
        if self.state == "frozen":
            frozen = self.freeze.render(frames, self)
            # Hold amount, ramped over the block so a change makes no click
            a = np.linspace(self._amount_now, self.hold_amount, frames)
            self._amount_now = self.hold_amount
            if fade and fade[0] == "into_freeze":
                wet = gains(fade[1], frames, fade[2]) * a
                moving = self._moving(frames)
                out = moving * (1 - wet)[:, None] + frozen * wet[:, None]
                self._advance_fade(frames)
                if self.fade is None and self.hold_amount >= 1:
                    # Full hold: time stops, Play continues from the pause.
                    self.pos = self.resume_pos
                    self._end_motion()
                return out
            if a.min() < 1:
                # The sound goes on underneath the hold.
                moving = self._moving(frames)
                if self.pos >= len(self.x):
                    self.pos = len(self.x)
                    self._end_motion()
                return moving * (1 - a)[:, None] + frozen * a[:, None]
            return frozen
        if self.state == "paused":
            if fade and fade[0] == "fade_out":
                g = 1 - gains(fade[1], frames, fade[2])
                out = self._moving(frames) * g[:, None]
                self._advance_fade(frames)
                if self.fade is None:
                    self.pos = self.resume_pos
                    self._end_motion()
                return out
            return np.zeros((frames, self.x.shape[1]))
        return np.zeros((frames, self.x.shape[1]))

    def _advance_fade(self, frames):
        kind, i, L = self.fade
        i += frames
        self.fade = None if i >= L else (kind, i, L)


def outdata_channels(engine):
    return engine.x.shape[1] if engine.x is not None else 1


def gains(start, count, length):
    """Equal-power fade-in gain for samples start..start+count of a fade."""
    t = np.clip((np.arange(start, start + count)) / length, 0, 1)
    return np.sin(0.5 * np.pi * t)


def spectrogram_image(x, fs, width, height, f_max=8000.0, range_db=80.0):
    """Spectrogram of the whole sound as an RGB image (height, width, 3):
    one column per pixel across the sound, 0 Hz at the bottom, up to f_max
    (or fs/2) at the top, the loudest point of the sound at full colour."""
    nfft = int(2 ** round(np.log2(0.03 * fs)))           # ~30 ms frames
    win = np.hanning(nfft)
    xp = np.pad(x, (nfft // 2, nfft // 2))
    centres = np.linspace(0, len(x) - 1, width).astype(int)
    frames = np.stack([xp[c:c + nfft] for c in centres]) * win
    mag_db = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-12)
    f_top = min(f_max, fs / 2)
    rows = np.linspace(f_top, 0, height)                 # top row = f_top
    bins = np.clip(np.round(rows / fs * nfft).astype(int), 0, nfft // 2)
    db = mag_db[:, bins].T                               # (height, width)
    v = np.clip((db - (db.max() - range_db)) / range_db, 0, 1)
    return SPEC_LUT[(v * 255).astype(int)]


# viridis-like colour map (dark blue -> teal -> green -> yellow), starting
# from the window's dark slate so quiet parts blend into the background
_stops = np.array([[20, 26, 33], [59, 82, 139], [33, 145, 140],
                   [94, 201, 98], [253, 231, 37]], dtype=float)
SPEC_LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, 5), _stops[:, c])
                     for c in range(3)], axis=1).astype(np.uint8)


class FileSpectrogram:
    """Spectrogram of the opened file or the last recording on a tk canvas.
    The App draws the play position over it, as on the waveform."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.photo = None
        self.x, self.fs = None, None
        self.item = canvas.create_image(0, 0, anchor="nw")
        canvas.bind("<Configure>", lambda e: self.draw())

    def set_signal(self, x, fs):
        self.x, self.fs = (None, None) if x is None else (x.mean(axis=1), fs)
        self.draw()

    def draw(self, message=None):
        c = self.canvas
        c.delete("axis")
        w, h = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
        if self.x is None or message:
            self.photo = None
            c.itemconfig(self.item, image="")
            c.create_text(w / 2, h / 2, fill="#888", tags="axis",
                          text=message or "Spectrogram of the opened file or recording")
            return
        img = spectrogram_image(self.x, self.fs, w, h)
        self.photo = tk.PhotoImage(data=b"P6 %d %d 255 " % (w, h) + img.tobytes(),
                                   format="PPM")
        c.itemconfig(self.item, image=self.photo)
        top = min(8000, self.fs // 2)
        for y, anchor, text in ((2, "nw", f"{top / 1000:g} kHz"), (h - 2, "sw", "0 Hz")):
            c.create_text(4, y, anchor=anchor, fill="#ddd", font=("Helvetica", 9),
                          text=text, tags="axis")


# ---- Slate and sage: blue-grey, one sage-green accent for the held sound ----
BG = "#232a33"          # window
PANEL = "#2a323d"       # hold bar
BTN = "#323c48"         # pill buttons and chips
BTN_HOVER = "#3d4856"
CHIP_ON = "#2f4a3c"     # a chip that is switched on
TRACK = "#3a4552"       # empty part of a slider
DIM = "#64717f"         # slider fill while nothing is held
TEXT = "#e3e7ec"
MUTED = "#8d99a6"
ACCENT = "#8cc7a1"      # play button, play line while held, slider fill
ACCENT_HOVER = "#a3d4b4"
ACCENT_TEXT = "#16251c"
REC = "#e07a6f"
WAVE = "#c9d3dd"
SPEC_BG = "#141a21"
UI_FONT = ("Helvetica Neue", 12)
SMALL_FONT = ("Helvetica Neue", 11)
TAG_FONT = ("Helvetica Neue", 11, "bold")
MONO_FONT = ("Menlo", 13)


def rounded_rect(canvas, x0, y0, x1, y1, r, **kw):
    """A rectangle with rounded corners (a smoothed polygon)."""
    r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
           x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return canvas.create_polygon(pts, smooth=True, **kw)


class Pill(tk.Canvas):
    """A rounded button. (tk.Button on macOS ignores colours, so buttons are
    drawn on a canvas.)"""

    def __init__(self, parent, text, command, fill=BTN, fg=TEXT, hover=BTN_HOVER,
                 font=UI_FONT, padx=12, height=28):
        self.parent_bg = parent.cget("bg")
        super().__init__(parent, height=height, bg=self.parent_bg,
                         highlightthickness=0, cursor="hand2")
        self.command, self.fill, self.fg, self.hover = command, fill, fg, hover
        self.font, self.padx, self.h = tkfont.Font(font=font), padx, height
        self.text, self.hovered = text, False
        self.bind("<Button-1>", lambda e: self.click())
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self.set_text(text)

    def click(self):
        self.command()

    def _hover(self, on):
        self.hovered = on
        self._draw()

    def set_text(self, text):
        self.text = text
        self.config(width=self.font.measure(text) + 2 * self.padx)
        self._draw()

    def colours(self):
        return (self.hover if self.hovered else self.fill), self.fg

    def _draw(self):
        self.delete("all")
        w = self.font.measure(self.text) + 2 * self.padx
        fill, fg = self.colours()
        rounded_rect(self, 0, 0, w, self.h, self.h / 2, fill=fill, outline="")
        self.create_text(w / 2, self.h / 2, text=self.text, fill=fg, font=self.font)


class Toggle(Pill):
    """An on/off chip: green when on."""

    def __init__(self, parent, text, value, command, **kw):
        self.value = value
        super().__init__(parent, text, command, **kw)

    def click(self):
        self._flip()

    def _flip(self, event=None):
        self.value = not self.value
        self._draw()
        self.command(self.value)

    def colours(self):
        if self.value:
            return CHIP_ON, ACCENT
        return (self.hover if self.hovered else self.fill), MUTED


class RoundButton(tk.Canvas):
    """A round button with a drawn symbol: 'play', 'pause' or 'stop'."""

    def __init__(self, parent, symbol, command, size=40, fill=ACCENT, fg=ACCENT_TEXT,
                 hover=ACCENT_HOVER):
        super().__init__(parent, width=size, height=size, bg=parent.cget("bg"),
                         highlightthickness=0, cursor="hand2")
        self.size, self.symbol, self.command = size, symbol, command
        self.fill, self.fg, self.hover, self.hovered = fill, fg, hover, False
        self.bind("<Button-1>", lambda e: self.command())
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))
        self._draw()

    def _hover(self, on):
        self.hovered = on
        self._draw()

    def set_symbol(self, symbol):
        if symbol != self.symbol:
            self.symbol = symbol
            self._draw()

    def _draw(self):
        self.delete("all")
        d, c = self.size, self.size / 2
        self.create_oval(1, 1, d - 1, d - 1, outline="",
                         fill=self.hover if self.hovered else self.fill)
        u = d * 0.16                                  # half the symbol size
        if self.symbol == "play":
            self.create_polygon(c - u * 0.8, c - u * 1.1, c - u * 0.8, c + u * 1.1,
                                c + u * 1.2, c, fill=self.fg, outline="")
        elif self.symbol == "pause":
            for x in (c - u * 0.75, c + u * 0.25):
                self.create_rectangle(x, c - u, x + u * 0.5, c + u, fill=self.fg, outline="")
        else:                                         # stop
            self.create_rectangle(c - u * 0.8, c - u * 0.8, c + u * 0.8, c + u * 0.8,
                                  fill=self.fg, outline="")


class Slider(tk.Canvas):
    """A thin slider from lo to hi in steps of step. The fill is the accent
    colour while active, grey otherwise."""

    def __init__(self, parent, lo, hi, step, value, command, width=150):
        super().__init__(parent, width=width, height=22, bg=parent.cget("bg"),
                         highlightthickness=0, cursor="hand2")
        self.lo, self.hi, self.step, self.command = lo, hi, step, command
        self.value, self.active = value, True
        self.bind("<Button-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Configure>", lambda e: self._draw())

    def set_active(self, on):
        if on != self.active:
            self.active = on
            self._draw()

    def _drag(self, event):
        w = max(self.winfo_width() - 16, 1)
        v = self.lo + (event.x - 8) / w * (self.hi - self.lo)
        v = round(round(v / self.step) * self.step, 2)
        v = min(max(v, self.lo), self.hi)
        if v != self.value:
            self.value = v
            self._draw()
            self.command(v)

    def _draw(self):
        self.delete("all")
        w = self.winfo_width()
        x = 8 + (self.value - self.lo) / (self.hi - self.lo) * (w - 16)
        self.create_line(8, 11, w - 8, 11, fill=TRACK, width=4, capstyle="round")
        self.create_line(8, 11, x, 11, fill=ACCENT if self.active else DIM, width=4,
                         capstyle="round")
        self.create_oval(x - 7, 4, x + 7, 18, fill=TEXT, outline="")


class Panel(tk.Canvas):
    """A rounded panel. Put widgets in panel.inner (a Frame); the panel
    takes their height."""

    def __init__(self, parent, fill=PANEL, radius=12, pad=12):
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0, height=10)
        self.fill, self.radius, self.pad = fill, radius, pad
        self.inner = tk.Frame(self, bg=fill)
        self.item = self.create_window(pad, pad, anchor="nw", window=self.inner)
        self.bind("<Configure>", lambda e: self._draw())
        self.inner.bind("<Configure>", lambda e: self._fit())
        # The inner frame may not get a <Configure> while the panel is still
        # too small to show it, so also fit once the window is built.
        self.after_idle(self._fit)

    def _fit(self):
        h = self.inner.winfo_reqheight() + 2 * self.pad
        if int(self.cget("height")) != h:
            self.config(height=h)

    def _draw(self):
        self.delete("bg")
        w, h = self.winfo_width(), self.winfo_height()
        rounded_rect(self, 0, 0, w, h, self.radius, fill=self.fill, outline="", tags="bg")
        self.tag_lower("bg")
        self.itemconfig(self.item, width=max(w - 2 * self.pad, 1))


class App:
    def __init__(self, root, path=None):
        self.root = root
        self.engine = Engine()
        root.title("Audio Pause")
        root.geometry("840x600")
        root.minsize(800, 520)
        root.configure(bg=BG)

        # ---- top: open / record and the sound's name ----
        top = tk.Frame(root, bg=BG, padx=16, pady=12)
        top.pack(fill="x")
        Pill(top, "Open…", self.open).pack(side="left")
        self.rec_btn = Pill(top, "● Rec", self.record, fg=REC)
        self.rec_btn.pack(side="left", padx=(8, 0))
        self.live_btn = Pill(top, "◉ Live", self.live, fg=REC)
        self.live_btn.pack(side="left", padx=(8, 0))
        Toggle(top, "Hear mic", False, self.on_monitor).pack(side="left", padx=(6, 0))
        Pill(top, "Save hold…", self.save_hold).pack(side="right")
        self.file_label = tk.Label(top, text="No file", anchor="w", bg=BG, fg=MUTED,
                                   font=UI_FONT)
        self.file_label.pack(side="left", padx=12, fill="x", expand=True)
        self.sound_name = "sound"

        # ---- the sound: waveform and spectrogram ----
        self.canvas = tk.Canvas(root, height=80, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="x", padx=16)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Configure>", lambda e: self.draw_wave())
        self.spec_canvas = tk.Canvas(root, height=170, bg=SPEC_BG, highlightthickness=0)
        self.spec_canvas.bind("<Button-1>", self.on_click)
        self.spec = FileSpectrogram(self.spec_canvas)
        self.badge_text = ""       # note and key, drawn on the spectrogram
        self.status_note = ""      # a short message shown instead of the status
        self.music_for = None      # (sound, pause index, ...) the badge was made for

        # Packed from the bottom first, so the spectrogram takes the rest of
        # the window when it is resized.
        status_row = tk.Frame(root, bg=BG, padx=18)
        status_row.pack(side="bottom", fill="x", pady=(6, 10))
        self.status = tk.Label(status_row, text="", bg=BG, fg=MUTED, font=SMALL_FONT)
        self.status.pack(side="left")
        tk.Label(status_row, text="Space  play / pause", bg=BG, fg=DIM,
                 font=SMALL_FONT).pack(side="right")

        # ---- hold bar: changes the held sound; lights up while one is held ----
        panel = Panel(root)
        panel.pack(side="bottom", fill="x", padx=16)
        row1 = tk.Frame(panel.inner, bg=PANEL)
        row1.pack(fill="x")
        row2 = tk.Frame(panel.inner, bg=PANEL)
        row2.pack(fill="x", pady=(8, 0))
        self.held_tag = tk.Label(row1, text="HELD", bg=PANEL, fg=MUTED, font=TAG_FONT,
                                 width=5, anchor="w")
        self.held_tag.pack(side="left")
        self.hold_sliders = []

        def slider(name, lo, hi, step, value, command, text, width):
            tk.Label(row1, text=name, bg=PANEL, fg=MUTED, font=SMALL_FONT).pack(
                side="left", padx=(10, 0))
            sl = Slider(row1, lo, hi, step, value, command, width=120)
            sl.pack(side="left", padx=(4, 2))
            self.hold_sliders.append(sl)
            label = tk.Label(row1, text=text, bg=PANEL, fg=TEXT, font=SMALL_FONT,
                             width=width, anchor="w")
            label.pack(side="left")
            return label
        self.amount_label = slider("Hold", 0, 1, 0.05, 1.0, self.on_amount, "100%", 4)
        self.mix_label = slider("Sines ↔ Noise", 0, 1, 0.05, 0.5, self.on_mix, "both", 5)
        self.pitch_label = slider("Pitch", -12, 12, 1, 0, self.on_pitch, "+0 st", 5)
        Toggle(row2, "Snap to key", False, self.on_snap, height=26).pack(side="left")
        Toggle(row2, "Layer holds", False, self.on_layering, height=26).pack(
            side="left", padx=(6, 0))
        Toggle(row2, "Livelier hold", False, self.on_lively, height=26).pack(
            side="left", padx=(6, 0))
        Toggle(row2, "Drum-aware", False, self.on_drums, height=26).pack(
            side="left", padx=(6, 0))
        Toggle(row2, "LPC noise", False, self.on_lpc, height=26).pack(
            side="left", padx=(6, 0))
        Pill(row2, "Clear layers", self.engine.clear_layers, height=26).pack(side="right")
        self.held_ui = None

        # ---- transport: play, stop, time, playback settings, speed ----
        bottom = tk.Frame(root, bg=BG, padx=16, pady=12)
        bottom.pack(side="bottom", fill="x")
        self.spec_canvas.pack(fill="both", expand=True, padx=16, pady=(6, 0))
        self.play_btn = RoundButton(bottom, "play", self.toggle, size=42)
        self.play_btn.pack(side="left")
        RoundButton(bottom, "stop", self.stop, size=32, fill=BTN, fg=TEXT,
                    hover=BTN_HOVER).pack(side="left", padx=(8, 0))
        self.time_label = tk.Label(bottom, text="00.00 / 00.00", bg=BG, fg=TEXT,
                                   font=MONO_FONT)
        self.time_label.pack(side="left", padx=(14, 0))
        Toggle(bottom, "Sustain on pause", True, self.on_mode).pack(side="left", padx=(18, 0))
        Toggle(bottom, "Hold hits", True, self.on_hits).pack(side="left", padx=(6, 0))
        self.speed_label = tk.Label(bottom, text="1.00×", bg=BG, fg=TEXT, font=MONO_FONT,
                                    width=5, anchor="e")
        self.speed_label.pack(side="right")
        self.speed = Slider(bottom, 0.1, 1.0, 0.05, 1.0, self.on_speed, width=130)
        self.speed.pack(side="right", padx=(6, 2))
        tk.Label(bottom, text="Speed", bg=BG, fg=MUTED, font=SMALL_FONT).pack(side="right")

        root.bind("<space>", lambda e: self.toggle())
        root.protocol("WM_DELETE_WINDOW", self.quit)
        if path:
            self.load(path)
        self.tick()

    # ---------------- actions ----------------
    def open(self):
        path = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.flac *.ogg *.aiff *.aif"), ("All", "*")])
        if path:
            self.load(path)

    def load(self, path):
        if self.engine.live:
            self.live()
        try:
            self.engine.load(path)
        except Exception as exc:          # show the error instead of crashing
            messagebox.showerror("Audio Pause", f"Could not open file:\n{exc}")
            return
        e = self.engine
        self.file_label.config(text=f"{os.path.basename(path)}  ·  {e.fs / 1000:g} kHz"
                                    f"  ·  {len(e.x) / e.fs:.2f} s", fg=TEXT)
        self.draw_wave()
        self.spec.set_signal(self.engine.x, self.engine.fs)
        self.sound_name = os.path.splitext(os.path.basename(path))[0]

    def record(self):
        e = self.engine
        if e.live:
            self.live()
        if e.recording:
            peak = e.record_stop()
            self.file_label.config(text=f"Recording  ·  {e.fs / 1000:g} kHz  ·  "
                                        f"{len(e.x) / e.fs:.2f} s", fg=TEXT)
            self.rec_btn.set_text("● Rec")
            self.draw_wave()
            self.spec.set_signal(e.x, e.fs)
            self.sound_name = "recording"
            if peak == 0:
                messagebox.showwarning(
                    "Audio Pause",
                    "Nothing was recorded (silence).\nAllow microphone access for "
                    "this app (Terminal / VS Code) in System Settings > "
                    "Privacy & Security > Microphone, then try again.")
            return
        try:
            e.record_start()
        except Exception as exc:
            messagebox.showerror("Audio Pause", f"Could not open the microphone:\n{exc}")
            return
        self.rec_btn.set_text("■ Stop rec")
        self.file_label.config(text="Recording…", fg=REC)
        self.canvas.delete("wave")
        self.spec.draw(message="Recording… the spectrogram appears when you press Stop rec")

    def live(self):
        """Start or end live mode."""
        e = self.engine
        if e.live:
            seconds = e.live_stop()
            self.live_btn.set_text("◉ Live")
            self.file_label.config(text=f"Live (last {seconds:.1f} s)  ·  "
                                        f"{e.fs / 1000:g} kHz", fg=TEXT)
            self.draw_wave()
            self.spec.set_signal(e.x, e.fs)
            self.sound_name = "live"
            return
        if e.recording:
            self.record()
        try:
            e.live_start()
        except Exception as exc:
            messagebox.showerror("Audio Pause", f"Could not open the microphone:\n{exc}")
            return
        self.live_btn.set_text("■ End live")
        self.file_label.config(text="Live: make a sound, press Space to hold it", fg=REC)
        self.canvas.delete("wave")
        self.spec.draw(message="Live: press Space (or Play) to hold what is sounding now; "
                               "Space again lets it go")

    def save_hold(self):
        """Save SAVE_SECONDS of the held sound as a WAV file."""
        got = self.engine.held_sound()
        if got is None:
            messagebox.showinfo("Audio Pause", "Nothing is held. Pause with "
                                "'Sustain on pause' on (or hold in live mode) first.")
            return
        y, fs = got
        t = self.engine.resume_pos / fs
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=[("WAV", "*.wav")],
            initialfile=f"{self.sound_name}_hold_{t:.2f}s.wav")
        if path:
            sf.write(path, y, fs)
            self.status_note = f"Saved {SAVE_SECONDS:g} s to {os.path.basename(path)}"
            self.root.after(4000, lambda: setattr(self, "status_note", ""))

    def stop(self):
        if self.engine.live:
            self.engine.live_silence()
            return
        if self.engine.recording:
            self.record()
        self.engine.stop()

    def toggle(self):
        e = self.engine
        if e.live:
            if e.freeze is None:
                e.live_hold()
                if e.freeze is not None:          # show what was held
                    self.draw_wave()
                    self.spec.set_signal(e.x, e.fs)
            else:
                e.live_release()
        elif e.recording:
            self.record()
        elif e.state == "playing":
            e.pause()
        else:
            e.play()

    def on_mode(self, on):
        self.engine.audio_pause = on

    def on_hits(self, on):
        self.engine.hold_hits = on

    def on_speed(self, value):
        self.speed_label.config(text=f"{value:.2f}×")
        self.engine.set_speed(float(value))

    def on_amount(self, value):
        self.amount_label.config(text=f"{value:.0%}")
        self.engine.hold_amount = float(value)

    def on_mix(self, value):
        self.mix_label.config(text="sines" if value <= 0 else "noise" if value >= 1
                              else "both" if value == 0.5 else f"{value:.2f}")
        self.engine.mix = float(value)

    def on_pitch(self, value):
        self.pitch_label.config(text=f"{int(value):+d} st")
        self.engine.pitch = int(value)

    def on_snap(self, on):
        self.engine.snap = on

    def on_layering(self, on):
        self.engine.layering = on
        if not on:
            self.engine.clear_layers()

    def on_lively(self, on):
        self.engine.set_lively(on)

    def on_drums(self, on):
        self.engine.drums = on

    def on_lpc(self, on):
        self.engine.noise_model = "lpc" if on else "envelope"

    def on_monitor(self, on):
        self.engine.monitor = on

    def on_click(self, event):
        w = max(event.widget.winfo_width(), 1)
        self.engine.seek(event.x / w)

    def quit(self):
        if self.engine.recording:
            self.engine.in_stream.stop()
            self.engine.in_stream.close()
        self.engine.stop_stream()
        self.root.destroy()

    # ---------------- drawing ----------------
    def draw_wave(self):
        c = self.canvas
        c.delete("wave")
        x = self.engine.x
        if x is None:
            return
        w, h = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
        mono = np.abs(x).max(axis=1)
        edges = np.linspace(0, len(mono), w + 1).astype(int)
        peaks = np.array([mono[a:b].max() if b > a else 0
                          for a, b in zip(edges[:-1], edges[1:])])
        peaks = peaks / (peaks.max() + 1e-12)
        mid = h / 2
        for i, p in enumerate(peaks):
            c.create_line(i, mid - p * mid * 0.9, i, mid + p * mid * 0.9,
                          fill=WAVE, tags="wave")

    def tick(self):
        e = self.engine
        t, total = e.position()
        held = e.state == "frozen" or (e.live and e.freeze is not None)
        for c in (self.canvas, self.spec_canvas):
            c.delete("head")
            if total > 0 and not e.recording and not e.live:
                xpos = (e.resume_pos / e.fs if e.state == "paused"
                        else t) / total * c.winfo_width()
                c.create_line(xpos, 0, xpos, c.winfo_height(), width=2, tags="head",
                              fill=ACCENT if held else "white")
        self.play_btn.set_symbol("pause" if e.state == "playing" or e.recording
                                 or (e.live and e.freeze is None) else "play")
        if held != self.held_ui:                 # light the hold bar up or down
            self.held_ui = held
            self.held_tag.config(fg=ACCENT if held else MUTED)
            for sl in self.hold_sliders:
                sl.set_active(held)
        status = {"frozen": "Held", "paused": "Paused (silent)", "playing": "Playing",
                  "stopped": "Stopped", "live": "Live  ·  listening"}[e.state]
        if e.live and e.freeze is not None:
            status = "Live  ·  held"
        if held and e.freeze is not None:
            status += f"  ·  {e.freeze.sine_count} sines"
            if e.hold_amount < 1:
                status += f"  ·  {e.hold_amount:.0%} over the sound"
        if e.layers:
            n = len(e.layers)
            status += f"  ·  {n} layer{'s' if n > 1 else ''}"
        if e.state == "playing" and e.speed < 1:
            status = f"Slow motion  ·  {e.speed:.2f}×  ·  same pitch"
        if e.recording:
            status = f"● Recording  {e.recorded_seconds():.1f} s"
        if self.status_note:
            status = self.status_note
        self.status.config(text=status, fg=ACCENT if held else MUTED)
        self.time_label.config(text="● LIVE" if e.live else f"{t:05.2f} / {total:05.2f}",
                               fg=ACCENT if held else REC if e.live else TEXT)
        self.update_music()
        self.draw_badge()
        self.root.after(30, self.tick)

    def update_music(self):
        """Note at the pause point and key of the last 10 s, while paused."""
        e = self.engine
        live_held = e.live and e.freeze is not None
        if (e.state not in ("frozen", "paused") and not live_held) or e.recording \
                or e.x is None:
            self.music_for = None
            self.badge_text = ""
            return
        layer = e.freeze if e.state == "frozen" or live_held else None
        here = (id(e.x), e.resume_pos, id(layer),
                round(layer.shift, 2) if layer is not None else None)
        if here == self.music_for:
            return
        self.music_for = here
        if layer is not None:
            note, shifted = layer.note_now()
            key = layer.key
        else:
            _, note = held_note(e.x, e.fs, e.resume_pos)
            key, _ = key_before(e.x, e.fs, e.resume_pos)
            shifted = None
        text = note if note else "No clear note"
        if shifted:
            text += f"  →  {shifted}"
        if key:
            text += f"   ·   key {key}"
        self.badge_text = text

    def draw_badge(self):
        """The note and key as a rounded badge at the top right of the
        spectrogram."""
        c = self.spec_canvas
        c.delete("badge")
        if not self.badge_text:
            return
        if not hasattr(self, "badge_font"):
            self.badge_font = tkfont.Font(font=SMALL_FONT)
        font = self.badge_font
        w = font.measure(self.badge_text) + 24
        x1 = c.winfo_width() - 10
        rounded_rect(c, x1 - w, 10, x1, 36, 13, fill=BG, outline="", tags="badge")
        c.create_text(x1 - w / 2, 23, text=self.badge_text, font=font, tags="badge",
                      fill=ACCENT if self.engine.freeze is not None else TEXT)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    root = tk.Tk()
    App(root, path)
    root.mainloop()


if __name__ == "__main__":
    main()
