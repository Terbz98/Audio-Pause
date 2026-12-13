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

Run from the Final Project folder:
  .venv/bin/python -m audiopause.player [file.wav]
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import sounddevice as sd
import soundfile as sf

from audiopause.freeze import MultiChannelFreeze
from audiopause.slowmo import MultiChannelSlowMotion, choose_slowmo_frame_seconds

BLOCK = 512            # samples per audio callback
FADE_SECONDS = 0.03    # cross-fade between the original and the frozen sound


class Engine:
    """Audio side. Runs the sounddevice callback; the GUI only calls the
    public methods below."""

    def __init__(self):
        self.x = None
        self.fs = 44100
        self.pos = 0                 # read position in the file (samples)
        self.state = "stopped"       # stopped | playing | frozen | paused
        self.freeze = None           # MultiChannelFreeze while frozen
        self.fade = None             # (kind, index, length) during a cross-fade
        self.audio_pause = True
        self.hold_hits = True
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

    # ---------------- file ----------------
    def load(self, path):
        x, fs = sf.read(path, always_2d=True, dtype="float32")
        x = x.astype(np.float64)
        slow_frame = choose_slowmo_frame_seconds(x.mean(axis=1), fs)
        self.stop_stream()
        with self.lock:
            self.x = x
            self.fs = fs
            self.pos = 0
            self.resume_pos = 0
            self.state = "stopped"
            self.freeze = None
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
            self.state = "stopped"
            self.freeze = None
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
            model = MultiChannelFreeze(x, fs, len(x), hold_hits=self.hold_hits)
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
            self.fade = None
            self.slow = None
            self.src_fade = None
            self.pos = 0
            self.resume_pos = 0

    # ---------------- controls ----------------
    def _new_slow(self, start):
        return MultiChannelSlowMotion(self.x, self.fs, start, self.speed,
                                      frame_seconds=self.slow_frame)

    def play(self):
        with self.lock:
            if self.x is None:
                return
            if self.state == "frozen":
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
            hold_hits = self.hold_hits
        if use_freeze:
            # Analysis takes a few ms; do it outside the lock.
            model = MultiChannelFreeze(self.x, self.fs, p, hold_hits=hold_hits)
            with self.lock:
                if self.state != "playing":
                    return
                # Playback moved on while we analysed; advance the frozen
                # sines by the same amount so their phase matches the
                # original at the current position.
                if self.pos > p and self.slow is None:
                    model.render(self.pos - p)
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
        if self.x is None or self.state == "stopped":
            return np.zeros((frames, outdata_channels(self)))
        fade = self.fade
        if self.state == "playing":
            out = self._moving(frames)
            if fade and fade[0] == "out_of_freeze":
                kind, i, L = fade
                g = gains(i, frames, L)
                frozen = self.freeze.render(frames)
                out = frozen * (1 - g)[:, None] + out * g[:, None]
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
            frozen = self.freeze.render(frames)
            if fade and fade[0] == "into_freeze":
                g = gains(fade[1], frames, fade[2])
                moving = self._moving(frames)
                out = moving * (1 - g)[:, None] + frozen * g[:, None]
                self._advance_fade(frames)
                if self.fade is None:
                    self.pos = self.resume_pos
                    self._end_motion()
                return out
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


# magma-like colour map (dark -> purple -> orange -> pale yellow)
_stops = np.array([[0, 0, 4], [80, 18, 123], [182, 54, 121],
                   [251, 136, 97], [252, 253, 191]], dtype=float)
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


# ---- Studio look: dark, one amber accent for the held sound ----
BG = "#1b1b1d"          # window
LINE = "#2c2c2f"        # dividers
BTN = "#2c2c30"         # buttons
BTN_HOVER = "#3a3a3f"
TEXT = "#dcdce0"
MUTED = "#8a8a8f"
AMBER = "#e8a33d"       # main button, play line while held, speed fill
AMBER_HOVER = "#f0b45a"
AMBER_TEXT = "#2a1a00"
REC = "#e5534b"
WAVE = "#cfcfd4"
UI_FONT = ("Helvetica Neue", 12)
SMALL_FONT = ("Helvetica Neue", 11)
MONO_FONT = ("Menlo", 13)


class FlatButton(tk.Label):
    """A flat button. tk.Button on macOS ignores background colours, so
    this is a label that acts on a click."""

    def __init__(self, parent, text, command, bg=BTN, fg=TEXT, hover=BTN_HOVER,
                 padx=12, pady=5, font=UI_FONT):
        super().__init__(parent, text=text, bg=bg, fg=fg, padx=padx, pady=pady,
                         font=font, cursor="hand2")
        self.command, self.base, self.hover = command, bg, hover
        self.bind("<Button-1>", lambda e: self.command())
        self.bind("<Enter>", lambda e: self.config(bg=self.hover))
        self.bind("<Leave>", lambda e: self.config(bg=self.base))


class Toggle(tk.Label):
    """A check box drawn as text, for the same reason as FlatButton."""

    def __init__(self, parent, text, value, command):
        super().__init__(parent, bg=BG, fg=TEXT, font=UI_FONT, cursor="hand2")
        self.text, self.value, self.command = text, value, command
        self.bind("<Button-1>", self._flip)
        self._show()

    def _flip(self, event=None):
        self.value = not self.value
        self._show()
        self.command(self.value)

    def _show(self):
        self.config(text=("☑  " if self.value else "☐  ") + self.text,
                    fg=TEXT if self.value else MUTED)


class Slider(tk.Canvas):
    """A thin slider with an amber fill, from lo to hi in steps of step."""

    def __init__(self, parent, lo, hi, step, value, command, width=150):
        super().__init__(parent, width=width, height=22, bg=BG, highlightthickness=0,
                         cursor="hand2")
        self.lo, self.hi, self.step, self.command = lo, hi, step, command
        self.value = value
        self.bind("<Button-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Configure>", lambda e: self._draw())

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
        self.create_line(8, 11, w - 8, 11, fill="#3a3a3d", width=3, capstyle="round")
        self.create_line(8, 11, x, 11, fill=AMBER, width=3, capstyle="round")
        self.create_oval(x - 6, 5, x + 6, 17, fill=TEXT, outline="")


class App:
    def __init__(self, root, path=None):
        self.root = root
        self.engine = Engine()
        root.title("Audio Pause")
        root.geometry("760x500")
        root.minsize(700, 440)
        root.configure(bg=BG)

        top = tk.Frame(root, bg=BG, padx=14, pady=10)
        top.pack(fill="x")
        FlatButton(top, "Open…", self.open).pack(side="left")
        self.rec_btn = FlatButton(top, "● Rec", self.record, fg=REC)
        self.rec_btn.pack(side="left", padx=(8, 0))
        self.file_label = tk.Label(top, text="No file", anchor="w", bg=BG, fg=MUTED,
                                   font=UI_FONT)
        self.file_label.pack(side="left", padx=12, fill="x", expand=True)
        self.time_label = tk.Label(top, text="00.00 / 00.00", bg=BG, fg=AMBER,
                                   font=MONO_FONT)
        self.time_label.pack(side="right")
        tk.Frame(root, bg=LINE, height=1).pack(fill="x")

        self.canvas = tk.Canvas(root, height=90, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="x", padx=14, pady=(10, 0))
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Configure>", lambda e: self.draw_wave())

        self.spec_canvas = tk.Canvas(root, height=170, bg="#0b0b14", highlightthickness=0)
        self.spec_canvas.bind("<Button-1>", self.on_click)
        self.spec = FileSpectrogram(self.spec_canvas)

        # Packed from the bottom first, so the spectrogram takes the rest of
        # the window when it is resized.
        self.status = tk.Label(root, text="", bg=BG, fg=MUTED, font=SMALL_FONT)
        self.status.pack(side="bottom", anchor="w", padx=14, pady=(0, 10))
        bottom = tk.Frame(root, bg=BG, padx=14, pady=12)
        bottom.pack(side="bottom", fill="x")
        self.spec_canvas.pack(fill="both", expand=True, padx=14, pady=(4, 0))
        self.play_btn = FlatButton(bottom, "▶  Play", self.toggle, bg=AMBER,
                                   fg=AMBER_TEXT, hover=AMBER_HOVER, padx=16, pady=7)
        self.play_btn.config(width=8)
        self.play_btn.pack(side="left")
        FlatButton(bottom, "■", self.stop, pady=7).pack(side="left", padx=(6, 0))
        Toggle(bottom, "Sustain on pause", True, self.on_mode).pack(side="left", padx=(16, 0))
        Toggle(bottom, "Hold hits", True, self.on_hits).pack(side="left", padx=(14, 0))
        self.speed_label = tk.Label(bottom, text="1.00×", bg=BG, fg=TEXT, font=MONO_FONT,
                                    width=5, anchor="e")
        self.speed_label.pack(side="right")
        self.speed = Slider(bottom, 0.1, 1.0, 0.05, 1.0, self.on_speed)
        self.speed.pack(side="right", padx=(6, 4))
        tk.Label(bottom, text="SPEED", bg=BG, fg=MUTED, font=SMALL_FONT).pack(side="right")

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

    def record(self):
        e = self.engine
        if e.recording:
            peak = e.record_stop()
            self.file_label.config(text=f"Recording  ·  {e.fs / 1000:g} kHz  ·  "
                                        f"{len(e.x) / e.fs:.2f} s", fg=TEXT)
            self.rec_btn.config(text="● Rec")
            self.draw_wave()
            self.spec.set_signal(e.x, e.fs)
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
        self.rec_btn.config(text="■ Stop rec")
        self.file_label.config(text="Recording…", fg=REC)
        self.canvas.delete("wave")
        self.spec.draw(message="Recording… the spectrogram appears when you press Stop rec")

    def stop(self):
        if self.engine.recording:
            self.record()
        self.engine.stop()

    def toggle(self):
        e = self.engine
        if e.recording:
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
        for c in (self.canvas, self.spec_canvas):
            c.delete("head")
            if total > 0 and not e.recording:
                xpos = (e.resume_pos / e.fs if e.state in ("frozen", "paused")
                        else t) / total * c.winfo_width()
                color = AMBER if e.state == "frozen" else "white"
                c.create_line(xpos, 0, xpos, c.winfo_height(), fill=color,
                              width=2, tags="head")
        labels = {"playing": "❚❚  Pause", "frozen": "▶  Play",
                  "paused": "▶  Play", "stopped": "▶  Play"}
        self.play_btn.config(text=labels[e.state])
        status = {"frozen": "Held  ·  Sine + Noise",
                  "paused": "Paused  ·  silent",
                  "playing": "Playing", "stopped": "Stopped"}[e.state]
        freeze = e.freeze
        if e.state == "frozen" and freeze is not None:
            status += f"  ·  {len(freeze.models[0].amps)} sines"
        if e.state == "playing" and e.speed < 1:
            status = f"Slow motion  ·  {e.speed:.2f}×  ·  same pitch"
        if e.recording:
            status = f"● Recording {e.recorded_seconds():.1f} s  ·  Space or Stop rec to finish"
        self.status.config(text=f"{status}      Space = play / pause",
                           fg=AMBER if e.state == "frozen" else MUTED)
        self.time_label.config(text=f"{t:05.2f} / {total:05.2f}")
        self.root.after(30, self.tick)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    root = tk.Tk()
    App(root, path)
    root.mainloop()


if __name__ == "__main__":
    main()
