"""
Audio Pause - just press Run.

Open this file in VS Code (or any Python editor) and press Run. Change the
settings below to choose what happens:

  MODE = "player"   opens the Audio Pause app.
                    ● Rec      -> records from the microphone.
                    ■ Stop rec -> stops recording; the last instant of what
                                  you recorded keeps sounding (Audio Pause).
                    ■ Stop     -> silence.  ▶ Play -> replays the recording;
                                  pause it anywhere and that instant is held.
                    Space = play / pause (or stop recording).
                    Speed slider below 1.0 -> slow motion, same pitch.
                    The spectrogram of the whole sound is under the waveform.
                    "Sustain on pause" switched off -> an ordinary (silent) pause.
                    Hold / Sines-Noise / Pitch sliders -> change the held sound.
                    Layer holds -> stack several holds into a chord.
                    Drum-aware -> hold only the tones of music with drums.
                    Save hold... -> 5 s of the held sound as a WAV file.
                    Live -> Space holds what the microphone hears now.
                    A badge on the spectrogram shows the held note and key.
                    Open... plays a sound file instead of a recording.
  MODE = "offline"  pauses SOUND_FILE at PAUSE_TIME for HOLD_SECONDS and
                    writes the result (.wav, sine part, noise part, figure)
                    into the results/ folder next to this file.
  MODE = "levels"   checks that the sustained sound is as loud as the sound
                    before the pause, for a pause point every 0.1 s.

If your editor uses a Python without the project's packages, this file
restarts itself with the project's own Python in .venv/ automatically.
"""

# ============================ settings ============================
MODE = "player"            # "player" | "offline" | "levels"

# Sound file. None = the player opens empty, ready to Record.
# ("offline" and "levels" modes need a file.)
SOUND_FILE = None
# SOUND_FILE = "/Users/stevenha/Documents/Sem 7/ASAS/HW4/draw_16.wav"
# SOUND_FILE = "/Users/stevenha/Documents/Sem 7/ASAS/HW4/ASAS-6.6.1-wrenpn.wav"
# SOUND_FILE = "/Users/stevenha/Documents/Sem 7/ASAS/HW4/peaches_16.wav"
# SOUND_FILE = "/Users/stevenha/Documents/Sem 7/ASAS/HW4/mymom_16.wav"

PAUSE_TIME = 1.2           # "offline" mode: where to pause (s)
HOLD_SECONDS = 2.0         # "offline" mode: how long the pause lasts (s)
# ==================================================================

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(HERE, ".venv", "bin", "python")

# Use the project's own Python (.venv) if the current one lacks the packages.
try:
    import sounddevice  # noqa: F401
    import soundfile    # noqa: F401
except ImportError:
    in_venv = os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(HERE, ".venv"))
    if os.path.exists(VENV_PYTHON) and not in_venv:
        os.execv(VENV_PYTHON, [VENV_PYTHON, os.path.abspath(__file__)])
    raise

sys.path.insert(0, HERE)
os.chdir(HERE)

if MODE == "player":
    import tkinter as tk
    from audiopause.player import App
    root = tk.Tk()
    App(root, SOUND_FILE)
    root.mainloop()

elif MODE == "offline":
    sys.argv = ["offline_demo.py", SOUND_FILE, str(PAUSE_TIME), str(HOLD_SECONDS)]
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import offline_demo
    offline_demo.main()

elif MODE == "levels":
    sys.argv = ["evaluate_levels.py", SOUND_FILE]
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import evaluate_levels
    evaluate_levels.main()

else:
    raise ValueError('MODE must be "player", "offline" or "levels"')
