# Audio-Pause

When you pause a video, the picture stays on screen. When you pause audio, the sound just stops.
**Audio Pause** makes the sound *sustain* instead: pressing pause freezes the sound at that instant,
as if it were slowed down indefinitely, and pressing play continues from the same point.

Final project for EE6641 *Analysis and Synthesis of Audio Signals* (NTHU, Fall 2026).

## How it works

At the pause point, the audio just before it is split by a **Sine + Noise decomposition**:

1. **Sinusoidal part**: spectral peaks of one frame (peak picking with parabolic interpolation),
   resynthesized with constant amplitude and frequency. The phase is carried over so the sound
   continues without a click.
2. **Stationary noise part**: the residual after the sinusoids are subtracted. Its spectral
   envelope (median over a few frames) shapes new random noise, synthesized by overlap-add.

3. **Level match**: both parts are scaled to the level of the last 20 ms before the pause.
   The analysis window weights the middle of the frame, so without this a sound that starts or
   stops inside the frame would be held too quiet or too loud.

The frame length is chosen per pause point: long frames resolve close harmonics in voices and
instruments, and short frames follow fast frequency sweeps such as bird chirps.

**Hold hits.** A click or drum hit is neither a sinusoid nor stationary noise, so pausing just
after one would leave almost silence. When the sound before the pause is mostly not sinusoidal
and contains a short, loud, broadband event, that event is held as a hiss at its own loudness.
Voices, instruments and bird song are not affected.

**Slow motion.** The same model can also move through the sound slowly instead of stopping. Every
synthesis hop, the analysis position moves only *speed* × hop samples, and that frame's sinusoids
and noise are resynthesized by overlap-add. Each sinusoid is connected to the nearest one in the
previous frame and its phase continues it, so the pitch stays the same and only time is stretched.
Speed 1.0 plays the original; as the speed approaches 0, slow motion approaches the pause.

**Changing the held sound.** Because the held sound is a list of sinusoids plus a noise envelope,
it can be changed while it plays (`audiopause/hold.py`):

- *Pitch*: every sinusoid frequency is multiplied by 2^(semitones/12) and the noise envelope is
  moved by the same factor. Each sinusoid keeps its running phase, so the change has no click.
- *Sines ↔ Noise*: the gains of the two parts, to hear each part of the model on its own.
- *Hold amount*: below 100 %, the sound keeps playing underneath the hold.
- *Layer holds*: each hold keeps sounding when you press Play, so pausing again stacks holds
  into a chord (up to 4 earlier holds).
- *Livelier hold*: three earlier frames (60 ms apart) are analysed as well, scaled to the level of
  the pause-point frame, and the held sound slowly cross-fades between them, so it moves a little
  instead of being perfectly static.

**Note and key, for musicians** (`audiopause/musical.py`). While paused, a badge on the
spectrogram shows the note at
the pause point and the key of the last 10 s. The note is the fundamental of the sinusoids in the
50 ms frame before the pause (the strong sinusoid the others are harmonics of), with its distance
in cents from equal temperament. The key uses the Krumhansl–Schmuckler method: a 12-value chroma
vector (spectral power per pitch class) is correlated with the Krumhansl–Kessler major and minor
key profiles in all 12 transpositions. *Snap to key* moves the held note, after the pitch shift,
to the nearest note of that key, exactly in tune.

## Run it

Set up once, with Python 3.10 or newer and Tk 8.6 or newer. On macOS, Apple's built-in
`python3` has Tk 8.5, which leaves the waveform, speed slider and spectrogram blank, so use
Homebrew's Python:

```bash
brew install python@3.12 python-tk@3.12
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then open `run_audio_pause.py` and press **Run** (it uses `.venv` automatically), or:

```bash
.venv/bin/python run_audio_pause.py
```

In the app:

| Control | What it does |
| --- | --- |
| **● Rec** / **■ Stop rec** | Record from the microphone. When you stop, the last instant of the recording keeps sounding. |
| Round **▶** / **❚❚** button (Space) | Play the recording or an opened file. Pausing holds the sound at that instant. |
| Round **■** button | Stop: silence everything. |
| **Open…** | Load a sound file (WAV, FLAC, OGG, AIFF). |
| *Sustain on pause* chip | Switch off (grey) for an ordinary, silent pause, to compare. |
| *Hold hits* chip | Hold clicks and drum hits as described above. |
| **Speed** slider | 1.00× = normal; lower = slow motion at the same pitch. Can be moved while playing. |
| Spectrogram | Under the waveform: the spectrogram (0–8 kHz) of the whole opened file or recording, with the play position on it. Click it to jump, like the waveform. The play line turns green while a sound is held. |
| Hold bar | The controls for the held sound. It lights up green while a sound is held; changes made before that apply to the next hold. |
| **Hold** slider | 100 % = the sound stops and is held; lower = it keeps playing underneath the hold. |
| **Sines ↔ Noise** slider | Left = only the sinusoids of the held sound, right = only its noise, middle = both. |
| **Pitch** slider | Shift the held sound by −12 to +12 semitones. |
| *Snap to key* chip | Put the held note exactly on the nearest note of the detected key. |
| *Layer holds* chip | Play keeps the held sound going; pause again to add another hold on top. |
| *Livelier hold* chip | The held sound moves a little instead of being perfectly static. |
| **Clear layers** | Fade out the earlier holds. |
| Badge on the spectrogram | While paused: the note at the pause point (and after the pitch shift) and the key of the last 10 s. The key is meant for music; for speech it means little. |

On macOS, allow microphone access for the app you run it from (Terminal or VS Code) the first
time you record.

Offline tools (or set `MODE` in `run_audio_pause.py`):

```bash
.venv/bin/python scripts/offline_demo.py sound.wav 1.2 2      # pause at 1.2 s for 2 s -> results/
.venv/bin/python scripts/evaluate_levels.py sound1.wav sound2.wav
```

## Files

| Path | What it is |
| --- | --- |
| `run_audio_pause.py` | Press-Run launcher: player, offline demo or level check |
| `audiopause/freeze.py` | Sine + Noise analysis and the sustained synthesis |
| `audiopause/slowmo.py` | Slow motion with the same Sine + Noise model |
| `audiopause/hold.py` | One held sound and its controls: pitch, mix, layers, livelier hold |
| `audiopause/musical.py` | Note and key detection |
| `audiopause/player.py` | Live player with recording, speed control and spectrogram (tkinter + sounddevice) |
| `scripts/offline_demo.py` | Inserts an audio pause into a file; writes WAVs and a figure |
| `scripts/evaluate_levels.py` | Checks that the sustained sound is as loud as the original |

## Group

<!-- TODO: add group members -->
