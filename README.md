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

The frame length is chosen per pause point: long frames resolve close harmonics in voices and
instruments, and short frames follow fast frequency sweeps such as bird chirps.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m audiopause.player path/to/sound.wav
```

Press **Space** to play or pause. Untick *Audio Pause* to compare with an ordinary pause.

Offline tools:

```bash
.venv/bin/python scripts/offline_demo.py sound.wav 1.2 2      # pause at 1.2 s for 2 s -> results/
.venv/bin/python scripts/evaluate_levels.py sound1.wav sound2.wav
```

## Files

| Path | What it is |
| --- | --- |
| `audiopause/freeze.py` | Sine + Noise analysis and the sustained synthesis |
| `audiopause/player.py` | Live player (tkinter + sounddevice) |
| `scripts/offline_demo.py` | Inserts an audio pause into a file; writes WAVs and a figure |
| `scripts/evaluate_levels.py` | Checks that the sustained sound is as loud as the original |

## Group

<!-- TODO: add group members -->
