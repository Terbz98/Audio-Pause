<p align="center">
  <img src="./assets/readme/hero.png" width="100%" alt="Audio Pause: pause the audio and the sound keeps going. A spectrogram of speech turns into steady horizontal lines while it is paused, then the speech continues.">
</p>

# Audio-Pause

When you pause a video, the picture stays on screen. When you pause audio, the sound just stops.
**Audio Pause** makes the sound *sustain* instead: pressing pause freezes the sound at that instant,
as if it were slowed down indefinitely, and pressing play continues from the same point.

Final project for EE6641 *Analysis and Synthesis of Audio Signals* (NTHU, Fall 2026).

## How it works

<p align="center">
  <img src="./assets/readme/sines-noise.png" width="100%" alt="Three spectrograms: the held sound equals its sines, the steady tones, plus its noise, the breath and hiss.">
</p>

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
instruments, and short frames follow fast frequency sweeps such as bird chirps. A 50 ms frame is
kept when its sinusoids explain at least 75% of the energy; otherwise a shorter frame (20 or 10 ms)
is used if it explains clearly more.

Both pictures on this page come from `scripts/offline_demo.py`: a speech recording paused at 1.2 s for 2 s. The sines
and the noise are drawn at the level they have in the held sound.

## What it can do

**Hold hits.** A click or drum hit is neither a sinusoid nor stationary noise, so pausing just
after one would leave almost silence. When the sound before the pause is mostly not sinusoidal
and contains a short, loud, broadband event, that event is held as a hiss at its own loudness.
Voices, instruments and bird song are not affected.

**Slow motion.** The same model can also move through the sound slowly instead of stopping. Every
synthesis hop, the analysis position moves only *speed* × hop samples, and that frame's sinusoids
and noise are resynthesized by overlap-add. Each sinusoid is connected to the nearest one in the
previous frame and its phase continues it, so the pitch stays the same and only time is stretched.
Speed 1.0 plays the original; as the speed approaches 0, slow motion approaches the pause.

**Sines ↔ Noise** (`audiopause/hold.py`). The gains of the two parts of the held sound can be
changed while it plays, to hear each part of the model on its own.

**Held note** (`audiopause/musical.py`). While paused, a badge on the spectrogram shows the note
at the pause point: the fundamental of the sinusoids in the 50 ms frame before the pause (the
strong sinusoid the others are harmonics of), with its distance in cents from equal temperament.

**Drum-aware pause** (`audiopause/hpss.py`). In music with drums, the frame before the pause
often contains part of a drum hit, which would then be held as a thud or hiss. With *Drum-aware*
on, the 0.5 s before the pause is first split into tones and drums by median filtering
(FitzGerald, DAFx 2010): in the spectrogram, a median along time (200 ms) keeps steady tones, a
median along frequency (500 Hz) keeps drum hits, and every bin where the first is larger is kept as
tone. Only the tones are held. The median along time looks only backwards, because nothing after
the pause is known.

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

### In the app

| Control | What it does |
| --- | --- |
| **● Rec** / **■ Stop rec** | Record from the microphone. When you stop, the last instant of the recording keeps sounding. |
| Round **▶** / **❚❚** button (Space) | Play the recording or an opened file. Pausing holds the sound at that instant. |
| Round **■** button | Stop: silence everything. |
| **Open…** | Load a sound file (WAV, FLAC, OGG, AIFF). |
| **Save hold…** | Save 5 s of the held sound (with the hold bar's settings) as a WAV file. |
| *Sustain on pause* chip | Switch off (grey) for an ordinary, silent pause, to compare. |
| *Hold hits* chip | Hold clicks and drum hits as described above. |
| **Speed** slider | 1.00× = normal; lower = slow motion at the same pitch. Can be moved while playing. |
| Spectrogram | Under the waveform: the spectrogram (0–8 kHz) of the whole opened file or recording, with the play position on it. Click it to jump, like the waveform. The play line turns green while a sound is held. |
| Hold bar | The controls for the held sound. It lights up green while a sound is held; changes made before that apply to the next hold. |
| **Sines ↔ Noise** slider | Left = only the sinusoids of the held sound, right = only its noise, middle = both. |
| *Drum-aware* chip | Hold only the tones, not the drums (for music with drums). |
| Badge on the spectrogram | While paused: the note at the pause point. |

On macOS, allow microphone access for the app you run it from (Terminal or VS Code) the first
time you record.

## Results

### Comparison with simpler holds

Our hold is compared with
two simpler ways to hold a sound: repeating the last 50 ms (a loop), and the Paulstretch idea
(Nasca, 2006) of resynthesizing one 250 ms spectrum with random phases. On 7 sounds (152 pause
points), medians (`scripts/compare_baselines.py`):

| Method | Level error | Spectrum error | Level wobble |
| --- | --- | --- | --- |
| Sine + Noise (ours) | 0.0 dB | 6.1 dB | 0.4 dB |
| Loop 50 ms | 1.2 dB | 4.6 dB | 1.2 dB |
| Random phase | 2.8 dB | 3.3 dB | 2.1 dB |

Our hold keeps the level and stays steady; the other two copy the recent spectrum more closely,
because they replay the audio itself, while ours rebuilds it from peaks and a smoothed noise
envelope. These numbers do not say how good each sounds, so there is also a listening test.

### Drum-aware test

A made-up song (a chord, kick, snare and
hi-hat) is paused 5–240 ms after drum hits (45 pause points) and the held sound is compared with
the held chord alone (`scripts/evaluate_drums.py`):

| Method | Level difference (median / worst) | Band error (median) |
| --- | --- | --- |
| Plain hold, Hold hits on | 7.1 / 14.0 dB | 4.3 dB |
| Drum-aware | 1.1 / 3.6 dB | 3.4 dB |

<details>
<summary><b>Listening test</b></summary>

**Listening test** (`scripts/listening_test.py`), in the MUSHRA style (ITU-R BS.1534-3). Five
steady notes from the EBU SQAM recordings (violin, viola, two cello notes, trumpet) are paused
where the real note goes on for 2 s. Each listener rates, against that real continuation, a hidden
copy of it, our hold, the loop, the random-phase hold and a 3.5 kHz low-passed anchor (0–100):

```bash
.venv/bin/python scripts/listening_test.py make results/listening_test 08.flac:32.60 09.flac:46.90 10.flac:38.65 10.flac:58.10 21.flac:15.10
.venv/bin/python scripts/listening_test.py run results/listening_test NAME
.venv/bin/python scripts/listening_test.py summary results/listening_test
```

</details>

## Development

<details>
<summary><b>Offline tools</b></summary>

Offline tools (or set `MODE` in `run_audio_pause.py`):

```bash
.venv/bin/python scripts/offline_demo.py sound.wav 1.2 2      # pause at 1.2 s for 2 s -> results/
.venv/bin/python scripts/evaluate_levels.py sound1.wav sound2.wav
.venv/bin/python scripts/compare_baselines.py sound1.wav:1.2 sound2.wav   # vs simpler holds
.venv/bin/python scripts/evaluate_drums.py                                  # drum-aware test
```

</details>

<details>
<summary><b>Files</b></summary>

| Path | What it is |
| --- | --- |
| `run_audio_pause.py` | Press-Run launcher: player, offline demo or level check |
| `audiopause/freeze.py` | Sine + Noise analysis and the sustained synthesis |
| `audiopause/slowmo.py` | Slow motion with the same Sine + Noise model |
| `audiopause/hold.py` | One held sound: Sines ↔ Noise mix and drum-aware hold |
| `audiopause/musical.py` | Note detection |
| `audiopause/hpss.py` | Drum-aware pause: harmonic/percussive separation by median filtering |
| `audiopause/baselines.py` | Simpler holds to compare with: 50 ms loop, random-phase (Paulstretch-style) |
| `audiopause/player.py` | Live player with recording, speed control and spectrogram (tkinter + sounddevice) |
| `scripts/offline_demo.py` | Inserts an audio pause into a file; writes WAVs and a figure |
| `scripts/evaluate_levels.py` | Checks that the sustained sound is as loud as the original |
| `scripts/compare_baselines.py` | Compares our hold with the simpler holds (numbers, WAVs, figure) |
| `scripts/evaluate_drums.py` | Tests the drum-aware pause on a made-up song with drums |
| `scripts/listening_test.py` | MUSHRA-style listening test: makes the sounds, rating window, results |

</details>

<!-- TODO: add a "Group" section with the group members -->
