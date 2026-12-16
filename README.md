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

**Drum-aware pause** (`audiopause/hpss.py`). In music with drums, the frame before the pause
often contains part of a drum hit, which would then be held as a thud or hiss. With *Drum-aware*
on, the 0.7 s before the pause is first split into tones and drums by median filtering
(FitzGerald, DAFx 2010): in the spectrogram, a median along time (200 ms) keeps steady tones, a
median along frequency (500 Hz) keeps drum hits, and every bin where the first is larger is kept as
tone. Only the tones are held. The median along time looks only backwards, because nothing after
the pause is known.

**LPC noise.** The noise part can also be made by linear prediction, as in the course's
sine + noise coder: an all-pole filter 1/A(z) of order 8 is fitted to the residual (from its
autocorrelation, by Levinson–Durbin), and white noise is passed through it. For a pitch shift, its
poles are rotated by the same factor.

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

**Live mode.** *Live* listens to the microphone; Space holds whatever is sounding at that
moment, and Space again lets it go. With *Layer holds* on, each hold stays, so you can sing a
chord one note at a time. *Hear mic* plays the microphone through, only with headphones
(with speakers it feeds back). *End live* turns the last 10 s into the current sound.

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
| **◉ Live** / **■ End live** | Live mode: Space (or the round button) holds what the microphone hears now; Space again lets it go. |
| *Hear mic* chip | In live mode, play the microphone through. Use headphones. |
| **Save hold…** | Save 5 s of the held sound (with the hold bar's settings) as a WAV file. |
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
| *Drum-aware* chip | Hold only the tones, not the drums (for music with drums). |
| *LPC noise* chip | Make the noise part by linear prediction instead of the noise envelope. |
| **Clear layers** | Fade out the earlier holds. |
| Badge on the spectrogram | While paused: the note at the pause point (and after the pitch shift) and the key of the last 10 s. The key is meant for music; for speech it means little. |

On macOS, allow microphone access for the app you run it from (Terminal or VS Code) the first
time you record.

Offline tools (or set `MODE` in `run_audio_pause.py`):

```bash
.venv/bin/python scripts/offline_demo.py sound.wav 1.2 2      # pause at 1.2 s for 2 s -> results/
.venv/bin/python scripts/evaluate_levels.py sound1.wav sound2.wav
.venv/bin/python scripts/compare_baselines.py sound1.wav:1.2 sound2.wav   # vs simpler holds
.venv/bin/python scripts/evaluate_drums.py                                  # drum-aware test
```

**Comparison with simpler holds** (`scripts/compare_baselines.py`). Our hold is compared with
two simpler ways to hold a sound: repeating the last 50 ms (a loop), and the Paulstretch idea
(Nasca, 2006) of resynthesizing one 250 ms spectrum with random phases. On 7 sounds (152 pause
points), medians:

| Method | Level error | Spectrum error | Level wobble |
| --- | --- | --- | --- |
| Sine + Noise (ours) | 0.0 dB | 6.4 dB | 0.4 dB |
| Loop 50 ms | 1.2 dB | 4.6 dB | 1.2 dB |
| Random phase | 2.8 dB | 3.3 dB | 2.1 dB |

Our hold keeps the level and stays steady; the other two copy the recent spectrum more closely,
because they replay the audio itself, while ours rebuilds it from peaks and a smoothed noise
envelope. These numbers do not say how good each sounds, so there is also a listening test.

**Listening test** (`scripts/listening_test.py`), in the MUSHRA style (ITU-R BS.1534-3). Five
steady notes from the EBU SQAM recordings (violin, viola, two cello notes, trumpet) are paused
where the real note goes on for 2 s. Each listener rates, against that real continuation, a hidden
copy of it, our hold, the loop, the random-phase hold and a 3.5 kHz low-passed anchor (0–100):

```bash
.venv/bin/python scripts/listening_test.py make results/listening_test 08.flac:32.60 09.flac:46.90 10.flac:38.65 10.flac:58.10 21.flac:15.10
.venv/bin/python scripts/listening_test.py run results/listening_test NAME
.venv/bin/python scripts/listening_test.py summary results/listening_test
```

**Drum-aware test** (`scripts/evaluate_drums.py`). A made-up song (a chord, kick, snare and
hi-hat) is paused 5–240 ms after drum hits (45 pause points) and the held sound is compared with
the held chord alone:

| Method | Level difference (median / worst) | Band error (median) |
| --- | --- | --- |
| Plain hold, Hold hits on | 7.1 / 14.2 dB | 5.0 dB |
| Drum-aware | 1.1 / 3.6 dB | 3.2 dB |

## Files

| Path | What it is |
| --- | --- |
| `run_audio_pause.py` | Press-Run launcher: player, offline demo or level check |
| `audiopause/freeze.py` | Sine + Noise analysis and the sustained synthesis |
| `audiopause/slowmo.py` | Slow motion with the same Sine + Noise model |
| `audiopause/hold.py` | One held sound and its controls: pitch, mix, layers, livelier hold |
| `audiopause/musical.py` | Note and key detection |
| `audiopause/hpss.py` | Drum-aware pause: harmonic/percussive separation by median filtering |
| `audiopause/baselines.py` | Simpler holds to compare with: 50 ms loop, random-phase (Paulstretch-style) |
| `audiopause/player.py` | Live player with recording, speed control and spectrogram (tkinter + sounddevice) |
| `scripts/offline_demo.py` | Inserts an audio pause into a file; writes WAVs and a figure |
| `scripts/evaluate_levels.py` | Checks that the sustained sound is as loud as the original |
| `scripts/compare_baselines.py` | Compares our hold with the simpler holds (numbers, WAVs, figure) |
| `scripts/evaluate_drums.py` | Tests the drum-aware pause on a made-up song with drums |
| `scripts/listening_test.py` | MUSHRA-style listening test: makes the sounds, rating window, results |

## Group

<!-- TODO: add group members -->
