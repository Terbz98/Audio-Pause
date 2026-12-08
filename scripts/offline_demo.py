"""
Offline Audio Pause demo.

Inserts an "audio pause" into a sound file and writes:
  <name>_pause<t>s.wav        original with the sustained pause inserted
  <name>_pause<t>s_sines.wav  only the sinusoidal part of the frozen sound
  <name>_pause<t>s_noise.wav  only the stationary noise part
  <name>_pause<t>s.png        spectrogram + the analysed spectrum

Usage (from the Final Project folder):
  .venv/bin/python scripts/offline_demo.py <input.wav> <pause_time_s> [hold_s] [out_dir]
"""

import os
import sys

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from audiopause.freeze import pause_offline, MultiChannelFreeze  # noqa: E402


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    t_pause = float(sys.argv[2])
    hold = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(here, "..", "results")
    os.makedirs(out_dir, exist_ok=True)

    x, fs = sf.read(path, always_2d=True)
    name = os.path.splitext(os.path.basename(path))[0]
    stem = os.path.join(out_dir, f"{name}_pause{t_pause:g}s")

    y, model = pause_offline(x, fs, t_pause, hold, seed=0)
    peak = max(np.abs(y).max(), 1e-9)
    scale = 0.99 / peak if peak > 0.99 else 1.0
    sf.write(stem + ".wav", y * scale, fs)

    p = int(round(t_pause * fs))
    n_hold = int(hold * fs)
    for part, kw in (("sines", dict(use_noise=False)), ("noise", dict(use_sines=False))):
        m = MultiChannelFreeze(x, fs, p, seed=0, **kw)
        sf.write(f"{stem}_{part}.wav", m.render(n_hold) * scale, fs)

    # ---- figure ----
    m0 = model.models[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 6))
    ax[0].specgram(y[:, 0], NFFT=1024, Fs=fs, noverlap=768, cmap="magma",
                   vmin=-120)
    ax[0].axvspan(t_pause, t_pause + hold, color="cyan", alpha=0.12)
    ax[0].axvline(t_pause, color="cyan", lw=1)
    ax[0].axvline(t_pause + hold, color="cyan", lw=1)
    ax[0].set_ylim(0, min(fs / 2, 8000))
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Frequency (Hz)")
    ax[0].set_title(f"{name}: audio pause at {t_pause:g} s for {hold:g} s (shaded)")

    info = m0.info
    f_axis = np.arange(len(info["mag_db"])) * info["df"]
    ref = info["mag_db"].max()
    ax[1].plot(f_axis, info["mag_db"] - ref, lw=0.8, label="frame spectrum")
    ax[1].plot(m0.f_an, 10 * np.log10(m0.res_pow + 1e-24) - ref, lw=0.8,
               label="residual (noise part), held hit" if m0.hit
               else "residual (noise part), median of frames")
    pk_db = 20 * np.log10(m0.amps * info["window"].sum() / 2 + 1e-12) - ref
    ax[1].plot(m0.freqs, pk_db, "x", color="k", ms=5,
               label=f"sinusoids ({len(m0.freqs)})")
    ax[1].set_xlim(0, min(fs / 2, 8000))
    ax[1].set_ylim(-100, 5)
    ax[1].set_xlabel("Frequency (Hz)")
    ax[1].set_ylabel("Level (dB)")
    ax[1].set_title("Analysis frame at the pause point")
    ax[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(stem + ".png", dpi=130)
    print(f"{name}: fs={fs}, {len(m0.freqs)} sinusoids, "
          f"noise rms={m0.noise_rms:.4f}, wrote {stem}.wav/.png")


if __name__ == "__main__":
    main()
