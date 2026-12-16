"""
A small listening test in the MUSHRA style (ITU-R BS.1534-3): each listener
rates several versions of a sound against a reference, 0-100, with a hidden
reference and a low-quality anchor among them.

Each item is a steady note from a recording, paused at a time where the
real note goes on for at least 2 s. Each version plays 1 s of the recording
up to the pause point and then 2 s of:
  reference      the recording itself (the note really going on); also
                 hidden among the versions
  sine+noise     our hold (freeze.py)
  loop 50 ms     the last 50 ms repeated (baselines.py)
  random phase   Paulstretch-style hold (baselines.py)
  anchor         the reference low-passed at 3.5 kHz (the BS.1534 anchor)
So the question for the listener is: how close is the held sound to the
note really going on? The versions of one item share one gain factor, so
their loudness differences are kept.

Usage (from the Final Project folder):
  1. make the sounds:
     .venv/bin/python scripts/listening_test.py make OUT_DIR file:time [file:time ...]
  2. one listener rates them (a window; about 10 minutes for 5 items):
     .venv/bin/python scripts/listening_test.py run OUT_DIR NAME
  3. results of all listeners so far:
     .venv/bin/python scripts/listening_test.py summary OUT_DIR

The items used in this project are tracks of the EBU SQAM CD
(TECH3253_SQAM_FLAC.zip): 08.flac:32.60 (violin), 09.flac:46.90 (viola),
10.flac:38.65 and 10.flac:58.10 (cello), 21.flac:15.10 (trumpet). These
points were picked because the real note goes on with the same pitch and
level for 2 s (checked on the spectrograms).
"""

import csv
import glob
import json
import os
import random
import sys
import tkinter as tk

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from scipy.stats import t as t_dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from audiopause.baselines import loop_hold, random_phase_hold, sine_noise_hold  # noqa: E402

BEFORE, AFTER, FADE = 1.0, 2.0, 0.03       # seconds
CONDITIONS = ["reference", "sine+noise", "loop 50 ms", "random phase", "anchor"]


# ---------------------------------------------------------------- make
def make(out_dir, specs):
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for spec in specs:
        path, _, tp = spec.rpartition(":")
        x, fs = sf.read(path, always_2d=True)
        p = int(float(tp) * fs)
        b, n, f = int(BEFORE * fs), int(AFTER * fs), int(FADE * fs)
        if p - b < 0 or p + n > len(x):
            sys.exit(f"{spec}: needs {BEFORE:g} s before and {AFTER:g} s after the pause")
        ref = x[p - b:p + n]
        fade_in = np.sin(0.5 * np.pi * np.linspace(0, 1, f))[:, None]

        def held(h):
            return np.concatenate([x[p - b:p], x[p:p + f] * (1 - fade_in) + h[:f] * fade_in,
                                   h[f:n]])
        sos = butter(10, 3500, btype="low", fs=fs, output="sos")
        versions = {
            "reference": ref,
            "sine+noise": held(sine_noise_hold(x, fs, p, n, seed=0)),
            "loop 50 ms": held(loop_hold(x, fs, p, n)),
            "random phase": held(random_phase_hold(x, fs, p, n, seed=0)),
            "anchor": sosfiltfilt(sos, ref, axis=0),
        }
        peak = max(np.abs(v).max() for v in versions.values())
        gain = 0.95 / peak if peak > 0.95 else 1.0
        end = np.cos(0.5 * np.pi * np.linspace(0, 1, int(0.05 * fs)))[:, None]
        name = f"{os.path.splitext(os.path.basename(path))[0]}_{float(tp):g}s"
        for c, v in versions.items():
            v = v * gain
            v[-len(end):] *= end                       # 50 ms fade at the end
            sf.write(os.path.join(out_dir, f"{name}_{c.replace(' ', '_')}.wav"), v, fs)
        items.append({"name": name, "file": os.path.abspath(path), "time": float(tp)})
        print(f"{name}: {len(versions)} versions")
    with open(os.path.join(out_dir, "items.json"), "w") as fh:
        json.dump({"items": items, "conditions": CONDITIONS}, fh, indent=1)
    print(f"wrote {len(items)} items to {os.path.abspath(out_dir)}")


# ---------------------------------------------------------------- run
def run(out_dir, listener):
    import sounddevice as sd
    from audiopause.player import (ACCENT, BG, MUTED, PANEL, SMALL_FONT, TEXT, UI_FONT,
                                   Pill, Slider, Panel)

    with open(os.path.join(out_dir, "items.json")) as fh:
        items = json.load(fh)["items"]
    rnd = random.Random()
    rnd.shuffle(items)
    out_path = os.path.join(out_dir, f"ratings_{listener}.csv")
    rows = []

    root = tk.Tk()
    root.title("Audio Pause - listening test")
    root.configure(bg=BG)
    root.geometry("640x470")
    head = tk.Label(root, bg=BG, fg=TEXT, font=UI_FONT, anchor="w")
    head.pack(fill="x", padx=18, pady=(14, 2))
    tk.Label(root, bg=BG, fg=MUTED, font=SMALL_FONT, justify="left", anchor="w",
             wraplength=600,
             text="Each sound plays 1 s of a recording and then holds it for 2 s. "
                  "Rate how close each version is to the Reference: 100 = the same, "
                  "0 = very different. One of the versions is the Reference itself.").pack(
        fill="x", padx=18)
    panel = Panel(root)
    panel.pack(fill="x", padx=16, pady=12)
    body = panel.inner
    state = {}

    def play(path):
        y, fs = sf.read(path)
        sd.stop()
        sd.play(y, fs)

    def show(k):
        for w in body.winfo_children():
            w.destroy()
        if k == len(items):
            with open(out_path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["listener", "item", "condition", "score"])
                w.writerows(rows)
            head.config(text="Done. Thank you!")
            tk.Label(body, text=f"Saved {os.path.basename(out_path)}", bg=PANEL, fg=ACCENT,
                     font=UI_FONT).pack(pady=20)
            return
        item = items[k]
        head.config(text=f"Item {k + 1} of {len(items)}")
        conds = CONDITIONS[:]
        rnd.shuffle(conds)
        state["k"], state["conds"], state["sliders"] = k, conds, []
        wav = lambda c: os.path.join(out_dir, f"{item['name']}_{c.replace(' ', '_')}.wav")
        Pill(body, "▶  Reference", lambda: play(wav("reference"))).pack(anchor="w", pady=(0, 8))
        for letter, c in zip("ABCDE", conds):
            row = tk.Frame(body, bg=PANEL)
            row.pack(fill="x", pady=3)
            Pill(row, f"▶  {letter}", lambda c=c: play(wav(c)), height=26).pack(side="left")
            label = tk.Label(row, text="50", bg=PANEL, fg=TEXT, font=SMALL_FONT, width=4)
            sl = Slider(row, 0, 100, 1, 50,
                        lambda v, lab=label: lab.config(text=f"{int(v)}"), width=380)
            sl.pack(side="left", padx=(12, 6))
            label.pack(side="left")
            state["sliders"].append(sl)

    def next_item():
        sd.stop()
        item = items[state["k"]]
        for c, sl in zip(state["conds"], state["sliders"]):
            rows.append([listener, item["name"], c, int(sl.value)])
        show(state["k"] + 1)

    bar = tk.Frame(root, bg=BG)
    bar.pack(fill="x", padx=16, pady=(0, 14))
    Pill(bar, "■  Stop", sd.stop).pack(side="left")
    Pill(bar, "Next  →", lambda: next_item() if state["k"] < len(items) else None).pack(
        side="right")
    show(0)
    root.mainloop()


# ---------------------------------------------------------------- summary
def summary(out_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "ratings_*.csv"))):
        with open(path) as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        sys.exit("no ratings yet")
    listeners = sorted({r["listener"] for r in rows})
    # BS.1534-3 post-screening: drop a listener who rated the hidden
    # reference below 90 for more than 15 % of the items.
    kept = []
    for who in listeners:
        refs = [int(r["score"]) for r in rows if r["listener"] == who
                and r["condition"] == "reference"]
        bad = sum(s < 90 for s in refs) / max(len(refs), 1)
        (kept.append(who) if bad <= 0.15 else
         print(f"left out {who}: hidden reference below 90 in {bad:.0%} of items"))
    print(f"{len(kept)} of {len(listeners)} listeners kept")
    if not kept:
        return
    print(f"{'condition':14s} {'mean':>6s} {'95% CI':>15s} {'n':>4s}")
    for c in CONDITIONS:
        s = np.array([int(r["score"]) for r in rows
                      if r["condition"] == c and r["listener"] in kept], dtype=float)
        if len(s) < 2:
            print(f"{c:14s} {s.mean() if len(s) else float('nan'):6.1f}")
            continue
        h = t_dist.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))
        print(f"{c:14s} {s.mean():6.1f} {s.mean() - h:7.1f}-{s.mean() + h:5.1f} {len(s):4d}")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("make", "run", "summary"):
        print(__doc__)
        sys.exit(1)
    cmd, out_dir = sys.argv[1], sys.argv[2]
    if cmd == "make":
        make(out_dir, sys.argv[3:])
    elif cmd == "run":
        run(out_dir, sys.argv[3] if len(sys.argv) > 3 else "listener")
    else:
        summary(out_dir)


if __name__ == "__main__":
    main()
