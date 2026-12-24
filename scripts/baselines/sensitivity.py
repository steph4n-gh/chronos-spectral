#!/usr/bin/env python3
"""One-at-a-time parameter changes to the SORT baselines, to show how much their scores depend on our settings.

python scripts/baselines/sensitivity.py [--frames DIR] [--out DIR]
node scripts/baselines/score_tracks.mjs --tracks=<out> --out=scripts/baselines/results/sensitivity.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from trackers import TRACKERS, make_tracker

WORK = Path(__file__).resolve().parents[2] / "target" / "baselines"
ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=Path, default=WORK / "frames")
ap.add_argument("--out", type=Path, default=WORK / "tracks-sensitivity")
args = ap.parse_args()

for path in sorted(args.frames.glob("*.json")):
    if path.name.endswith(".gt.json"):
        continue
    m = json.loads(path.read_text())
    real = m["family"] == "real"
    gate = 50.0 * m["w"] / 640 if real else 8.0
    variants = {
        "default": {},
        "gate-half": {"gate_px": gate / 2},
        "gate-double": {"gate_px": gate * 2},
        "max-age-1": {"max_age": 1},
        "max-age-3x": {"max_age": 30 if real else 9},
        "q-vel-1": {"q_vel": 1.0},
        "min-hits-1": {"min_hits": 1},
        "no-shadow-label": {"detect_shadows": False},
    }
    video = np.memmap(args.frames / f"{m['scene']}.rgba", np.uint8, "r", shape=(m["numFrames"], m["h"], m["w"], 4))
    for name in ("opencv-mog2-sort", "opencv-otsu-sort"):
        if m["family"] not in TRACKERS[name][1]:
            continue
        for variant, override in variants.items():
            if variant == "no-shadow-label" and "mog2" not in name:
                continue
            tracker = make_tracker(name, m["family"], m["w"], **override)
            frames = [tracker.step(cv2.cvtColor(f, cv2.COLOR_RGBA2BGR)) for f in video]
            rows = [[[int(t), round(float(x), 3), round(float(y), 3)] for t, x, y in fr] for fr in frames]
            out = args.out / f"{name}+{variant}"
            out.mkdir(parents=True, exist_ok=True)
            rec = {"tracker": name, "variant": variant, "scene": m["scene"], "lookaheadFrames": 0, "frames": rows}
            (out / f"{m['scene']}.json").write_text(json.dumps(rec))
    print(m["scene"], flush=True)
