#!/usr/bin/env python3
"""Interleaved latency runs of every tracker; writes results/timing.json and results/environment.json.

python scripts/baselines/run_timing.py [--repeats 3] [--frames DIR] [--weights DIR] [--out DIR]

Each repeat runs every configuration in its own process, in alternating order. The timed region is one frame already
in memory to that frame's tracks. CPU rows use one thread. Medians and p95 are per scene, then the median of repeats.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "target" / "baselines"
ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=Path, default=WORK / "frames")
ap.add_argument("--weights", type=Path, default=WORK / "weights")
ap.add_argument("--out", type=Path, default=WORK / "timing")
ap.add_argument("--repeats", type=int, default=3)
args = ap.parse_args()

# The detector's cost does not depend on frame content or source resolution (every input is letterboxed to 640 px),
# so it is timed on the HD clips and two dense scenes only.
YOLO_SCENES = "@hd,Q1,SWEEP"
CONFIGS = [("chronos", "cpu")]
CONFIGS += [(t, "cpu") for t in ("opencv-mog2-sort", "opencv-otsu-sort", "opencv-lk", "trackpy")]
CONFIGS += [(t, d) for t in ("yolo26n-bytetrack", "yolo26x-bytetrack") for d in ("cpu", "mps")]


def run(tracker, device, out):
    if tracker == "chronos":
        cmd = ["node", HERE / "run_chronos.mjs", f"--frames={args.frames}", f"--out={out}", "--timing"]
    else:
        cmd = [sys.executable, HERE / "run_baselines.py", "--frames", args.frames, "--weights", args.weights]
        cmd += ["--out", out, "--trackers", tracker, "--device", device, "--threads", "1", "--timing"]
        if tracker.startswith("yolo"):
            cmd += ["--scenes", YOLO_SCENES]
    subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.DEVNULL)


samples, rss, loads = {}, {}, []
for rep in range(args.repeats):
    loads.append({"repeat": rep, "when": "before", "loadavg": os.getloadavg()})
    for tracker, device in CONFIGS if rep % 2 == 0 else CONFIGS[::-1]:
        out = args.out / f"rep{rep}" / device
        run(tracker, device, out)
        for p in sorted((out / tracker).glob("*.json")):
            r = json.loads(p.read_text())
            total = np.array(r["stepMs"]["track"]) + np.array(r["stepMs"].get("ingest", 0.0))
            samples.setdefault((tracker, device, r["scene"]), []).append(
                {
                    "p50Ms": float(np.median(total)),
                    "p95Ms": float(np.percentile(total, 95)),
                    "p50TrackOnlyMs": float(np.median(r["stepMs"]["track"])),
                }
            )
            rss.setdefault((tracker, device), []).append(r["peakRssBytes"])
        print(rep, tracker, device, "load %.1f" % os.getloadavg()[0], flush=True)
    loads.append({"repeat": rep, "when": "after", "loadavg": os.getloadavg()})

rows = []
for (tracker, device, scene), reps in samples.items():
    row = {"tracker": tracker, "device": device, "scene": scene}
    row |= {k: round(median(r[k] for r in reps), 3) for k in reps[0]}
    row["p50MsPerRepeat"] = [round(r["p50Ms"], 3) for r in reps]
    rows.append(row)
result = {
    "threads": 1,
    "repeats": args.repeats,
    "loadavg": loads,
    "peakRssMiB": [
        {"tracker": t, "device": d, "peakRssMiB": round(max(v) / 2**20, 1)} for (t, d), v in rss.items()
    ],
    "rows": rows,
}
results = HERE / "results"
results.mkdir(exist_ok=True)
(results / "timing.json").write_text(json.dumps(result, indent=1) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_line(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0]


wasm = ROOT / "web" / "chronos_spectral.wasm"
weights = sorted(args.weights.glob("*.pt"))
environment = {
    "cpu": first_line("sysctl", "-n", "machdep.cpu.brand_string") if platform.system() == "Darwin" else platform.processor(),
    "os": platform.platform(),
    "python": platform.python_version(),
    "node": first_line("node", "--version"),
    "ffmpeg": first_line("ffmpeg", "-version").split(" Copyright")[0],
    "packages": {p: version(p) for p in ("numpy", "scipy", "opencv-python", "trackpy", "numba", "torch", "ultralytics", "lap")},
    "wasm": {"bytes": wasm.stat().st_size, "sha256": sha256(wasm)},
    "weights": {w.name: {"bytes": w.stat().st_size, "sha256": sha256(w)} for w in weights},
    "frames": {
        m["scene"]: {k: m[k] for k in ("numFrames", "w", "h", "fps", "rgbaSha256")}
        for m in (json.loads(p.read_text()) for p in sorted(args.frames.glob("*.json")) if not p.name.endswith(".gt.json"))
    },
}
(results / "environment.json").write_text(json.dumps(environment, indent=1) + "\n")
