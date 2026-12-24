#!/usr/bin/env python3
"""Runs external trackers over the exported frames and writes their tracks (or only timings with --timing).

python scripts/baselines/run_baselines.py [--trackers a,b] [--scenes real,Q1] [--device cpu|mps] [--threads 1]
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "target" / "baselines"

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=Path, default=WORK / "frames")
ap.add_argument("--out", type=Path, default=WORK / "tracks")
ap.add_argument("--weights", type=Path, default=WORK / "weights")
ap.add_argument("--trackers", default="all")
ap.add_argument("--scenes", default="")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--timing", action="store_true", help="omit tracks from the output")
args = ap.parse_args()
for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = str(args.threads)
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np

from trackers import TRACKERS, make_tracker

cv2.setNumThreads(args.threads)
names = list(TRACKERS) if args.trackers == "all" else args.trackers.split(",")
if any(n.startswith("yolo") for n in names):
    import torch
    from ultralytics.utils import SETTINGS
    from ultralytics.utils.events import events

    torch.set_num_threads(args.threads)
    SETTINGS.update(sync=False)  # no usage analytics
    events.enabled = False
    args.weights.mkdir(parents=True, exist_ok=True)

metas = [json.loads(p.read_text()) for p in sorted(args.frames.glob("*.json")) if not p.name.endswith(".gt.json")]
if args.scenes:
    wanted = args.scenes.split(",")
    metas = [m for m in metas if any(w in m["scene"] or w == m["family"] for w in wanted)]

for name in names:
    (args.out / name).mkdir(parents=True, exist_ok=True)
    for m in metas:
        if m["family"] not in TRACKERS[name][1]:
            continue
        rgba = np.empty((m["h"], m["w"], 4), np.uint8)
        n = min(m["numFrames"], args.max_frames or m["numFrames"])
        video = open(args.frames / f"{m['scene']}.rgba", "rb", buffering=0)

        def read_bgr():
            assert video.readinto(rgba) == rgba.nbytes
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

        # Untimed warm-up on the first 10 frames (allocations, JIT, graph compilation), then a fresh tracker.
        warm = make_tracker(name, m["family"], m["w"], args.weights, args.device)
        for _ in range(min(10, n)):
            warm.step(read_bgr())
        video.seek(0)
        tracker = make_tracker(name, m["family"], m["w"], args.weights, args.device)
        frames, ms = [], []
        for _ in range(n):
            bgr = read_bgr()
            t0 = time.perf_counter()
            out = tracker.step(bgr)
            ms.append(round((time.perf_counter() - t0) * 1e3, 3))
            frames.append([[int(t), round(float(x), 3), round(float(y), 3)] for t, x, y in out])
        video.close()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
        rec = {
            "tracker": name,
            "scene": m["scene"],
            "device": args.device,
            "threads": args.threads,
            "lookaheadFrames": 0,
            "peakRssBytes": rss if os.uname().sysname == "Darwin" else rss * 1024,
            "stepMs": {"track": ms},
        }
        if not args.timing:
            rec["frames"] = frames
        (args.out / name / f"{m['scene']}.json").write_text(json.dumps(rec))
        print(f"{name} {m['scene']}: {n} frames, p50 {np.median(ms):.2f} ms, {sum(map(len, frames)) / n:.1f} tracks/frame", flush=True)
