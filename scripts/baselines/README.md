# External baselines

Runs standard external trackers on the inputs `scripts/calibrate_mp4.mjs` and `scripts/benchmark_1000.mjs` use, and
scores them with those scripts' own metric code. Method, results and limits: [docs/EXTERNAL_BASELINES.md](../../docs/EXTERNAL_BASELINES.md).

## Reproduce

Needs Node.js 22+, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/) and about 4 GB of free disk. Everything large goes to
`target/baselines/`, which is gitignored. Run from the repository root.

```bash
export UV_CACHE_DIR=$PWD/target/baselines/uv-cache UV_PYTHON_INSTALL_DIR=$PWD/target/baselines/uv-python
uv venv -p 3.12 target/baselines/venv
uv pip install -p target/baselines/venv/bin/python -r scripts/baselines/requirements.txt
PY=target/baselines/venv/bin/python

node scripts/baselines/export_scenes.mjs                        # raw frames and ground truth (1.7 GB)
node scripts/baselines/run_chronos.mjs                          # kernel tracks
node scripts/baselines/run_chronos.mjs --scenes=real --fixed-lab-mode
node scripts/baselines/verify_evaluator.mjs                     # ground truth scores perfectly, kernel matches the harness
$PY scripts/baselines/test_trackers.py                          # Kalman filter against cv2.KalmanFilter

$PY scripts/baselines/run_baselines.py --trackers opencv-mog2-sort,opencv-otsu-sort,opencv-lk,trackpy,control-static-grid
$PY scripts/baselines/run_baselines.py --device mps --trackers yolo26n-bytetrack,yolo26n-bytetrack-lowconf,yolo26x-bytetrack,yolo26x-bytetrack-lowconf
node scripts/baselines/score_tracks.mjs                         # results/accuracy.json

$PY scripts/baselines/sensitivity.py
node scripts/baselines/score_tracks.mjs --tracks=target/baselines/tracks-sensitivity --out=scripts/baselines/results/sensitivity.json

$PY scripts/baselines/run_timing.py                             # results/timing.json, results/environment.json
$PY scripts/baselines/make_tables.py                            # the tables of the document
```

Without an Apple GPU use `--device cpu` (add `--threads 8` for accuracy runs) and drop the `mps` entries from
`run_timing.py`. `export_scenes.mjs` prints a SHA-256 per scene; compare it with `results/environment.json` first,
because a different FFmpeg can decode or scale to different pixels.

## Files

| File | Role |
| :--- | :--- |
| `lib.mjs` | Scene registry and scoring. Imports the metric functions and generators from the two harnesses. |
| `export_scenes.mjs` | Writes each scene as raw RGBA with its ground truth. |
| `run_chronos.mjs` | Runs `web/chronos_spectral.wasm` on the exported frames. |
| `trackers.py`, `bytetrack_lowconf.yaml` | The baselines and every parameter they use. |
| `run_baselines.py` | Runs baselines and writes `[track_id, x, y]` per frame. |
| `sensitivity.py` | One-at-a-time parameter changes to the SORT baselines. |
| `score_tracks.mjs`, `verify_evaluator.mjs`, `test_trackers.py` | Scoring and its checks. |
| `run_timing.py`, `make_tables.py` | Latency runs, and the markdown tables. |
| `requirements.in`, `requirements.txt` | Direct and fully pinned Python dependencies. |
| `results/` | `accuracy.json`, `sensitivity.json`, `timing.json`, `environment.json` (versions, hashes, hardware). |

Ultralytics (code and YOLO26 weights) is AGPL-3.0. It is installed and called as an external tool: none of its code or
weights is in this repository, and nothing outside this directory uses it. The scripts turn off its usage analytics.
