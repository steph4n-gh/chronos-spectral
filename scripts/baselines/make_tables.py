#!/usr/bin/env python3
"""Prints the markdown tables of docs/EXTERNAL_BASELINES.md from results/*.json."""

import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
acc = json.loads((R / "accuracy.json").read_text())
sens = json.loads((R / "sensitivity.json").read_text())
timing = json.loads((R / "timing.json").read_text()) if (R / "timing.json").exists() else None

NAMES = {
    "chronos": "CHRONOS-SPECTRAL",
    "chronos-mode0": "CHRONOS-SPECTRAL, lab mode 0",
    "opencv-mog2-sort": "OpenCV MOG2 + SORT",
    "opencv-otsu-sort": "OpenCV Otsu + SORT",
    "opencv-lk": "OpenCV Shi-Tomasi + LK",
    "trackpy": "trackpy",
    "yolo26n-bytetrack": "YOLO26n + ByteTrack",
    "yolo26n-bytetrack-lowconf": "YOLO26n + ByteTrack, low conf",
    "yolo26x-bytetrack": "YOLO26x + ByteTrack",
    "yolo26x-bytetrack-lowconf": "YOLO26x + ByteTrack, low conf",
    "control-static-grid": "Control: static grid",
}
ORDER = list(NAMES)


def f(v, d=1, unit=""):
    return "-" if v is None else f"{v:,.{d}f}{unit}"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("| :--- |" + " ---: |" * (len(head) - 1))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def pick(scene, family=None):
    rows = [r for r in acc if r["scene"] == scene]
    return sorted(rows, key=lambda r: ORDER.index(r["tracker"]))


HEAD = ["Tracker", "Recall", "RMSE px", "IDSW", "Tracks/frame", "Precision", "MOTA", "HOTA"]


def metric_row(name, m):
    return [
        name, f(m["recallPct"], 1, "%"), f(m["rmsePx"], 2), f"{m['idsw']:,}", f(m["predPerFrame"]),
        f(m["precisionPct"], 1, "%"), f(m["motaPct"], 1, "%"), f(m["hotaPct"], 1, "%"),
    ]


REAL = ["juggling_ballistic", "roundabout_occlusion", "galileo_pendulum_peg", "harmonic_metronome_phase", "carom_billiards_impulses"]


def matrix(title, res, key, cell, trackers=ORDER):
    print(f"#### {title}\n")
    rows = []
    for t in trackers:
        ms = {r["scene"]: r[key] for r in acc if r["tracker"] == t and key in r}
        if f"{REAL[0]}@{res}" in ms:
            rows.append([NAMES[t]] + [cell(ms[f"{c}@{res}"]) for c in REAL])
    table(["Tracker"] + [f"`{c.split('_')[0]}`" for c in REAL], rows)


for res in ("hd", "sd"):
    matrix(f"{res.upper()}: recall / RMSE px / IDSW", res, "metrics",
           lambda m: f"{f(m['recallPct'], 1, '%')} / {f(m['rmsePx'], 2)} / {m['idsw']}")
    matrix(f"{res.upper()}: tracks per frame / precision / HOTA", res, "metrics",
           lambda m: f"{f(m['predPerFrame'])} / {f(m['precisionPct'], 1, '%')} / {f(m['hotaPct'], 1, '%')}")
matrix("HD, tracks that never move removed: recall / precision / HOTA", "hd", "movingOnly",
       lambda m: f"{f(m['recallPct'], 1, '%')} / {f(m['precisionPct'], 1, '%')} / {f(m['hotaPct'], 1, '%')}")

for scene in dict.fromkeys(r["scene"] for r in acc if r["family"] == "dense"):
    print(f"#### `{scene}`\n")
    table(HEAD, [metric_row(NAMES[r["tracker"]], r["metrics"]) for r in pick(scene)])

print("#### Q4\n")
table(
    ["Tracker", "Proxy precision", "Matched features per sampled frame", "Tracks/frame", "Peak", "Track IDs used"],
    [
        [NAMES[r["tracker"]], f(m["proxyPrecisionPct"], 1, "%"), f(m["proxyMatchedPerSampledFrame"], 0),
         f(m["predPerFrame"], 0), f(m["predPeak"], 0), f"{m['uniqueTrackIds']:,}"]
        for r in pick("Q4_starling_murmuration_1000") for m in [r["metrics"]]
    ],
)

print("### Sensitivity: range over the variants\n")
rows = []
for t in ("opencv-mog2-sort", "opencv-otsu-sort"):
    for scene in dict.fromkeys(r["scene"] for r in sens):
        rs = {r["tracker"].split("+")[1]: r["metrics"] for r in sens if r["scene"] == scene and r["tracker"].startswith(t)}
        if not rs or "recallPct" not in rs["default"]:
            continue
        cells = [NAMES[t] + f" `{scene}`"]
        for k, d in (("recallPct", 1), ("rmsePx", 2), ("idsw", 0), ("hotaPct", 1)):
            vs = {v: m[k] for v, m in rs.items() if m[k] is not None}
            if not vs:
                cells.append("-")
                continue
            lo, hi = min(vs, key=vs.get), max(vs, key=vs.get)
            cells.append(f"{f(rs['default'][k], d)} ({f(vs[lo], d)} {lo} .. {f(vs[hi], d)} {hi})")
        rows.append(cells)
table(["Baseline and scene", "Recall", "RMSE", "IDSW", "HOTA"], rows)

if timing:
    cells = {(r["tracker"], r["device"], r["scene"]): r for r in timing["rows"]}
    configs = list(dict.fromkeys((t, d) for t, d, _ in cells))
    rss = {(r["tracker"], r["device"]): r["peakRssMiB"] for r in timing["peakRssMiB"]}
    configs.sort(key=lambda c: (ORDER.index(c[0]), c[1]))
    for title, scenes in (
        ("HD clips", [f"{c}@hd" for c in REAL]),
        ("SD clips", [f"{c}@sd" for c in REAL]),
        ("dense", ["Q1_vortex_swarm_1200", "Q2_murmuration_1200", "Q3_modal_beam_1152", "SWEEP_1536", "Q4_starling_murmuration_1000"]),
    ):
        print(f"### Latency p50 / p95 ms, {title}\n")
        rows = []
        for c in configs:
            rs = [cells.get((*c, s)) for s in scenes]
            if any(rs):
                d = 2
                rows.append([f"{NAMES[c[0]]} ({c[1].upper()})"] + [f"{r['p50Ms']:.{d}f} / {r['p95Ms']:.{d}f}" if r else "-" for r in rs])
        table(["Tracker"] + [s.split("_")[0] for s in scenes], rows)
    print("### Peak RSS MiB\n")
    table(["Tracker", "Peak RSS"], [[f"{NAMES[c[0]]} ({c[1].upper()})", f(rss[c], 0)] for c in configs])
    print("loadavg", [[round(x, 1) for x in l["loadavg"]] for l in timing["loadavg"]])
