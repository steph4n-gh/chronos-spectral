#!/usr/bin/env node
// Scores every track file under --tracks with the project's metric code and writes results/accuracy.json:
//   node scripts/baselines/score_tracks.mjs [--frames=DIR] [--tracks=DIR] [--out=FILE]
// `metrics` counts every emitted track. `movingOnly` first drops, for every tracker alike, tracks whose whole-life
// extent stays below calibrate_mp4.mjs's static-pin limit (4.5 px at 320x180, 9 px at 640x360); real clips only.

import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_WORK_DIR, RESULTS_DIR, SCENES, dropStaticTracks, parseArgs, scoreTracks } from './lib.mjs';

const args = parseArgs(['frames', 'tracks', 'out']);
const framesDir = path.resolve(args.frames || path.join(DEFAULT_WORK_DIR, 'frames'));
const tracksDir = path.resolve(args.tracks || path.join(DEFAULT_WORK_DIR, 'tracks'));
const outFile = path.resolve(args.out || path.join(RESULTS_DIR, 'accuracy.json'));
const round = (m) => Object.fromEntries(Object.entries(m).map(([k, v]) => [k, typeof v === 'number' ? Number(v.toFixed(4)) : v]));
const fmt = (v, d = 1) => (v === null || v === undefined ? '-' : v.toFixed(d));

const rows = [];
for (const s of SCENES) {
  for (const tracker of fs.readdirSync(tracksDir).sort()) {
    const file = path.join(tracksDir, tracker, `${s.scene}.json`);
    if (!fs.existsSync(file)) continue;
    const t = JSON.parse(fs.readFileSync(file, 'utf8'));
    const row = { scene: s.scene, family: s.family, tracker, device: t.device ?? 'cpu', lookaheadFrames: t.lookaheadFrames };
    row.metrics = round(scoreTracks(s, t.frames, framesDir));
    if (s.family === 'real') row.movingOnly = round(scoreTracks(s, dropStaticTracks(t.frames, s.w), framesDir));
    rows.push(row);
    const line = (m) =>
      s.family === 'starling'
        ? `proxyPrec ${fmt(m.proxyPrecisionPct)} matched ${fmt(m.proxyMatchedPerSampledFrame, 0)} pred/f ${fmt(m.predPerFrame, 0)} ids ${m.uniqueTrackIds}`
        : `R ${fmt(m.recallPct)} P ${fmt(m.precisionPct)} RMSE ${fmt(m.rmsePx, 2)} IDSW ${m.idsw} MOTA ${fmt(m.motaPct)} HOTA ${fmt(m.hotaPct)} pred/f ${fmt(m.predPerFrame)}`;
    console.log(`${s.scene.padEnd(30)} ${tracker.padEnd(27)} ${line(row.metrics)}${row.movingOnly ? `  || moving: ${line(row.movingOnly)}` : ''}`);
  }
}
fs.mkdirSync(path.dirname(outFile), { recursive: true });
fs.writeFileSync(outFile, `${JSON.stringify(rows, null, 1)}\n`);
