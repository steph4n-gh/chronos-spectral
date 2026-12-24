#!/usr/bin/env node
// Runs the committed web/chronos_spectral.wasm over exported scenes and writes its tracks in the common format:
//   node scripts/baselines/run_chronos.mjs [--frames=DIR] [--out=DIR] [--scenes=...] [--fixed-lab-mode] [--timing]
// Kernel settings, warm-up and output set are those of the project's harnesses: hero tracks (display position at
// f - K, coasted tracks included) on the MP4 clips, confirmed micro-tracks on the dense scenes.
// --fixed-lab-mode keeps lab mode 0 on every clip instead of the harness's per-clip mode.

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { DEFAULT_WORK_DIR, ROOT, RawScene, bench, cal, parseArgs, selectScenes } from './lib.mjs';

const args = parseArgs(['frames', 'out', 'scenes', 'fixed-lab-mode', 'timing']);
const framesDir = path.resolve(args.frames || path.join(DEFAULT_WORK_DIR, 'frames'));
const outDir = path.resolve(args.out || path.join(DEFAULT_WORK_DIR, 'tracks'));
const tracker = args['fixed-lab-mode'] ? 'chronos-mode0' : 'chronos';
fs.mkdirSync(path.join(outDir, tracker), { recursive: true });
const round3 = (v) => Math.round(v * 1000) / 1000;

function heroTracks(telem) {
  const out = [];
  for (let m = 0; m < 16; m++) {
    const base = 32 + m * 56;
    if (telem[base] > 0.5) out.push([Math.round(telem[base + 1]), telem[base + 2], telem[base + 3]]);
  }
  return out;
}

for (const s of selectScenes(args.scenes)) {
  const raw = new RawScene(framesDir, s.scene);
  const { numFrames, fps } = raw.meta;
  const dtSec = 1.0 / fps;
  const buf = new Uint8Array(raw.frameBytes);
  const frames = Array.from({ length: numFrames }, () => []);
  const tickMs = [];
  const ingestMs = [];

  const step = (sess, f) => {
    raw.read(f, buf);
    const t0 = performance.now();
    sess.ringViews[f % 12].set(buf);
    sess.exp.chronos_set_ingest_pts(f * dtSec);
    const t1 = performance.now();
    sess.exp.chronos_pre_tick(dtSec);
    sess.solveLanczos();
    sess.exp.chronos_post_tick(dtSec);
    const t2 = performance.now();
    return [t1 - t0, t2 - t1];
  };
  const timed = (sess, f) => {
    const [a, b] = step(sess, f);
    ingestMs.push(round3(a));
    tickMs.push(round3(b));
  };

  let lookaheadFrames = 0;
  if (s.family === 'real') {
    const labMode = args['fixed-lab-mode'] ? 0 : s.clip.labMode;
    const warm = cal.acquirePooledWasmSession(0, s.resMode, null, labMode);
    for (let f = 0; f < Math.min(96, numFrames); f++) step(warm, f);
    const sess = cal.acquirePooledWasmSession(0, s.resMode, null, labMode);
    for (let f = 0; f < numFrames; f++) {
      timed(sess, f);
      lookaheadFrames = Math.round(sess.telem[1]);
      const fDisp = f - lookaheadFrames;
      if (fDisp >= 0) frames[fDisp] = heroTracks(sess.telem);
    }
  } else {
    const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(ROOT, 'web', 'chronos_spectral.wasm')));
    const wasm = { exp: instance.exports, mem: instance.exports.memory };
    await bench.warmupWasmAndLanczosJit(wasm);
    const swarmMode = s.family === 'starling' ? 1 : 2;
    const sess = bench.setupHdSession(wasm.exp, wasm.mem, swarmMode, 1);
    sess.exp = wasm.exp;
    for (let f = 0; f < numFrames; f++) {
      timed(sess, f);
      frames[f] = bench.readMicroTracksStrict(sess.microTracks).observed.map((t) => [t.tid, t.x, t.y]);
    }
  }
  raw.close();
  const out = {
    tracker,
    scene: s.scene,
    lookaheadFrames,
    peakRssBytes: process.resourceUsage().maxRSS * 1024,
    stepMs: { ingest: ingestMs, track: tickMs },
  };
  if (!args.timing) out.frames = frames;
  fs.writeFileSync(path.join(outDir, tracker, `${s.scene}.json`), JSON.stringify(out));
  const med = [...tickMs].sort((a, b) => a - b)[numFrames >> 1];
  console.log(`${tracker} ${s.scene}: ${numFrames} frames, kernel p50 ${med.toFixed(3)} ms`);
}
