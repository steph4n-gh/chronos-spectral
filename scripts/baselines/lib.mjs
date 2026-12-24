// Scene registry and scoring shared by the external-baseline scripts. Every metric comes from the project's own
// harnesses (scripts/calibrate_mp4.mjs, scripts/benchmark_1000.mjs); nothing here defines a metric.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
export const RESULTS_DIR = path.join(ROOT, 'scripts', 'baselines', 'results');
export const DEFAULT_WORK_DIR = path.join(ROOT, 'target', 'baselines');

export function parseArgs(allowed) {
  const out = {};
  for (const arg of process.argv.slice(2)) {
    const m = /^--([a-z-]+)(?:=(.*))?$/.exec(arg);
    if (!m || !allowed.includes(m[1])) {
      console.error(`Unknown argument: ${arg} (allowed: ${allowed.map((a) => `--${a}=`).join(' ')})`);
      process.exit(1);
    }
    out[m[1]] = m[2] ?? true;
  }
  return out;
}

// Both harnesses parse process.argv while loading and exit on flags they do not know.
const savedArgv = process.argv;
process.argv = savedArgv.slice(0, 2);
export const cal = await import('../calibrate_mp4.mjs');
export const bench = await import('../benchmark_1000.mjs');
process.argv = savedArgv;

const DENSE = {
  Q1_vortex_swarm_1200: () => bench.createQ1VortexScene(),
  Q2_murmuration_1200: () => bench.createQ2MurmurationScene(),
  Q3_modal_beam_1152: () => bench.createQ3ModalBeamScene(),
  SWEEP_1536: () => bench.createSweepScene(1536),
};
export const STARLING = 'Q4_starling_murmuration_1000';
export const STARLING_SAMPLE_FRAMES = [30, 90, 150, 210, 270, 330];

const REAL_SCENES = cal.CORE_CLIPS.flatMap((clip) =>
  [
    ['sd', 320, 180],
    ['hd', 640, 360],
  ].map(([res, w, h]) => ({
    scene: `${clip.file.replace('.mp4', '')}@${res}`,
    family: 'real',
    clip,
    resMode: res === 'hd' ? 1 : 0,
    w,
    h,
    fps: clip.fps,
  }))
);
const DENSE_SCENES = Object.keys(DENSE).map((scene) => ({ scene, family: 'dense', w: 640, h: 360, fps: 30 }));
const STARLING_SCENE = { scene: STARLING, family: 'starling', w: 640, h: 360, fps: 30 };
export const SCENES = [...REAL_SCENES, ...DENSE_SCENES, STARLING_SCENE];

export function selectScenes(filter) {
  if (!filter || filter === true) return SCENES;
  const wanted = String(filter).split(',');
  const picked = SCENES.filter((s) => wanted.some((w) => s.scene.includes(w) || s.family === w));
  if (picked.length === 0) throw new Error(`No scene matches ${filter}`);
  return picked;
}

const denseCache = new Map();
export function denseScene(scene) {
  if (!denseCache.has(scene)) denseCache.set(scene, DENSE[scene]());
  return denseCache.get(scene);
}

export function renderDenseFrame(rgba, sceneName, f) {
  bench.clearFrameDarkBg(rgba);
  for (const p of denseScene(sceneName).gtFrames[f]) {
    bench.stampParticleBlob(rgba, 640, 360, p.x, p.y, p.gtId, Boolean(p.heroDrifter));
  }
}

/** Reads an exported raw RGBA scene one frame at a time. */
export class RawScene {
  constructor(framesDir, scene) {
    this.meta = JSON.parse(fs.readFileSync(path.join(framesDir, `${scene}.json`), 'utf8'));
    this.fd = fs.openSync(path.join(framesDir, `${scene}.rgba`), 'r');
    this.frameBytes = this.meta.w * this.meta.h * 4;
  }
  read(f, buf) {
    const n = fs.readSync(this.fd, buf, 0, this.frameBytes, f * this.frameBytes);
    if (n !== this.frameBytes) throw new Error(`Short read at frame ${f}: ${n}/${this.frameBytes}`);
  }
  close() {
    fs.closeSync(this.fd);
  }
}

// ---- Scoring. `frames[f]` is the tracker's output for source frame f: an array of [track_id, x, y] in pixels of
// the scene resolution, pixel centres at integer coordinates.

// calibrate_mp4.mjs scores the kernel's display frame f - K (K = 8) from frame 14 on, so a clip of N frames is
// scored on 14 .. N-1-K. Every tracker is scored on that window.
const REAL_FIRST_FRAME = 14;
const REAL_LOOKAHEAD = 8;
const DENSE_FIRST_FRAME = 3;
// calibrate_mp4.mjs calls a track a static pin when its extent stays below 4.5 px (at 320x180).
const STATIC_EXTENT_SD_PX = 4.5;

export function gtFramesOf(s, numFrames) {
  if (s.family === 'dense') return denseScene(s.scene).gtFrames;
  const acc = cal.createClipAccumulator(s.clip, s.w, s.h);
  return Array.from({ length: numFrames }, (_, f) => acc.gtByFrame.get(f) || []);
}

export function dropStaticTracks(frames, w) {
  const ext = new Map();
  for (const fr of frames) {
    for (const [tid, x, y] of fr) {
      const e = ext.get(tid);
      if (!e) ext.set(tid, [x, x, y, y]);
      else {
        e[0] = Math.min(e[0], x);
        e[1] = Math.max(e[1], x);
        e[2] = Math.min(e[2], y);
        e[3] = Math.max(e[3], y);
      }
    }
  }
  const limit = (STATIC_EXTENT_SD_PX * w) / 320;
  const moving = (tid) => {
    const e = ext.get(tid);
    return Math.hypot(e[1] - e[0], e[3] - e[2]) >= limit;
  };
  return frames.map((fr) => fr.filter(([tid]) => moving(tid)));
}

function scoreReal(s, frames) {
  const gt = gtFramesOf(s, frames.length);
  const mot = cal.createMotState();
  for (let f = REAL_FIRST_FRAME; f < frames.length - REAL_LOOKAHEAD; f++) {
    cal.recordMotFrame(
      mot,
      gt[f],
      frames[f].map(([tid, x, y]) => ({ tid, fx: x, fy: y }))
    );
  }
  const m = cal.finalizeMotStats(mot);
  const nFrames = frames.length - REAL_LOOKAHEAD - REAL_FIRST_FRAME;
  return {
    recallPct: m.recallPct,
    precisionPct: m.precisionPct,
    rmsePx: m.rmsePx,
    idsw: m.gtIdSwaps,
    frag: m.gtFrags,
    motaPct: m.motaPct,
    hotaPct: m.hota ? 100 * m.hota.hota : null,
    detAPct: m.hota ? 100 * m.hota.detA : null,
    assAPct: m.hota ? 100 * m.hota.assA : null,
    gtTotal: m.gtTotal,
    gtMatched: m.gtMatched,
    fp: m.gtUnmatchedFp,
    predTotal: m.gtPredTotal,
    predPerFrame: m.gtPredTotal / nFrames,
  };
}

function scoreDense(s, frames) {
  const gt = denseScene(s.scene).gtFrames;
  const ev = bench.createClearMotEvaluator(4.5);
  let peak = 0;
  for (let f = DENSE_FIRST_FRAME; f < gt.length; f++) {
    peak = Math.max(peak, frames[f].length);
    ev.update(
      gt[f],
      frames[f].map(([tid, x, y]) => ({ tid, x, y }))
    );
  }
  const m = ev.summary();
  if (m.duplicateTidCount || m.nonFiniteTrackCount) throw new Error(`Malformed tracks for ${s.scene}`);
  return {
    recallPct: m.recallPct,
    precisionPct: m.precisionPct,
    rmsePx: m.rmsePx,
    idsw: m.idsw,
    frag: m.frag,
    motaPct: m.motaPct,
    hotaPct: 100 * m.hota,
    detAPct: 100 * m.detA,
    assAPct: 100 * m.assA,
    gtTotal: m.gtTotal,
    gtMatched: m.gtMatched,
    fp: m.fp,
    predTotal: m.gtPredTotal,
    predPerFrame: m.gtPredTotal / (gt.length - DENSE_FIRST_FRAME),
    predPeak: peak,
  };
}

/** The harness's moving-dark-feature precision proxy; there is no bird ground truth. */
function scoreStarling(framesDir, frames) {
  const raw = new RawScene(framesDir, STARLING);
  const cur = new Uint8Array(raw.frameBytes);
  const prev = new Uint8Array(raw.frameBytes);
  const precisions = [];
  let matched = 0;
  for (const f of STARLING_SAMPLE_FRAMES) {
    raw.read(f, cur);
    raw.read(f - 1, prev);
    const tracks = frames[f].map(([tid, x, y]) => ({ tid, x, y }));
    const p = bench.measureStarlingDarkExtremaPrecision(cur, prev, tracks);
    precisions.push(p);
    matched += p * tracks.length;
  }
  raw.close();
  const counts = frames.slice(20).map((fr) => fr.length);
  return {
    proxyPrecisionPct: (100 * precisions.reduce((a, b) => a + b, 0)) / precisions.length,
    proxyMatchedPerSampledFrame: matched / precisions.length,
    predPerFrame: counts.reduce((a, b) => a + b, 0) / counts.length,
    predPeak: Math.max(...frames.map((fr) => fr.length)),
    uniqueTrackIds: new Set(frames.flatMap((fr) => fr.map((t) => t[0]))).size,
  };
}

export function scoreTracks(s, frames, framesDir) {
  if (s.family === 'real') return scoreReal(s, frames);
  if (s.family === 'dense') return scoreDense(s, frames);
  return scoreStarling(framesDir, frames);
}
