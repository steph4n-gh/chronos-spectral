#!/usr/bin/env node
// Checks the scoring path before any baseline is scored:
//   1. ground truth fed back as tracks must score perfectly on every scene;
//   2. tracks written by run_chronos.mjs must score exactly what the project's harnesses print for the same clip.
//   node scripts/baselines/verify_evaluator.mjs [--frames=DIR] [--tracks=DIR]

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_WORK_DIR, ROOT, SCENES, gtFramesOf, parseArgs, scoreTracks } from './lib.mjs';

const args = parseArgs(['frames', 'tracks']);
const framesDir = path.resolve(args.frames || path.join(DEFAULT_WORK_DIR, 'frames'));
const tracksDir = path.resolve(args.tracks || path.join(DEFAULT_WORK_DIR, 'tracks'));
let failures = 0;
const check = (label, ok, detail) => {
  if (!ok) failures++;
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}: ${detail}`);
};

console.log('Ground truth scored as a tracker');
for (const s of SCENES.filter((x) => x.family !== 'starling')) {
  const { numFrames } = JSON.parse(fs.readFileSync(path.join(framesDir, `${s.scene}.json`), 'utf8'));
  const m = scoreTracks(s, gtFramesOf(s, numFrames).map((fr) => fr.map((g) => [g.gtId + 1, g.x, g.y])), framesDir);
  const ok = m.recallPct === 100 && m.fp === 0 && m.rmsePx === 0 && m.idsw === 0 && Math.abs(m.hotaPct - 100) < 1e-9;
  check(s.scene, ok, `recall ${m.recallPct}% rmse ${m.rmsePx} idsw ${m.idsw} hota ${m.hotaPct.toFixed(3)}% (gt ${m.gtTotal})`);
}

const run = (script, ...a) => execFileSync(process.execPath, [path.join(ROOT, 'scripts', script), ...a], { encoding: 'utf8' });
const kernelScore = (s) => {
  const t = JSON.parse(fs.readFileSync(path.join(tracksDir, 'chronos', `${s.scene}.json`), 'utf8'));
  return scoreTracks(s, t.frames, framesDir);
};
const motRow = (m) =>
  `Recall=${m.recallPct.toFixed(1)}% (${m.gtMatched}/${m.gtTotal}) FP=${m.fp} MOTA=${m.motaPct.toFixed(1)}% RMSE=${m.rmsePx.toFixed(2)} HOTA=${m.hotaPct.toFixed(1)}% IDSW=${m.idsw} Frag=${m.frag}`;
const parseMot = (line) => {
  const g = /Recall=(\S+ \(\d+\/\d+\)).*?FP=(\d+)\).*?MOTA=(\S+).*?RMSE\(MOTP\)=(\S+) px.*?HOTA=(\S+).*?IDSW=(\d+) \| Frag=(\d+)/.exec(line);
  return `Recall=${g[1]} FP=${g[2]} MOTA=${g[3]} RMSE=${g[4]} HOTA=${g[5]} IDSW=${g[6]} Frag=${g[7]}`;
};

console.log('Kernel tracks scored here against the harness printout');
for (const [res, flag] of [['sd', []], ['hd', ['--hd']]]) {
  const lines = run('calibrate_mp4.mjs', ...flag).split('\n');
  for (const s of SCENES.filter((x) => x.family === 'real' && x.scene.endsWith(res))) {
    const at = lines.findIndex((l) => l.startsWith(`[${s.clip.file} |`));
    const want = parseMot(lines.slice(at).find((l) => l.includes('Display+Coast')));
    const got = motRow(kernelScore(s));
    check(s.scene, got === want, got === want ? got : `${got}\n         harness: ${want}`);
  }
}
const lines = run('benchmark_1000.mjs', '--only=Q1,Q2,Q3,Q4,SWEEP').split('\n');
for (const s of SCENES.filter((x) => x.family === 'dense')) {
  const m = kernelScore(s);
  let want;
  let got;
  if (s.scene.startsWith('SWEEP')) {
    const c = lines.find((l) => /^\s+1536 \|/.test(l)).split('|').map((v) => v.trim());
    want = `Recall=${c[4]} MOTA=${c[5]} RMSE=${c[6]} HOTA=${c[7]}`;
    got = `Recall=${m.recallPct.toFixed(1)}% MOTA=${m.motaPct.toFixed(1)}% RMSE=${m.rmsePx.toFixed(3)} HOTA=${m.hotaPct.toFixed(1)}%`;
  } else {
    const at = lines.findIndex((l) => l.startsWith(`[${s.scene.slice(0, 2)}:`));
    want = parseMot(lines.slice(at).find((l) => l.includes('CLEAR-MOT')));
    got = motRow(m);
  }
  check(s.scene, got === want, got === want ? got : `${got}\n         harness: ${want}`);
}
{
  const s = SCENES.find((x) => x.family === 'starling');
  const want = /movingDarkFeat1to1Prec=(\S+)%/.exec(lines.join('\n'))[1];
  const got = kernelScore(s).proxyPrecisionPct.toFixed(1);
  check(s.scene, got === want, `proxy precision ${got}% (harness ${want}%)`);
}
console.log(failures === 0 ? 'All checks passed.' : `${failures} check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
