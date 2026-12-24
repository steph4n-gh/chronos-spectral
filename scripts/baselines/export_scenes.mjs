#!/usr/bin/env node
// Writes every benchmark scene as raw RGBA frames plus a metadata file, so all trackers read identical pixels:
//   node scripts/baselines/export_scenes.mjs [--out=target/baselines/frames] [--scenes=real|dense|starling|<substr>,..]
// MP4 clips go through calibrate_mp4.mjs / benchmark_1000.mjs streamMp4Frames() (ffmpeg, area scaling, bitexact);
// synthetic scenes through the Gate Q generators. The full set is about 1.7 GB.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_WORK_DIR, ROOT, bench, cal, denseScene, gtFramesOf, parseArgs, renderDenseFrame, selectScenes } from './lib.mjs';

const args = parseArgs(['out', 'scenes']);
const outDir = path.resolve(args.out || path.join(DEFAULT_WORK_DIR, 'frames'));
fs.mkdirSync(outDir, { recursive: true });

for (const s of selectScenes(args.scenes)) {
  const fd = fs.openSync(path.join(outDir, `${s.scene}.rgba`), 'w');
  const hash = crypto.createHash('sha256');
  let numFrames = 0;
  const write = (rgba) => {
    fs.writeSync(fd, rgba);
    hash.update(rgba);
    numFrames++;
  };
  if (s.family === 'real') {
    await cal.streamMp4Frames(path.join(ROOT, 'web', 'samples', s.clip.file), s.w, s.h, write);
  } else if (s.family === 'starling') {
    await bench.streamMp4Frames(bench.STARLING_MP4, s.w, s.h, write);
  } else {
    const rgba = new Uint8Array(s.w * s.h * 4);
    for (let f = 0; f < denseScene(s.scene).numFrames; f++) {
      renderDenseFrame(rgba, s.scene, f);
      write(rgba);
    }
  }
  fs.closeSync(fd);
  const meta = { scene: s.scene, family: s.family, w: s.w, h: s.h, fps: s.fps, numFrames, rgbaSha256: hash.digest('hex') };
  fs.writeFileSync(path.join(outDir, `${s.scene}.json`), `${JSON.stringify(meta, null, 2)}\n`);
  if (s.family !== 'starling') {
    const gt = gtFramesOf(s, numFrames).map((fr) => fr.map((g) => [g.gtId, g.x, g.y]));
    fs.writeFileSync(path.join(outDir, `${s.scene}.gt.json`), JSON.stringify(gt));
  }
  console.log(`${s.scene.padEnd(36)} ${numFrames} frames ${s.w}x${s.h} sha256=${meta.rgbaSha256.slice(0, 16)}`);
}
