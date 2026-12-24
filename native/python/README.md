# chronos-audit

Scores a video against 8 physical laws (trajectory, collision, depth parallax, planar fluid mass and momentum, background shimmer, temporal cadence, audio/video sync) with a deterministic native kernel. No ML weights and no Python dependencies. Each axis reports whether it applies to the clip before it reports a verdict.

`ffmpeg` and `ffprobe` must be on `PATH` to read video files.

```bash
chronos-audit scan clip.mp4 --profile standard      # one JSON record per clip on stdout
chronos-audit compare real/ generated/              # corpus comparison
chronos-audit laws                                  # the 8 axes and the profiles
```

The wheel installs two modules: `chronos_audit` (the auditor) and `chronos_spectral` (ctypes bindings to the bundled `libchronos_capi`, C ABI v4).

```python
import chronos_audit

record = chronos_audit.audit_video("clip.mp4", profile="standard")
print(record["verdict"]["grade"], record["rlvr"]["reward"])
```

Set `CHRONOS_CAPI_LIB` to load a different build of the shared library. Apache-2.0; source and documentation: <https://github.com/steph4n-gh/chronos-spectral>.
