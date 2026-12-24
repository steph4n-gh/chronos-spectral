# Contributing to CHRONOS-SPECTRAL

Bug reports, measurements on new footage, and focused pull requests are welcome. This page covers what a change has to keep true and how to check it before you open a pull request.

## Ground rules

- **Zero dependencies.** The kernel (`src/`) is `#![no_std]` with an empty `[dependencies]` table, and the scripts use only Node.js, Python, and shell built-ins. A pull request that adds a Cargo, npm, or PyPI runtime dependency will be declined. The one exception is [scripts/baselines/](./scripts/baselines/README.md), which runs third-party trackers in its own virtual environment and is never part of a build or a gate.
- **Zero allocation, fixed memory.** Every kernel buffer lives at a compile-time offset in the `448`-page arena. `build.sh` fails on any host import, `memory.grow`, or indirect call in the Wasm, and on a `.rodata` end other than the pinned address.
- **Bit-identical backends.** Wasm SIMD128, ARM NEON, x86-64 SSE, and the scalar reference must produce the same bits. A change to arithmetic in one backend needs the matching change in the others and a row in the conformance table (`src/simd/conformance.rs`).
- **Fail closed.** When geometry, timing, or calibration is out of spec, the kernel reports a refusal status and no measurement. Do not replace a refusal with a guess.
- **Published numbers are measured numbers.** Any figure in `README.md` or `docs/` must be what a command in this repository prints for the committed `web/chronos_spectral.wasm`. If your change moves a number, update the document in the same pull request and say which command produced it.

## Set up

You need Rust (the version pinned in `rust-toolchain.toml`, with the `wasm32-unknown-unknown` target), Node.js `22+`, and `python3`. The full pipeline also needs `wabt` (`wasm-objdump`), `ffmpeg`, and Google Chrome.

```bash
git clone https://github.com/steph4n-gh/chronos-spectral.git
cd chronos-spectral
./build.sh --check
```

## Checks to run before a pull request

| You changed | Run | Needs |
| :--- | :--- | :--- |
| Anything under `src/` | `./build.sh --check`, then `./build.sh --native-check` | Rust, Node.js, `wabt`, `ffmpeg` |
| The browser instrument (`web/`) | `./build.sh --e2e` | the above plus Google Chrome |
| `native/` (CLI, C ABI, Python) | `cargo test --manifest-path native/Cargo.toml --target host-tuple` and `python3 -m unittest discover -s native/python -p 'test_*.py'` | Rust, `python3` |
| Scripts or gates only | the gate you touched, plus `./build.sh --check` | Rust, Node.js |
| Documentation only | nothing to run; check that every number still matches its source | |

`./build.sh --check` rebuilds `web/chronos_spectral.wasm`. If your change is not meant to alter the kernel, the rebuilt file must be byte-identical to the committed one (`git status` shows no change). If it is meant to, commit the rebuilt Wasm with the source change and note the new size and SHA-256.

Timing budgets assume a quiet machine. On a loaded or virtual machine set `CHRONOS_CI_BUDGET_SCALE` (CI uses `3.5`) rather than editing a budget. What each gate proves is described in [Verification and Benchmarks](./docs/VERIFICATION_AND_BENCHMARKS.md).

## Performance changes

Kernel timings on a shared machine vary by more than most optimisations gain, so a single before-and-after run is not evidence. Use the interleaved rounds of `scripts/bench_native_vs_wasm.mjs` (see ["Native vs wasm kernel timing"](./docs/VERIFICATION_AND_BENCHMARKS.md#native-vs-wasm-kernel-timing)) and report the ratio with its range across rounds. A change that alters output bits is a different kind of change from one that only makes the same bits faster; say which yours is.

## Pull requests

- Branch from `main` and keep one concern per pull request.
- Use the commit prefix style in the history: `feat(scope):`, `fix(scope):`, `perf(scope):`, `docs:`, `ci:`, `build:`.
- In the description, state what changed, why, and the exact commands you ran with their results. If a gate was not run, say so.
- CI must pass on Linux, macOS arm64, and Windows before merge. The Miri workflow is informational.

## Reporting bugs and security issues

Open an [issue](https://github.com/steph4n-gh/chronos-spectral/issues/new/choose) for bugs and wrong measurements. A clip that reproduces the problem, or the recipe JSON exported from the instrument, is the most useful thing you can attach; make sure you have the right to share it. Report vulnerabilities privately as described in [SECURITY.md](./SECURITY.md), not in a public issue.

## License

Contributions are accepted under the [Apache License 2.0](./LICENSE), the license of the project. Sample clips under `web/samples/` keep their own terms; add an entry to [web/samples/ATTRIBUTION.md](./web/samples/ATTRIBUTION.md) for any clip you contribute.
