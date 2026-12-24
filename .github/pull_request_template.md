## What changed and why

<!-- One concern per pull request. -->

## How it was checked

<!-- Exact commands and their results. If a gate was not run, say so. See CONTRIBUTING.md for which checks apply. -->

- [ ] `./build.sh --check`
- [ ] `./build.sh --native-check` (kernel or SIMD changes)
- [ ] `./build.sh --e2e` (browser instrument changes)
- [ ] Native and Python test suites (`native/` changes)

## Kernel and published numbers

- [ ] `web/chronos_spectral.wasm` is unchanged, or the rebuilt binary is committed with its new size and SHA-256 noted here
- [ ] Every number this change moves in `README.md` or `docs/` is updated, with the command that produced it
- [ ] No new runtime dependency, host import, or heap allocation
