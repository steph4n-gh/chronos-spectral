#!/usr/bin/env python3
"""Builds and checks the prebuilt release assets of one platform (.github/workflows/release.yml).

  python3 scripts/package_release.py build --target <rust triple> --out <dir>
                                           [--source-root <checkout>] [--tag vX.Y.Z]
                                           [--max-glibc X.Y]
  python3 scripts/package_release.py smoke --target <rust triple> --out <dir>

`build` writes two files into <dir>:
  chronos-spectral-v<version>-<platform>.tar.gz (.zip on Windows): the `chronos` CLI (built with
      hires-720p), the `chronos_capi` shared library, chronos.h, LICENSE and NOTICE
  chronos_audit-<version>-py3-none-<platform>.whl (native/python/build_wheel.py)
`smoke` unpacks and installs those two files in a temporary directory and runs them.

The Rust sources, Python modules and version come from --source-root (default: this checkout), so a
tag older than this script can be packaged by a newer copy of it. --tag fails the build unless it
names the version being packaged. --max-glibc fails it if a Linux binary needs a newer glibc: linked on
a current distribution, Rust's process spawning alone raises the CLI to 2.39. Standard library only; needs Python 3.11+ and cargo.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native" / "python"))
import build_wheel as bw  # noqa: E402

PLATFORMS = {
    "x86_64-unknown-linux-gnu": "linux-x86_64",
    "aarch64-unknown-linux-gnu": "linux-arm64",
    "aarch64-apple-darwin": "macos-arm64",
    "x86_64-apple-darwin": "macos-x86_64",
    "x86_64-pc-windows-msvc": "windows-x86_64",
}


def fail(msg: str) -> None:
    raise SystemExit(f"[FAIL] package_release: {msg}")


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def cli_name(target: str) -> str:
    return "chronos.exe" if "windows" in target else "chronos"


# ----------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------
def build(args: argparse.Namespace) -> None:
    src: Path = args.source_root.resolve()
    target: str = args.target
    out: Path = args.out.resolve()
    version = bw.source_version(src)
    if args.tag:
        check(args.tag == f"v{version}", f"tag {args.tag} does not match the sources, which are version {version}")

    target_dir = src / "native" / "target" / "package"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--manifest-path", "native/Cargo.toml", "--bin", "chronos",
         "--features", "hires-720p", "--target", target, "--target-dir", str(target_dir), *bw.target_config(target)],
        cwd=src, env=bw.cargo_env(target), check=True,
    )
    cli = target_dir / target / "release" / cli_name(target)
    lib = bw.build_capi(src, target)

    files: List[Path] = [cli, lib, src / "native" / "include" / "chronos.h", src / "LICENSE", src / "NOTICE"]
    if "windows" in target:
        files.append(lib.with_name("chronos_capi.dll.lib"))  # import library, to link C/C++ programs
        for f in (cli, lib):
            check(b"vcruntime140" not in f.read_bytes().lower(), f"{f.name} depends on the Visual C++ redistributable")
    if "linux" in target:
        for f in (cli, lib):
            floor = bw.glibc_floor(f)
            print(f"  [INFO] {f.name} needs glibc {floor[0]}.{floor[1]} or newer")
            if args.max_glibc:
                check(floor <= tuple(map(int, args.max_glibc.split("."))), f"{f.name} needs glibc {floor}, limit {args.max_glibc}")

    out.mkdir(parents=True, exist_ok=True)
    stem = f"chronos-spectral-v{version}-{PLATFORMS[target]}"
    if "windows" in target:
        archive = out / f"{stem}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f"{stem}/{f.name}")
    else:
        archive = out / f"{stem}.tar.gz"

        def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if info.name.endswith((cli.name, lib.name)) else 0o644
            return info

        with tarfile.open(archive, "w:gz") as tf:
            for f in files:
                tf.add(f, f"{stem}/{f.name}", filter=plain)
    wheel = bw.make_wheel(src, target, lib, out)
    for f in (archive, wheel):
        print(f"  [PASS] Built {f} ({f.stat().st_size / 1e6:.2f} MB)")


# ----------------------------------------------------------------------------
# smoke
# ----------------------------------------------------------------------------
LIB_CHECK = """
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.chronos_version_string.restype = ctypes.c_char_p
print(lib.chronos_abi_version(), lib.chronos_version_string().decode())
"""

# Runs inside the venv, from an unrelated directory: the installed module must find the library the
# wheel carries, and a frame must go through it.
WHEEL_CHECK = """
import pathlib, sys
import chronos_audit, chronos_spectral as cs
lib = cs._default_lib_path()
site = pathlib.Path(cs.__file__).resolve().parent
assert lib.parent.parent == site and pathlib.Path(sys.prefix).resolve() in site.parents, (lib, site, sys.prefix)
with chronos_audit.ChronosAuditor(profile="standard") as a:
    w, h = a._engine.frame_dims
    rec = a.audit_frames((bytes([128]) * (w * h * 4) for _ in range(8)), src_w=w, src_h=h)
    assert rec["status"] == "ok" and rec["ingest"]["frames_committed"] == 8, rec
    print(a._engine.version_string)
"""


def one(paths: List[Path], what: str) -> Path:
    check(len(paths) == 1, f"expected one {what}, found {[p.name for p in paths]}")
    return paths[0]


def smoke(args: argparse.Namespace) -> None:
    target: str = args.target
    out: Path = args.out.resolve()
    backend = "neon" if target.startswith("aarch64") else "sse"
    archive = one(list(out.glob(f"chronos-spectral-v*-{PLATFORMS[target]}.*")), "archive")
    env = {k: v for k, v in os.environ.items() if k not in ("CHRONOS_CAPI_LIB", "PYTHONPATH")}

    with tempfile.TemporaryDirectory(prefix="chronos-smoke-") as td:
        tmp = Path(td).resolve()
        shutil.unpack_archive(archive, tmp)
        top = one(list(tmp.iterdir()), "top-level directory in the archive")
        version = re.fullmatch(rf"chronos-spectral-v(.+)-{PLATFORMS[target]}", top.name).group(1)
        lib = top / bw.TARGETS[target][0]
        want = {cli_name(target), lib.name, "chronos.h", "LICENSE", "NOTICE"}
        if "windows" in target:
            want.add("chronos_capi.dll.lib")
        check({p.name for p in top.iterdir()} == want, f"archive holds {sorted(p.name for p in top.iterdir())}")

        # The CLI on raw frames, so no ffmpeg is needed. 1280x720 exists only with hires-720p.
        for flag, w, h in (("--hd", 640, 360), ("--720p", 1280, 720)):
            r = subprocess.run(
                [str(top / cli_name(target)), "analyze", "-", flag, "--raw-in", f"{w}x{h}"],
                input=bytes(w * h * 4) * 3, capture_output=True, cwd=tmp, env=env,
            )
            text = (r.stdout + r.stderr).decode("utf-8", "replace").strip()
            check(r.returncode == 0, f"chronos {flag} exited {r.returncode}: {text}")
            check(f"chronos ({backend}, {w}x{h} " in text and " 3 frames " in text, f"unexpected chronos output: {text}")
            print(f"  [PASS] {text}")

        header = (top / "chronos.h").read_text(encoding="utf-8")
        abi = int(re.search(r"^#define CHRONOS_ABI_VERSION (\d+)u", header, re.M).group(1))
        # In a child process, because Windows cannot delete a DLL that this one has loaded.
        r = subprocess.run([sys.executable, "-c", LIB_CHECK, str(lib)], cwd=tmp, check=True, capture_output=True, text=True)
        check(r.stdout.split() == [str(abi), version], f"{lib.name} reports {r.stdout.split()}, expected {[str(abi), version]}")
        print(f"  [PASS] {lib.name}: version {version}, ABI {abi} (matches chronos.h)")

        wheel = one(list(out.glob(f"chronos_audit-{version}-py3-none-*.whl")), "wheel")
        env_dir = tmp / "venv"
        venv.create(env_dir, symlinks=os.name != "nt", with_pip=True)
        bin_dir = env_dir / ("Scripts" if os.name == "nt" else "bin")
        python = str(bin_dir / ("python.exe" if os.name == "nt" else "python"))
        # --no-index: pip must accept the platform tag on this machine and need nothing else.
        subprocess.run([python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-index",
                        str(wheel)], cwd=tmp, env=env, check=True)
        ran = subprocess.run([python, "-c", WHEEL_CHECK], cwd=tmp, env=env, check=True, capture_output=True, text=True)
        check(ran.stdout.strip() == version, f"wheel engine reports version {ran.stdout.strip()!r}, expected {version}")
        entry = str(bin_dir / ("chronos-audit.exe" if os.name == "nt" else "chronos-audit"))
        subprocess.run([entry, "laws"], cwd=tmp, env=env, check=True, stdout=subprocess.DEVNULL)
        print(f"  [PASS] {wheel.name}: installed with pip, bundled library loaded, 8 frames audited, `chronos-audit laws` ran")
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            subprocess.run([entry, "selftest"], cwd=tmp, env=env, check=True, stdout=subprocess.DEVNULL)
            print("  [PASS] chronos-audit selftest (ffmpeg on PATH)")
        else:
            print("  [SKIP] chronos-audit selftest: ffmpeg not on PATH")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", build), ("smoke", smoke)):
        p = sub.add_parser(name)
        p.add_argument("--target", choices=sorted(PLATFORMS), required=True)
        p.add_argument("--out", type=Path, required=True)
        p.set_defaults(fn=fn)
        if name == "build":
            p.add_argument("--source-root", type=Path, default=ROOT)
            p.add_argument("--tag", default="")
            p.add_argument("--max-glibc", default="")
    args = ap.parse_args()
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
