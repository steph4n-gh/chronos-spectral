#!/usr/bin/env python3
"""Builds the `chronos-audit` platform wheel with the standard library only.

The modules load `libchronos_capi` through ctypes, so one wheel per platform (`py3-none-<platform>`)
serves every Python 3. This file is both a command and the PEP 517 build backend that pyproject.toml
names; scripts/package_release.py (the release workflow) imports it. Needs Python 3.11+ (tomllib)
to build; the wheel itself runs on Python 3.9+.

Usage:
  python3 native/python/build_wheel.py --out <dir> [--target <rust triple>] [--lib <shared library>]
                                       [--source-root <checkout>]

  --lib          pack this library instead of building native/capi
  --source-root  take the Rust sources, Python modules, version and licences from this checkout;
                 the metadata always comes from the pyproject.toml next to this file
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
MODULES = ("chronos_audit.py", "chronos_spectral.py")
LIB_DIR = "_chronos_capi"

# Rust triple -> (shared library, oldest macOS or None). Rust's own minimum for each macOS target.
TARGETS: Dict[str, Tuple[str, Optional[str]]] = {
    "x86_64-unknown-linux-gnu": ("libchronos_capi.so", None),
    "aarch64-unknown-linux-gnu": ("libchronos_capi.so", None),
    "aarch64-apple-darwin": ("libchronos_capi.dylib", "11.0"),
    "x86_64-apple-darwin": ("libchronos_capi.dylib", "10.12"),
    "x86_64-pc-windows-msvc": ("chronos_capi.dll", None),
}

# v3.5.0's chronos_spectral.py predates the bundled-library lookup. Packing its sources adds exactly
# these lines, which later versions already contain.
_LOOKUP_ANCHOR = "    candidates = []\n"
_LOOKUP = (
    "    # An installed wheel carries the library next to this module (build_wheel.py puts it there).\n"
    f'    bundled = Path(__file__).resolve().parent / "{LIB_DIR}" / fname\n'
    "    if bundled.exists():\n"
    "        return bundled\n"
)


def with_bundled_lookup(source: str) -> str:
    """`chronos_spectral.py` source that finds a library bundled in the wheel."""
    if _LOOKUP in source:
        return source
    if source.count(_LOOKUP_ANCHOR) != 1:
        raise SystemExit("build_wheel: chronos_spectral.py has no bundled-library lookup and no known place to add it")
    return source.replace(_LOOKUP_ANCHOR, _LOOKUP + _LOOKUP_ANCHOR)


def host_target() -> str:
    out = subprocess.run(["rustc", "-vV"], cwd=HERE, check=True, capture_output=True, text=True).stdout
    return re.search(r"^host: (\S+)", out, re.M).group(1)


def source_version(source_root: Path) -> str:
    manifest = (source_root / "native" / "capi" / "Cargo.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', manifest, re.M).group(1)


def cargo_env(target: str) -> Dict[str, str]:
    """Environment for release builds. RUSTFLAGS would replace the SSE flags of .cargo/config.toml."""
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    macos = TARGETS[target][1]
    if macos:
        env["MACOSX_DEPLOYMENT_TARGET"] = macos
    return env


def target_config(target: str) -> List[str]:
    """Extra cargo arguments per target. Cargo joins this entry with .cargo/config.toml's rustflags."""
    if target.endswith("-windows-msvc"):  # no dependency on the Visual C++ redistributable
        return ["--config", "target.'cfg(all())'.rustflags = ['-C', 'target-feature=+crt-static']"]
    return []


def build_capi(source_root: Path, target: str) -> Path:
    """Compile native/capi as a relocatable shared library and return its path."""
    lib = TARGETS[target][0]
    # Without a name of its own the library records its build path, and programs linked against it
    # would look for it there.
    link: List[str] = []
    if lib.endswith(".dylib"):
        link = ["--", "-C", f"link-arg=-Wl,-install_name,@rpath/{lib}"]
    elif lib.endswith(".so"):
        link = ["--", "-C", f"link-arg=-Wl,-soname,{lib}"]
    target_dir = source_root / "native" / "target" / "wheel"
    # cwd matters: cargo reads .cargo/config.toml and rust-toolchain.toml from there.
    subprocess.run(
        ["cargo", "rustc", "--release", "--locked", "--lib", "--crate-type", "cdylib", "--manifest-path",
         "native/capi/Cargo.toml", "--target", target, "--target-dir", str(target_dir), *target_config(target), *link],
        cwd=source_root, env=cargo_env(target), check=True,
    )
    return target_dir / target / "release" / lib


def glibc_floor(binary: Path) -> Tuple[int, int]:
    """Newest glibc symbol version named in an ELF file, i.e. the oldest glibc that can load it."""
    found = re.findall(rb"GLIBC_(\d+)\.(\d+)", binary.read_bytes())
    return max(((int(a), int(b)) for a, b in found), default=(2, 17))


def platform_tag(target: str, lib: Path) -> str:
    macos = TARGETS[target][1]
    arch = target.split("-")[0]
    if macos:
        return f"macosx_{macos.replace('.', '_')}_{'arm64' if arch == 'aarch64' else arch}"
    if target.endswith("-windows-msvc"):
        return "win_amd64"
    major, minor = max(glibc_floor(lib), (2, 17))
    return f"manylinux_{major}_{minor}_{arch}"


def _metadata(project: dict, version: str) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {project['name']}",
        f"Version: {version}",
        f"Summary: {project['description']}",
        f"Keywords: {','.join(project['keywords'])}",
        f"License-Expression: {project['license']}",
        *(f"License-File: {f}" for f in project["license-files"]),
        *(f"Classifier: {c}" for c in project["classifiers"]),
        *(f"Project-URL: {k}, {v}" for k, v in project["urls"].items()),
        f"Requires-Python: {project['requires-python']}",
        *(f"Requires-Dist: {d}" for d in project["dependencies"]),
    ]
    for extra, deps in project["optional-dependencies"].items():
        lines.append(f"Provides-Extra: {extra}")
        lines += [f'Requires-Dist: {d}; extra == "{extra}"' for d in deps]
    lines.append("Description-Content-Type: text/markdown")
    return "\n".join(lines) + "\n\n" + (HERE / project["readme"]).read_text(encoding="utf-8")


def make_wheel(source_root: Path, target: str, lib: Path, out_dir: Path) -> Path:
    """Pack `lib` and the Python modules of `source_root` into a wheel. Same inputs, same bytes."""
    import tomllib

    project = tomllib.loads((HERE / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = source_version(source_root)
    tag = f"py3-none-{platform_tag(target, lib)}"
    stem = f"{project['name'].replace('-', '_')}-{version}"
    info = f"{stem}.dist-info"

    files: Dict[str, bytes] = {}
    for name in MODULES:
        text = (source_root / "native" / "python" / name).read_text(encoding="utf-8")
        files[name] = (with_bundled_lookup(text) if name == "chronos_spectral.py" else text).encode("utf-8")
    files[f"{LIB_DIR}/{TARGETS[target][0]}"] = lib.read_bytes()
    for name in project["license-files"]:
        files[f"{info}/licenses/{name}"] = (source_root / name).read_text(encoding="utf-8").encode("utf-8")
    files[f"{info}/METADATA"] = _metadata(project, version).encode("utf-8")
    files[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: chronos build_wheel.py\nRoot-Is-Purelib: false\nTag: {tag}\n".encode("utf-8")
    )
    scripts = "".join(f"{k} = {v}\n" for k, v in project["scripts"].items())
    files[f"{info}/entry_points.txt"] = f"[console_scripts]\n{scripts}".encode("utf-8")
    record = ""
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        record += f"{name},sha256={digest},{len(data)}\n"
    files[f"{info}/RECORD"] = f"{record}{info}/RECORD,,\n".encode("utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"{stem}-{tag}.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3  # Unix, so the permission bits below apply whatever the build host
            entry.external_attr = (0o100755 if name.startswith(LIB_DIR) else 0o100644) << 16
            zf.writestr(entry, data)
    return wheel


# --- PEP 517 hooks (pip install ./native/python) ---


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None) -> str:
    root = HERE.parents[1]
    target = host_target()
    if target not in TARGETS:
        raise SystemExit(f"build_wheel: no wheel layout for {target} (known: {', '.join(TARGETS)})")
    return make_wheel(root, target, build_capi(root, target), Path(wheel_directory)).name


def build_sdist(sdist_directory, config_settings=None) -> str:
    raise SystemExit("build_wheel: no sdist, the kernel sources live outside native/python; build a wheel instead")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the chronos-audit wheel")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", choices=sorted(TARGETS), default=None, help="default: the Rust host")
    ap.add_argument("--lib", type=Path, default=None)
    ap.add_argument("--source-root", type=Path, default=HERE.parents[1])
    args = ap.parse_args()
    root = args.source_root.resolve()
    target = args.target or host_target()
    if target not in TARGETS:
        ap.error(f"no wheel layout for {target}")
    lib = args.lib.resolve() if args.lib else build_capi(root, target)
    print(make_wheel(root, target, lib, args.out.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
