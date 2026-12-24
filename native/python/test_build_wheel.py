#!/usr/bin/env python3
"""Checks the wheel builder without compiling anything: a stand-in file plays the shared library."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_wheel as bw  # noqa: E402
import chronos_spectral as cs  # noqa: E402

HOST = {"darwin": "aarch64-apple-darwin", "win32": "x86_64-pc-windows-msvc"}.get(sys.platform, "x86_64-unknown-linux-gnu")


class TestBuildWheel(unittest.TestCase):
    def test_lookup_is_added_once_and_only_where_missing(self) -> None:
        current = (HERE / "chronos_spectral.py").read_text(encoding="utf-8")
        self.assertIn(bw._LOOKUP, current)
        self.assertEqual(bw.with_bundled_lookup(current), current)
        v350 = current.replace(bw._LOOKUP, "")  # what the v3.5.0 tag has
        self.assertEqual(bw.with_bundled_lookup(v350), current)
        with self.assertRaises(SystemExit):
            bw.with_bundled_lookup("def _default_lib_path(): ...\n")

    def test_glibc_floor_and_manylinux_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = Path(td) / "x.so"
            so.write_bytes(b"\0GLIBC_2.9\0GLIBC_2.28\0GLIBC_2.17\0")
            self.assertEqual(bw.platform_tag("aarch64-unknown-linux-gnu", so), "manylinux_2_28_aarch64")
            so.write_bytes(b"\0GLIBC_2.4\0")
            self.assertEqual(bw.platform_tag("x86_64-unknown-linux-gnu", so), "manylinux_2_17_x86_64")

    @unittest.skipIf(sys.version_info < (3, 11), "building needs tomllib (Python 3.11)")
    def test_wheel_contents_record_and_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "lib"
            lib.write_bytes(b"not a real library")
            wheel = bw.make_wheel(HERE.parents[1], HOST, lib, Path(td) / "a")
            again = bw.make_wheel(HERE.parents[1], HOST, lib, Path(td) / "b")
            self.assertEqual(wheel.read_bytes(), again.read_bytes())

            site = Path(td).resolve() / "site"
            with zipfile.ZipFile(wheel) as zf:
                zf.extractall(site)
                record = next(n for n in zf.namelist() if n.endswith("/RECORD"))
                rows = [line.rsplit(",", 2) for line in zf.read(record).decode().splitlines()]
                self.assertEqual([r[0] for r in rows], zf.namelist())
                for name, digest, size in rows:
                    if name == record:
                        continue
                    data = zf.read(name)
                    want = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                    self.assertEqual((digest, size), (f"sha256={want}", str(len(data))))

            # The unpacked module prefers the bundled library; the checkout's own copy has none.
            spec = importlib.util.spec_from_file_location("installed_chronos_spectral", site / "chronos_spectral.py")
            installed = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = installed
            self.addCleanup(sys.modules.pop, spec.name)
            spec.loader.exec_module(installed)
            env = {k: v for k, v in os.environ.items() if k != "CHRONOS_CAPI_LIB"}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(installed._default_lib_path(), site / bw.LIB_DIR / bw.TARGETS[HOST][0])
                self.assertNotIn(bw.LIB_DIR, cs._default_lib_path().parts)


if __name__ == "__main__":
    unittest.main()
