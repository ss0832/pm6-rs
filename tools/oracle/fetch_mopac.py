#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch the MOPAC v23.2.5 portable build used as the pm6-rs validation oracle.

Downloads the official openmopac/mopac release archive for the current platform
and unpacks it, flattened, into ``tools/oracle/mopac/`` (gitignored). Nothing is
installed system-wide: no registry keys, no PATH changes, no administrator
rights. Delete the directory to undo.

The portable archive is deliberately preferred over the system installer so the
oracle stays a self-contained, removable directory.

Binaries provided (extensions vary by platform)::

    bin/mopac          main program (molecular and Tv-periodic PM6)
    bin/mopac-bz       Brillouin-zone / band-structure tool
    bin/mopac-makpol   supercell builder for periodic inputs
    bin/mopac-param    parameter inspection

MOPAC is Apache-2.0; see ``tools/oracle/mopac/LICENSE`` after fetching, and
``THIRD_PARTY_NOTICES.md`` for how pm6-rs uses it.

Usage::

    python tools/oracle/fetch_mopac.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "23.2.5"
BASE_URL = f"https://github.com/openmopac/mopac/releases/download/v{VERSION}"

# Published asset size and SHA-256 per platform. Both are verified after
# download, because a truncated transfer still yields a syntactically plausible
# archive: checking only "did the request succeed" is not enough. This was not a
# hypothetical — the first fetch of the Windows asset arrived at 1,275,793 of
# 9,490,187 bytes with a valid-looking ZIP header.
#
# Sizes and digests for the non-Windows assets are filled in as they are
# verified; an entry of ``None`` means "download and report what you got" rather
# than "skip the check", so an unverified platform is loud rather than silent.
ASSETS = {
    "windows": {
        "name": f"mopac-{VERSION}-win.zip",
        "size": 9490187,
        "sha256": "d55b19edb043b7b467863ddeaae0c7eabf6b90b7c223598b246626d180930771",
        "inner": f"mopac-{VERSION}-win",
    },
    "linux": {
        "name": f"mopac-{VERSION}-linux.tar.gz",
        "size": None,
        "sha256": None,
        "inner": f"mopac-{VERSION}-linux",
    },
    "darwin": {
        "name": f"mopac-{VERSION}-mac.tar.gz",
        "size": None,
        "sha256": None,
        "inner": f"mopac-{VERSION}-mac",
    },
}


def current_platform() -> str:
    system = platform.system().lower()
    if system.startswith("win"):
        return "windows"
    if system == "darwin":
        return "darwin"
    return "linux"


def download(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def verify(path: Path, expected_size: int | None, expected_sha: str | None) -> None:
    size = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_size is None or expected_sha is None:
        print(
            f"WARNING: no published checksum recorded for this platform.\n"
            f"         Got {size} bytes, SHA-256 {digest}\n"
            f"         Add these to ASSETS in {Path(__file__).name} once confirmed "
            f"against the release page."
        )
        return
    if size != expected_size:
        raise SystemExit(
            f"size mismatch: got {size} bytes, expected {expected_size} "
            f"(truncated download)"
        )
    if digest.lower() != expected_sha.lower():
        raise SystemExit(f"SHA-256 mismatch: got {digest}, expected {expected_sha}")
    print(f"Verified {size} bytes, SHA-256 {digest}")


def unpack(archive: Path, staging: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staging)
    else:
        # ``filter="data"`` refuses absolute paths and traversal outside the
        # destination. It is the default from Python 3.14 but must be asked for
        # explicitly on older versions.
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(staging, filter="data")
            except TypeError:
                tf.extractall(staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download and replace an existing tools/oracle/mopac/",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    dest = here / "mopac"
    if dest.exists() and not args.force:
        print(f"MOPAC already present at {dest} (use --force to re-fetch).")
        return 0

    asset = ASSETS[current_platform()]
    tmpdir = Path(tempfile.mkdtemp(prefix="mopac_fetch_"))
    try:
        archive = tmpdir / asset["name"]
        download(f"{BASE_URL}/{asset['name']}", archive)
        verify(archive, asset["size"], asset["sha256"])

        staging = tmpdir / "unpack"
        staging.mkdir()
        unpack(archive, staging)

        # The archive nests everything under mopac-<version>-<os>/; flatten it so
        # the path is version-independent (run_mopac.py accepts either layout).
        inner = staging / asset["inner"]
        src = inner if inner.is_dir() else staging

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for entry in src.iterdir():
            shutil.move(str(entry), str(dest / entry.name))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    exe = dest / "bin" / ("mopac.exe" if current_platform() == "windows" else "mopac")
    if not exe.exists():
        raise SystemExit(f"unpacked, but {exe} is missing")
    if current_platform() != "windows":
        # Archive permissions do not always survive; make the binaries runnable.
        for f in (dest / "bin").iterdir():
            f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"MOPAC {VERSION} ready at {dest}")
    print("Verify with: python tools/oracle/run_mopac.py examples/water.xyz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
