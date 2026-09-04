# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the release source archive: ``pm6-rs-<version>.zip``.

Cross-platform on purpose — this replaced a ``.ps1`` so a release can be cut from
Linux, macOS or Windows.

The version is read from ``Cargo.toml``, which is the single source of truth for
it (``pyproject.toml`` declares it dynamic and maturin copies it across). Nothing
here restates a version number.

What goes in is decided by an exclusion list rather than an inclusion list: a new
source file should appear in the archive without anyone remembering to add it,
whereas a new *build artefact* directory is something we notice because the
archive suddenly grows.

Usage:
    python tools/make_release_zip.py [--out DIR] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Directories never archived, matched on any path component.
#
# Any component starting with `_` is excluded too, which is the rule rather than the
# exception: the oracle tools write their scratch into `_pairsweep/`, `_scan/` and
# friends, and naming them one at a time here means the next one silently ships. A
# 0.2.1 archive went out at 359 files instead of 133 because `_scan` was missing
# from this list.
EXCLUDE_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "build",
    "dist",
    "mopac",  # the vendored MOPAC oracle: ~24 MB of third-party binaries
    "out",
    "scratch",
    "target",
    "venv",
    "wheels",
}

# `third_party/` is never excluded by the directory rules above.
#
# It holds the licences and notices we are obliged to ship, and the `mopac` entry — aimed at
# `tools/oracle/mopac/`, where `fetch_mopac.py` unpacks the vendored oracle — matches **any**
# path component, so it also silently dropped `third_party/mopac/LICENSE`. Anchoring the
# `mopac` rule to the top level instead does not work either: the oracle is not at the top
# level, and doing that shipped 3.5 MB of `.exe` in its place. So the exemption is stated on
# the directory that must always ship, rather than by making the exclusion cleverer.
ALWAYS_INCLUDE_DIRS = {"third_party"}

# Suffixes never archived: build products, local caches, and other archives.
#
# `.zip` is excluded **by rule**, not by name. The list used to spell out
# `pm6-rs-0.1.2.zip` individually, so when a `pm6-rs_proto-0.2.0.zip` appeared in the
# working tree it would have been packed inside the next release — 800 kB of a previous
# release nested in its successor. Naming archives one at a time has the same failure
# mode the `_`-prefixed directory rule above was written to stop.
EXCLUDE_SUFFIXES = {
    ".dll",
    ".dylib",
    ".pdb",
    ".pyc",
    ".pyd",
    ".pyo",
    ".so",
    ".whl",
    ".zip",
}

# Individually excluded files.
EXCLUDE_NAMES: set[str] = set()


def crate_version() -> str:
    """Read ``version`` from the ``[package]`` table of Cargo.toml."""
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    # Stop at the next table header so a dependency's version cannot match.
    package = text.split("[package]", 1)[-1].split("\n[", 1)[0]
    m = re.search(r'^\s*version\s*=\s*"([^"]+)"', package, re.MULTILINE)
    if not m:
        raise SystemExit("could not find version in Cargo.toml [package]")
    return m.group(1)


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if rel.parts and rel.parts[0] in ALWAYS_INCLUDE_DIRS:
        return path.suffix.lower() not in EXCLUDE_SUFFIXES
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    # Scratch directories are `_`-prefixed by convention; so is `__pycache__`.
    # Only directory components, so a `_native.pyi` still ships.
    if any(part.startswith("_") for part in rel.parts[:-1]):
        return False
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return path.name not in EXCLUDE_NAMES


def collect() -> list[Path]:
    files = [p for p in ROOT.rglob("*") if p.is_file() and wanted(p)]
    files.sort()
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "dist"), help="output directory")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be archived, write nothing",
    )
    args = ap.parse_args()

    version = crate_version()
    files = collect()
    total = sum(p.stat().st_size for p in files)
    stem = f"pm6-rs-{version}"

    if args.dry_run:
        for p in files:
            print(f"  {p.relative_to(ROOT).as_posix()}")
        print(f"\n{len(files)} files, {total / 1e6:.2f} MB uncompressed -> {stem}.zip")
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{stem}.zip"

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            # Everything sits under a single top-level directory, so unzipping
            # never scatters files into the current directory.
            z.write(p, f"{stem}/{p.relative_to(ROOT).as_posix()}")

    size = target.stat().st_size
    print(f"{target}")
    print(f"  {len(files)} files, {total / 1e6:.2f} MB -> {size / 1e6:.2f} MB")

    # A missing data table is the failure that would not show up until someone
    # tried to build from the archive, so check for it here.
    with zipfile.ZipFile(target) as z:
        names = set(z.namelist())
    missing = [
        p.name
        for p in (ROOT / "src" / "data").glob("*.csv")
        if f"{stem}/src/data/{p.name}" not in names
    ]
    if missing:
        print(f"  ERROR: data tables missing from the archive: {missing}", file=sys.stderr)
        return 1
    print(f"  all {len(list((ROOT / 'src' / 'data').glob('*.csv')))} data tables present")

    # The third-party notices are a licence obligation, and an exclusion rule aimed at a
    # build artefact already dropped one of them once: `mopac` in `EXCLUDE_DIRS` matched
    # `third_party/mopac/LICENSE`. Checking is cheaper than remembering.
    notices = sorted(p for p in (ROOT / "third_party").rglob("*") if p.is_file())
    missing_notices = [
        p.relative_to(ROOT).as_posix()
        for p in notices
        if f"{stem}/{p.relative_to(ROOT).as_posix()}" not in names
    ]
    if missing_notices:
        print(
            f"  ERROR: third-party notices missing from the archive: {missing_notices}",
            file=sys.stderr,
        )
        return 1
    print(f"  all {len(notices)} third-party notices present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
