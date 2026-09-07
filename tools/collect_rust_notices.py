#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Collect the licence texts of every Rust crate this project links, into third_party/rust-crates/.

Why this exists
---------------

`_native.pyd` and `pm6_rs_cli` are statically linked: every dependency crate ends up *inside*
the artefact that ships. Almost all of them are MIT or Apache-2.0, and MIT requires the
copyright notice and the permission notice to accompany "the Software or any substantial
portion of it" — a static link is exactly that. Until 0.2.6 this project shipped none of them.

So the obligation is not satisfied by naming the crates; it is satisfied by carrying their
texts. That is a hundred-odd files, which is why it is generated rather than maintained.

What it produces
----------------

  third_party/rust-crates/NOTICE        the index: crate, version, SPDX expression, linkage
  third_party/rust-crates/LICENSES.txt  every distinct licence text once, each headed by the
                                        crates it covers

Deduplicated by exact text, so the Apache-2.0 body appears once while each MIT copy — which
differs precisely in the copyright line that has to be preserved — appears on its own.

Usage:
    python tools/collect_rust_notices.py [--check]

`--check` regenerates into memory and exits non-zero if the committed files differ, which is
what CI and `tests/attribution.rs` want.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "third_party" / "rust-crates"

# Files a crate uses to carry its licence. Ordered so the common names win the listing order.
LICENSE_GLOBS = ("LICENSE*", "LICENCE*", "COPYING*", "UNLICENSE*", "NOTICE*")
# Not licence texts, whatever they are called.
SKIP_SUFFIXES = {".rs", ".toml", ".lock", ".json", ".py", ".sh"}


def cargo(*args: str) -> str:
    """Run cargo, or die with its own message rather than a traceback."""
    proc = subprocess.run(
        ["cargo", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
    )
    if proc.returncode != 0:
        sys.exit(f"cargo {' '.join(args)} failed:\n{proc.stderr}")
    return proc.stdout


def linked_crates(edges: str) -> set[str]:
    """`name vX.Y.Z` for every crate reachable over `edges`, across every target platform.

    `--target all` matters: a wheel built on Linux links `libc` where a Windows one links
    `windows-sys`, and the notice has to cover the artefacts this repository can produce, not
    only the one the generator happened to run on.
    """
    out = cargo(
        "tree",
        "--edges",
        edges,
        "--prefix",
        "none",
        "--format",
        "{p}",
        "--features",
        "python",
        "--target",
        "all",
    )
    found = set()
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        # "name v1.2.3 (proc-macro)" / "name v1.2.3 (*)" / "name v1.2.3 (/path)"
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("v"):
            continue
        found.add(f"{parts[0]} {parts[1]}")
    return found


def license_texts(src: Path) -> list[tuple[str, str]]:
    """`(filename, text)` for each licence file a crate ships, deterministically ordered."""
    seen: dict[str, str] = {}
    for pattern in LICENSE_GLOBS:
        for path in sorted(src.glob(pattern)):
            if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if text.strip():
                seen.setdefault(path.name, text)
    return sorted(seen.items())


def build() -> dict[str, str]:
    meta = json.loads(cargo("metadata", "--format-version", "1", "--features", "python"))
    runtime = linked_crates("normal")
    buildtime = linked_crates("build")

    rows = []
    # text -> (list of "crate vX (file)", the text itself)
    bodies: dict[str, list[str]] = {}
    texts: dict[str, str] = {}
    missing: list[str] = []

    for pkg in sorted(meta["packages"], key=lambda p: (p["name"].lower(), p["version"])):
        key = f"{pkg['name']} v{pkg['version']}"
        if pkg["name"] == "pm6-rs":
            continue
        if key in runtime:
            linkage = "runtime"
        elif key in buildtime:
            linkage = "build"
        else:
            linkage = "dev/test"
        spdx = pkg.get("license") or "(none declared)"
        rows.append((pkg["name"], pkg["version"], spdx, linkage, pkg.get("repository") or ""))

        src = Path(pkg["manifest_path"]).parent
        found = license_texts(src)
        if not found and linkage != "dev/test":
            missing.append(f"{key} ({spdx})")
        for name, text in found:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            bodies.setdefault(digest, []).append(f"{key} — {name}")
            texts.setdefault(digest, text)

    width = max(len(r[0]) for r in rows)
    vwidth = max(len(r[1]) for r in rows)
    lwidth = max(len(r[2]) for r in rows)

    notice = [
        "Rust dependency crates",
        "======================",
        "",
        "  Generated by tools/collect_rust_notices.py — do not edit by hand; run",
        "  `python tools/collect_rust_notices.py` after any dependency change.",
        "  `tools/collect_rust_notices.py --check` fails if this file is stale, and",
        "  `tests/attribution.rs` asserts every crate in Cargo.lock appears below.",
        "",
        "`pm6-rs` links its dependencies **statically**: every crate marked `runtime` below is",
        "compiled into `pm6_rs_cli` and into the `_native.pyd` / `_native.so` inside the wheel.",
        "MIT requires its copyright notice and permission notice to accompany the Software or",
        "any substantial portion of it, and Apache-2.0 section 4 requires the licence and the",
        "retained attribution notices to travel with a redistribution in object form. A static",
        "link is a redistribution in object form, so those texts ship here — verbatim, in",
        "LICENSES.txt beside this file — rather than being merely cited.",
        "",
        "`build` crates run during compilation and are not present in the artefact; `dev/test`",
        "crates are used only by the test suite. Both are listed anyway: the cost of naming a",
        "crate that turned out not to need naming is nothing, and the cost of the reverse is a",
        "licence breach.",
        "",
        "None of these crates is copyleft, and none is GPL-incompatible; `pm6-rs` itself remains",
        "GPL-3.0-or-later. See ../../THIRD_PARTY_NOTICES.md for the scientific upstreams, which",
        "are a different question entirely — those supplied algorithms and parameters, these",
        "supply linear algebra, parallelism and the Python binding.",
        "",
        f"{len(rows)} crates; {len(bodies)} distinct licence texts.",
        "",
        f"{'crate'.ljust(width)}  {'version'.ljust(vwidth)}  {'licence'.ljust(lwidth)}  linkage",
        f"{'-' * width}  {'-' * vwidth}  {'-' * lwidth}  -------",
    ]
    for name, version, spdx, linkage, _repo in rows:
        notice.append(
            f"{name.ljust(width)}  {version.ljust(vwidth)}  {spdx.ljust(lwidth)}  {linkage}"
        )
    if missing:
        notice += [
            "",
            "Crates that ship no licence file of their own. What they published is the SPDX",
            "expression in their manifest, listed above; there is no copyright line of theirs",
            "to preserve because they wrote none, and the body of the licence they name appears",
            "in LICENSES.txt under the crates that do ship it:",
            "",
        ]
        notice += [f"  {m}" for m in missing]
    notice.append("")

    licenses = [
        "Licence texts of the Rust crates listed in NOTICE beside this file.",
        "",
        "Generated by tools/collect_rust_notices.py, verbatim from each crate's own source as",
        "vendored by cargo. Deduplicated by exact text: the Apache-2.0 body is identical across",
        "crates and appears once, while each MIT copy differs in the copyright line it exists to",
        "preserve and so appears separately.",
        "",
        "=" * 79,
        "",
    ]
    for digest in sorted(bodies, key=lambda d: (sorted(bodies[d])[0].lower(), d)):
        for who in sorted(bodies[digest]):
            licenses.append(f"  {who}")
        licenses.append("")
        licenses.append("-" * 79)
        licenses.append("")
        licenses.append(texts[digest].replace("\r\n", "\n").rstrip())
        licenses.append("")
        licenses.append("=" * 79)
        licenses.append("")

    return {"NOTICE": "\n".join(notice), "LICENSES.txt": "\n".join(licenses)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the committed files are not what would be generated",
    )
    args = ap.parse_args()

    generated = build()
    if args.check:
        stale = []
        for name, text in generated.items():
            path = OUT_DIR / name
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(str(path.relative_to(ROOT)))
        if stale:
            print("stale or missing: " + ", ".join(stale), file=sys.stderr)
            print("run: python tools/collect_rust_notices.py", file=sys.stderr)
            return 1
        print(f"third_party/rust-crates/ is current ({len(generated)} files)")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in generated.items():
        path = OUT_DIR / name
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT)} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
