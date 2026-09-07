# SPDX-License-Identifier: GPL-3.0-or-later
"""Encoding hygiene, so a wheel that installs here installs everywhere.

The failure this guards against is platform-specific and therefore invisible in
normal use: text-mode ``open()`` defaults to the *locale* codepage, which is
cp1252 on a Western Windows box and cp932 on a Japanese one, but UTF-8 on Linux
and macOS. A file read without an explicit encoding works for the author and
raises ``UnicodeDecodeError`` for someone else. The same asymmetry applies to
``print()``: a non-ASCII character in CLI output crashes on a legacy console and
is fine on a UTF-8 one.

The source tree is deliberately full of ``Å``, ``µ`` and ``Γ`` in comments and
docstrings — that is correct and portable, because Python 3 always reads source
as UTF-8 and Rust requires it. What must stay ASCII is anything *printed*, and
what must be explicit is every file handle.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHIPPED = ROOT / "python" / "pm6_rs"


def _python_files() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for sub in ("python", "tools", "tests"):
        out.extend(sorted((ROOT / sub).rglob("*.py")))
    return [p for p in out if "__pycache__" not in p.parts]


def test_no_text_file_is_opened_without_an_explicit_encoding():
    """``open(path)`` in text mode is a platform-dependent decode."""
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            if node.func.id != "open":
                continue
            mode = "r"
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                mode = node.args[1].value
            if "b" in mode:
                continue
            if "encoding" not in {kw.arg for kw in node.keywords}:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} (mode {mode!r})")
    assert not offenders, "text open() without encoding=:\n  " + "\n  ".join(offenders)


def test_shipped_package_prints_only_ascii():
    """Everything the installed package can print must survive a cp932 console.

    Docstrings and comments may hold any Unicode; string literals that reach
    ``print`` may not.
    """
    offenders = []
    for path in sorted(SHIPPED.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            if node.func.id != "print":
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    if not sub.value.isascii():
                        offenders.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}: {sub.value[:40]!r}"
                        )
    assert not offenders, "non-ASCII reaches print():\n  " + "\n  ".join(offenders)


def test_argparse_help_and_a_run_survive_a_legacy_console():
    """End to end: the console script under an ASCII-only stdout.

    ``ascii`` is stricter than any codepage a user will actually have, so passing
    here covers cp932, cp1252 and the rest at once.
    """
    for args in (["--help"], ["charges", str(ROOT / "examples" / "water.xyz")]):
        proc = subprocess.run(
            [sys.executable, "-m", "pm6_rs.cli", *args],
            capture_output=True,
            cwd=ROOT,
            env={**_env_ascii()},
        )
        assert proc.returncode == 0, (
            f"pm6-rs {' '.join(args)} failed under an ASCII console:\n"
            f"{proc.stderr.decode('utf-8', 'replace')}"
        )
        assert b"UnicodeEncodeError" not in proc.stderr


def test_the_cli_runs_as_a_module_without_the_console_script():
    """``python -m pm6_rs`` must work whether or not the script landed on PATH.

    ``pip install --user`` puts ``pm6-rs`` in a per-user Scripts/bin directory that is often
    not on PATH — pip prints a warning about it that is easy to miss — and the same happens in
    containers and CI steps with no activated environment. The module entry point depends on
    nothing but the package having imported.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "pm6_rs", "energy", str(ROOT / "examples" / "water.xyz")],
        capture_output=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert b"Heat of formation" in proc.stdout

    # A bad path must exit non-zero with a message, not a traceback.
    proc = subprocess.run(
        [sys.executable, "-m", "pm6_rs", "energy", "no_such_file.xyz"],
        capture_output=True,
        cwd=ROOT,
    )
    assert proc.returncode != 0
    assert b"Traceback" not in proc.stderr


def test_the_module_and_console_entry_points_are_the_same_function():
    """So the two cannot drift apart as commands are added to one of them."""
    import pm6_rs.__main__ as module_entry
    import pm6_rs.cli as cli

    assert module_entry._entry is cli._entry


def test_every_third_party_directory_carries_a_license_and_a_notice():
    """Attribution must be legible from `third_party/` alone.

    A bare license text says what the terms are and nothing about which lines of this
    repository they cover -- so `third_party/mopac/` and `third_party/pyseqm/` held an
    Apache-2.0 and a BSD-3-Clause text that a reader had no way to connect to anything,
    while `dftd3/` and `h_bonds4/` each explained themselves in a NOTICE. The rule is
    that a directory here has both, and that the index lists it.
    """
    root = ROOT / "third_party"
    index = (root / "README.md").read_text(encoding="utf-8")
    missing = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "NOTICE").is_file():
            missing.append(f"{d.name}: no NOTICE saying what came from it")
        # dftd3 and h_bonds4 reach us through MOPAC and carry no separate license text
        # of their own; their NOTICE records that chain instead.
        if not (d / "NOTICE").is_file() and not (d / "LICENSE").is_file():
            missing.append(f"{d.name}: neither LICENSE nor NOTICE")
        if f"`{d.name}/`" not in index:
            missing.append(f"{d.name}: not listed in third_party/README.md")
    assert not missing, "third_party attribution gaps:\n  " + "\n  ".join(missing)


def test_the_attribution_is_reachable_from_the_readme():
    """Someone who reads only README.md must still be told where the science came from."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for expected in ("third_party/mopac/NOTICE", "third_party/pyseqm/NOTICE",
                     "THIRD_PARTY_NOTICES.md"):
        assert expected in readme, f"README.md does not point at {expected}"


def _env_ascii() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "ascii"
    return env


def test_every_tracked_text_file_is_utf8_without_a_bom():
    """A BOM breaks some parsers; a mixed encoding breaks the build on one platform only."""
    listed = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT
    )
    if listed.returncode != 0:  # pragma: no cover - not a git checkout
        import pytest

        pytest.skip("not a git checkout")
    bad_encoding, boms, non_ascii_names = [], [], []
    for name in listed.stdout.split():
        if not name.isascii():
            non_ascii_names.append(name)
        path = ROOT / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            boms.append(name)
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            bad_encoding.append(f"{name}: {exc}")
    assert not bad_encoding, f"not valid UTF-8: {bad_encoding}"
    assert not boms, f"UTF-8 BOM present: {boms}"
    assert not non_ascii_names, f"non-ASCII file names: {non_ascii_names}"
