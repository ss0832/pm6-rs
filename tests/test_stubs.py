# SPDX-License-Identifier: GPL-3.0-or-later
"""The type stubs must match the extension they describe.

``_native.pyi`` exists because the compiled extension carries no type information,
and its own header asks the reader to "keep them in step". That instruction was
not kept: ``phonons_dfpt`` shipped in 0.2.1 without a stub, so a type checker
rejected ``pm6_rs.phonons_dfpt`` while the function worked fine at runtime.

pyo3 publishes ``__text_signature__`` for every ``#[pyo3(signature = ...)]``
function, so the two can simply be compared. This is a test rather than a
convention.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

from pm6_rs import _native

STUBS = pathlib.Path(__file__).resolve().parent.parent / "python" / "pm6_rs" / "_native.pyi"


def _stub_signatures() -> dict[str, list[str]]:
    """Parameter names, in order, for every function declared in the stub file."""
    tree = ast.parse(STUBS.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = node.args
            names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
            out[node.name] = names
    return out


def _extension_signatures() -> dict[str, list[str]]:
    """The same, read off the compiled extension."""
    out: dict[str, list[str]] = {}
    for name in dir(_native):
        if name.startswith("_"):
            continue
        fn = getattr(_native, name)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):  # pragma: no cover - no text signature
            continue
        out[name] = list(sig.parameters)
    return out


def test_every_extension_function_has_a_stub():
    missing = sorted(set(_extension_signatures()) - set(_stub_signatures()))
    assert not missing, f"functions with no stub in _native.pyi: {missing}"


def test_no_stub_describes_a_function_that_does_not_exist():
    extra = sorted(set(_stub_signatures()) - set(_extension_signatures()))
    assert not extra, f"stubs for functions the extension does not export: {extra}"


@pytest.mark.parametrize("name", sorted(_extension_signatures()))
def test_stub_parameters_match_the_extension(name):
    """Names *and order*, because these are callable positionally."""
    stub = _stub_signatures().get(name)
    real = _extension_signatures()[name]
    assert stub is not None, f"no stub for {name}"
    assert stub == real, (
        f"{name}: stub declares {stub}\n"
        f"{' ' * len(name)}  extension has {real}"
    )
