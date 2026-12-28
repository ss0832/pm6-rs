# SPDX-License-Identifier: GPL-3.0-or-later
"""The Python surface must carry what the Rust core computes.

``test_stubs.py`` compares ``_native.pyi`` against the compiled extension, which is one
link of the chain. It does not compare the ``native.py`` wrapper against the extension,
and it cannot see the ASE calculator at all — so a wrapper that accepts an argument and
forgets to pass it on, or a calculator that records a setting and ignores it, both went
unnoticed. Each defect below was live in 0.2.3.

These are behavioural checks rather than inspection: what a caller asks for has to change
what a caller gets back.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import pm6_rs
from pm6_rs import native

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.build import molecule  # noqa: E402
from pm6_rs.ase import PM6  # noqa: E402

NATIVE_PY = pathlib.Path(native.__file__).resolve()


# --- the wrapper layer -------------------------------------------------------------


def _unused_arguments() -> dict[str, list[str]]:
    """Wrapper parameters that the wrapper body never mentions.

    The criterion is *use*, not forwarding: a wrapper is free to rename
    (``n, p = _as_lists(numbers, positions)``), normalise
    (``kpts=None if kpts is None else [int(k) for k in kpts]``), or consume an argument to
    build another. What it may not do is declare a parameter and then never refer to it
    again — that argument cannot possibly reach the extension, whatever the body does.
    """
    tree = ast.parse(NATIVE_PY.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        args = fn.args
        params = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
        wraps_extension = any(
            isinstance(c.func, ast.Attribute)
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == "_native"
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
        )
        if not wraps_extension:
            continue
        used = {
            node.id
            for stmt in fn.body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
        }
        missing = [p for p in params if p not in used]
        if missing:
            out[fn.name] = missing
    return out


def test_every_wrapper_argument_reaches_the_extension():
    """A parameter accepted and then dropped is worse than one that does not exist.

    ``phonons_dfpt`` accepted ``allow_undersampled_cell`` and never passed it on, so the
    override silently did nothing — and the ASE calculator passed it in good faith. The
    same class of defect was fixed once before, in 0.2.1, for other functions; this is
    the check that stops it coming back a third time.
    """
    unused = _unused_arguments()
    assert not unused, (
        "these `native.py` wrappers accept arguments they never use: "
        + "; ".join(f"{fn}({', '.join(args)})" for fn, args in sorted(unused.items()))
    )


def test_allow_undersampled_cell_reaches_phonons_dfpt():
    """The override has to work through the wrapper, not only through the extension.

    A `[1,1,1]` mesh on a 3 A cell is Gamma-only sampling and is refused. That refusal is
    correct, and `allow_undersampled_cell` is its documented escape hatch; a hatch that
    does not open is a worse failure than no hatch at all.
    """
    numbers = [9, 1]
    positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]]
    cell = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]
    qpoints = [[0.0, 0.0, 0.0]]

    with pytest.raises(Exception, match="Gamma-only|undersampled"):
        pm6_rs.phonons_dfpt(numbers, positions, cell, qpoints, kpts=[1, 1, 1])

    # With the override the same call is answered rather than refused.
    out = pm6_rs.phonons_dfpt(
        numbers, positions, cell, qpoints, kpts=[1, 1, 1], allow_undersampled_cell=True
    )
    assert out["modes"], "the override was accepted but produced no modes"


# --- the periodic response properties ----------------------------------------------


def _water_in_a_box():
    """A neutral molecule in a box large enough that the images cannot see each other."""
    numbers = [8, 1, 1]
    positions = [[0.0, 0.0, 0.0], [0.958, 0.0, 0.0], [-0.24, 0.928, 0.0]]
    edge = 40.0 * 0.52917721067  # 40 Bohr, in Angstrom
    cell = [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]]
    return numbers, positions, cell


def test_response_properties_reach_python_with_their_sum_rule():
    """Born charges, alpha and eps_inf all the way out to the package namespace.

    The numbers themselves are pinned in Rust against independent routes; what this
    checks is that they survive the crossing with their shapes and their names, and that
    the two self-checks the API promises — the Born sum rule and the polarizability
    asymmetry — come back rather than being quietly dropped on the way.
    """
    numbers, positions, cell = _water_in_a_box()
    out = pm6_rs.response_properties(
        numbers, positions, cell, kpts=[1, 1, 1], properties=["born", "dielectric"]
    )

    z = out["born_charges"]
    assert len(z) == 3, "one tensor per atom"
    assert all(len(t) == 3 and all(len(r) == 3 for r in t) for t in z), "3x3 each"
    assert out["born_charge_sum_rule_e"] < 1.0e-5, out["born_charge_sum_rule_e"]

    # Z* must not be the rigid-ion charge, or nothing was computed.
    assert max(abs(z[0][a][a]) for a in range(3)) > 0.1

    eps = out["dielectric_tensor"]
    assert all(eps[a][a] > 1.0 for a in range(3)), eps
    assert out["polarizability_asymmetry_bohr3"] < 1.0e-6
    # A single water in a 40 Bohr box is mostly vacuum, so eps_inf sits just above 1.
    assert all(eps[a][a] < 1.01 for a in range(3)), eps


def test_the_dielectric_tensor_refuses_a_slab_from_python():
    """The refusal has to survive the boundary too, complete with the alternative it names."""
    numbers, positions, cell = _water_in_a_box()
    with pytest.raises(Exception, match="polarizability"):
        pm6_rs.response_properties(
            numbers,
            positions,
            cell,
            pbc=(True, True, False),
            kpts=[1, 1, 1],
            properties=["dielectric"],
        )
    # ...and the alternative it names actually works there.
    out = pm6_rs.response_properties(
        numbers,
        positions,
        cell,
        pbc=(True, True, False),
        kpts=[1, 1, 1],
        properties=["polarizability"],
    )
    assert out["polarizability_bohr3"][0][0] > 0.0


def test_an_unknown_response_property_is_refused():
    """Silently ignoring a misspelt property would return an answer to a different question."""
    numbers, positions, cell = _water_in_a_box()
    with pytest.raises(Exception, match="unknown property"):
        pm6_rs.response_properties(
            numbers, positions, cell, kpts=[1, 1, 1], properties=["dielectic"]
        )


# --- the smeared free energy -------------------------------------------------------


def _metallic_chain():
    """An evenly spaced hydrogen chain: a half-filled band, so weight at the Fermi level.

    A gapped cell has zero electronic entropy no matter how wide the smearing, so it
    cannot distinguish `F` from `E` and cannot test this at all.
    """
    return Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[[2.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 18.0]],
        pbc=[True, False, False],
    )


def test_the_entropy_crosses_the_binding_boundary():
    """`-TS` is computed by the k-point SCF and has to be reported, not dropped.

    `KpointResult` has carried `entropy_ev` and `energy_zero_broadening_ev` since
    smearing was added, and neither appeared anywhere in the bindings, so every consumer
    saw `E` under three different names.
    """
    r = native.calculate(
        [1, 1],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=[[2.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 18.0]],
        pbc=(True, False, False),
        kpts=[12, 1, 1],
        smearing="fermi-dirac",
        smearing_width_ev=0.2,
    )
    for key in (
        "electronic_entropy_ev",
        "electronic_free_energy_ev",
        "energy_zero_broadening_ev",
    ):
        assert key in r, f"{key} is missing from the result dict"

    e, s = r["energy_ev"], r["electronic_entropy_ev"]
    assert s < 0.0, f"a partly filled band must carry entropy, got -TS = {s}"
    # The two derived energies are exactly their definitions, not approximations.
    assert r["electronic_free_energy_ev"] == pytest.approx(e + s, abs=1e-12)
    assert r["energy_zero_broadening_ev"] == pytest.approx(e + 0.5 * s, abs=1e-12)


def test_the_entropy_is_linear_in_the_smearing_width():
    """`-TS` for a half-filled band is proportional to the width, which pins the sign
    and the scale together — a constant offset or a dropped factor would not scale."""
    widths = [0.05, 0.1, 0.2]
    entropies = []
    for w in widths:
        r = native.calculate(
            [1, 1],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            cell=[[2.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 18.0]],
            pbc=(True, False, False),
            kpts=[12, 1, 1],
            smearing="fermi-dirac",
            smearing_width_ev=w,
        )
        entropies.append(r["electronic_entropy_ev"])
    for (w0, s0), (w1, s1) in zip(zip(widths, entropies), zip(widths[1:], entropies[1:])):
        assert s1 / s0 == pytest.approx(w1 / w0, rel=0.05), (
            f"-TS should scale with the width: {s0} at {w0} eV vs {s1} at {w1} eV"
        )


def test_ase_free_energy_is_not_the_total_energy_under_smearing():
    """ASE optimizers and MD integrators read `free_energy`, and the forces are its
    gradient. Reporting `E` there hands them a potential inconsistent with its own
    forces; the error is the whole `-TS`, which is not small for a metal."""
    atoms = _metallic_chain()
    atoms.calc = PM6(kpts=[12, 1, 1], smearing="fermi-dirac", smearing_width_ev=0.2)
    energy = atoms.get_potential_energy()
    free_energy = atoms.calc.results["free_energy"]
    assert free_energy < energy, (
        f"free_energy ({free_energy}) must lie below the E0 energy ({energy}) "
        "by half the entropy term"
    )


def test_a_gapped_cell_has_no_entropy_to_report():
    """The counterpart: where there is no weight at the Fermi level the three energies
    coincide, so this change moves nothing for an insulator."""
    r = native.calculate(
        [9, 1],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]],
        cell=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        pbc=(True, True, True),
        # 6x6x6, not 4x4x4: on a 3 A cell the latter's Born-von Karman supercell is 22.7 Bohr,
        # inside the 30 Bohr integral cutoff, and 0.2.6 refuses that rather than returning a
        # number that differs by tens of eV. Nothing here depends on the mesh -- the assertions
        # are that a gapped cell reports no entropy -- so it takes the one that is allowed.
        kpts=[6, 6, 6],
        smearing="fermi-dirac",
        smearing_width_ev=0.2,
    )
    assert r["electronic_entropy_ev"] == pytest.approx(0.0, abs=1e-12)
    assert r["electronic_free_energy_ev"] == pytest.approx(r["energy_ev"], abs=1e-12)
    assert r["energy_zero_broadening_ev"] == pytest.approx(r["energy_ev"], abs=1e-12)


def test_the_electronic_and_vibrational_free_energies_are_distinct_quantities():
    """Two different free energies live in this API and must not be confused.

    `electronic_free_energy_ev` is the Mermin functional of the *electrons*:
    `F_el = E_el - T*S_el`, with `S_el` the entropy of the fractional orbital occupations the
    smearing produces. It is what the SCF minimises and what the forces are the gradient of.

    `vibrational_free_energy_ev` is the harmonic free energy of the *nuclei*, summed over
    phonon modes at a temperature. It is a thermal correction on top of a converged electronic
    structure, not a replacement for it.

    They are independent contributions with the same two words in their names, so this pins
    that both exist, that they are reported by different calls, and that they are not equal.
    """
    numbers = [1, 1]
    positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    cell = [[2.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 18.0]]

    electronic = native.calculate(
        numbers,
        positions,
        cell=cell,
        pbc=(True, False, False),
        kpts=[12, 1, 1],
        smearing="fermi-dirac",
        smearing_width_ev=0.2,
    )
    assert "vibrational_free_energy_ev" not in electronic, (
        "an SCF result must not carry a vibrational free energy: no phonons were computed"
    )

    vibrational = native.phonons(
        numbers,
        positions,
        cell=cell,
        pbc=(True, False, False),
        # [12,1,1], not [4,1,1]: the supercell route divides the mesh by the supercell factor,
        # so [4,1,1] on a 2x cell samples the 4 A repeat with [2,1,1] -- a Born-von Karman
        # supercell of 15.1 Bohr, inside the 30 Bohr integral cutoff, which 0.2.6 refuses.
        # [12,1,1] halves to [6,1,1] on that repeat and clears it.
        kpts=[12, 1, 1],
        supercell=(2, 1, 1),
        temperature_k=300.0,
    )
    assert "vibrational_free_energy_ev" in vibrational
    assert "electronic_free_energy_ev" not in vibrational, (
        "a phonon result must not carry the electronic free energy under a bare name"
    )
    assert vibrational["vibrational_free_energy_ev"] != pytest.approx(
        electronic["electronic_free_energy_ev"], abs=1e-6
    )


# --- the ASE calculator's own state ------------------------------------------------


def test_set_changes_the_answer():
    """`calc.set(...)` is ASE's documented way to change a calculator's settings.

    It writes to `self.parameters`, which a calculator reading its settings from
    attributes never consults — so the call was recorded and then ignored, and the second
    `get_potential_energy` returned the first answer.
    """
    atoms = molecule("H2O")
    atoms.calc = PM6()
    plain = atoms.get_potential_energy()
    atoms.calc.set(method="pm6-d3h4")
    changed = atoms.get_potential_energy()
    assert changed != plain, "set(method=...) was ignored"

    reference = molecule("H2O")
    reference.calc = PM6(method="pm6-d3h4")
    assert changed == pytest.approx(reference.get_potential_energy(), abs=1e-10), (
        "set(method=...) must give exactly what the constructor gives"
    )


def test_assigning_a_setting_invalidates_the_cached_result():
    """Assigning the attribute directly bypasses `set` entirely, so a recorded-change
    check would not see it. `check_state` compares the values instead."""
    atoms = molecule("H2O")
    atoms.calc = PM6()
    plain = atoms.get_potential_energy()
    atoms.calc.method = "pm6-d3h4"
    assert atoms.get_potential_energy() != plain, "a direct attribute change was ignored"


def test_an_empty_dc_dict_means_defaults_rather_than_off():
    """`{}` means "divide-and-conquer with its default settings" everywhere else --
    `parse_dc` reads it that way and the CLI's bare `--dc` builds exactly that. A falsy
    test in the calculator turned the request to enable DC into a request to disable it."""
    calc = PM6(dc={})
    assert calc.dc == {}, "PM6(dc={}) must keep the empty dict, not collapse it to None"
    assert PM6(dc=None).dc is None


# --- the command line ---------------------------------------------------------------


def _run_cli(tmp_path, args, cell=True):
    """Run the console script in-process and return (exit code, stdout)."""
    import contextlib
    import io

    from pm6_rs import cli

    xyz = tmp_path / "hf.xyz"
    header = (
        'Lattice="3.0 0.0 0.0 0.0 3.0 0.0 0.0 0.0 3.0" pbc="T T T"'
        if cell
        else "molecule"
    )
    xyz.write_text(
        f"2\n{header}\nF 0.0 0.0 0.0\nH 0.0 0.0 0.92\n", encoding="utf-8"
    )
    out = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out):
        try:
            code = cli.main([*args, str(xyz)])
        except SystemExit as exc:  # argparse, and the CLI's own refusals
            code = exc.code if isinstance(exc.code, int) else 1
        except (ValueError, OSError):
            # What `_entry` turns into a non-zero exit and a message; the native layer
            # raises `ValueError` for a refusal such as the Gamma-only guard.
            code = 1
    return code, out.getvalue()


def test_the_cli_computes_a_periodic_hessian(tmp_path):
    """The periodic Hessian is reachable from the command line.

    It used to refuse with "not exposed through this command yet", pointing at the Rust CLI —
    while `native.periodic_hessian` had been exported, stubbed, and used by the ASE calculator
    for a release. The capability was there; only this branch had not noticed.
    """
    # 6,6,6 for the reason `test_a_gapped_cell_has_no_entropy_to_report` gives: the fixture's
    # 3 A cell needs that much before its Born-von Karman supercell clears the integral cutoff.
    code, out = _run_cli(tmp_path, ["hessian", "--kpts", "6,6,6"])
    assert code == 0, out
    assert "q = 0" in out, f"expected the periodic Hessian header, got:\n{out[:200]}"
    rows = [line for line in out.splitlines() if not line.startswith("#")]
    assert len(rows) == 6, f"a two-atom cell has a 6x6 Hessian, got {len(rows)} rows"


def test_the_cli_can_override_the_undersampled_cell_refusal(tmp_path):
    """A guard needs a working escape hatch on every surface that can hit it.

    `--allow-undersampled-cell` existed in the Python API and in the ASE calculator and in
    neither command line, so a user who hit the Gamma-only refusal from a shell had no way
    through it.
    """
    code, out = _run_cli(tmp_path, ["energy", "--kpts", "1,1,1"])
    assert code != 0, "a Gamma-only mesh on a 3 A cell must be refused"

    code, out = _run_cli(
        tmp_path, ["energy", "--kpts", "1,1,1", "--allow-undersampled-cell"]
    )
    assert code == 0, out
    assert "Total energy" in out


def test_an_unknown_setting_is_refused():
    """ASE's base class absorbs arbitrary keyword arguments, which turns a typo into a
    silently ignored setting. The Rust side refuses unknown keys on purpose in
    `apply_scf_options` and `parse_dc`; this boundary now does the same."""
    with pytest.raises(TypeError, match="unknown PM6 calculator setting"):
        PM6(mehtod="pm6-d3h4")
