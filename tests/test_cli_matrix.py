# SPDX-License-Identifier: GPL-3.0-or-later
"""Every command, mechanically, against every kind of system it can be handed.

The defect this exists for shipped in 0.2.5: ``pm6-rs optimize`` read a key the native
layer never set, so it wrote its output geometry, printed ``Converged:``, and then died
with ``KeyError: 'energy_ev'``. Nothing caught it because no test had ever run the
``optimize`` subcommand -- the CLI end-to-end coverage was ``--help``, ``charges`` and
``energy`` on one water molecule.

A bug of that shape is invisible to unit tests by construction: every layer underneath
was correct, and the only thing wrong was the name of a key at the seam between them.
The only thing that finds it is running the command.

So this enumerates the product of

  command x system x method x reference x option group

and runs each one as a subprocess. Two assertions:

* ``Traceback`` never appears in stderr. Not for a bad geometry, not for an unsupported
  combination, not ever -- a traceback means this program failed in a way it did not
  anticipate, which is the class the ``KeyError`` belonged to.
* The outcome matches :func:`expected_refusal`, which is an explicit table of *which*
  combinations are meant to be refused and with what message. A case that was supposed
  to succeed and did not is a failure; so is a case that was supposed to be refused and
  quietly returned a number instead. An allow-list of "errors we tolerate" would only
  have caught the first of those.

Two tiers. The default one is pairwise: every command against two representative
systems, every method and every reference against a representative command, and every
option against a representative command -- enough to reach each cell of each dimension.
``--runslow`` adds the full cartesian product. Expensive commands (Hessians, phonons)
are skipped on the heavy crystal in both tiers; they are covered on the small cells,
and a phonon spectrum of rocksalt through the CLI is a benchmark, not a test.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"

# Commands whose cost is a Hessian, a phonon spectrum or an optimization -- fine on a
# three-atom molecule, minutes on an eight-atom crystal with a converged k-mesh.
EXPENSIVE = frozenset(
    {
        "optimize",
        "saddle",
        "frequencies",
        "hessian",
        "ir",
        "phonons",
        "phonons-dfpt",
        "response",
        "orbital-response",
    }
)


@dataclasses.dataclass(frozen=True)
class System:
    """An input geometry plus whatever arguments make it well-posed."""

    name: str
    xyz: str
    args: tuple[str, ...] = ()
    periodic: bool = False
    #: How many axes are periodic. The dielectric tensor is 3-D only.
    dimensionality: int = 0
    has_d: bool = False
    open_shell: bool = False
    #: Slow enough that the expensive commands are not worth running on it.
    heavy: bool = False
    #: Supercell for `phonons`, which builds one and solves it at Gamma -- so it has to be
    #: big enough to clear the same image-distance criterion every Gamma calculation does.
    #: 2.55 A x 8 = 38.5 Bohr, past the 30 Bohr integral cutoff and three bonds.
    phonon_supercell: str = "1,1,8"


SYSTEMS = (
    System("water", "water.xyz"),
    System("radical", "methyl_radical.xyz", ("--multiplicity", "2"), open_shell=True),
    System("h2s", "h2s.xyz", has_d=True),
    System("chain", "polyethylene.xyz", periodic=True, dimensionality=1),
    System(
        "crystal",
        "nacl.xyz",
        periodic=True,
        dimensionality=3,
        heavy=True,
        phonon_supercell="3,3,3",
    ),
)

COMMANDS = (
    "energy",
    "gradient",
    "forces",
    "charges",
    "optimize",
    "saddle",
    "frequencies",
    "hessian",
    "orbitals",
    "molden",
    "ir",
    "stress",
    "phonons",
    "phonons-dfpt",
    "bands",
    "response",
    "dipole-derivatives",
    "orbital-response",
)

METHODS = ("pm6", "pm6-d3", "pm6-d3h4", "pm6-d3h4x")
REFERENCES = ("auto", "rhf", "uhf")

#: Arguments a command needs before it is even a well-formed request. `bands` without a
#: path and `phonons-dfpt` without q points are refusals about the command line rather
#: than about the physics, and they have their own tests below.
REQUIRED_ARGS = {
    "bands": ("--path", "0,0,0;0.5,0,0;0.5,0.5,0"),
    "phonons-dfpt": ("--qpoints", "0,0,0"),
}

#: Option groups swept against a representative command. Each entry is (label, args,
#: whether it needs a periodic system).
OPTION_GROUPS = (
    ("charge", ("--charge", "1", "--multiplicity", "2"), False),
    ("field", ("--field", "0.01,0,0"), False),
    ("dc", ("--dc",), False),
    ("dc-tuned", ("--dc", "--dc-core-size", "4", "--dc-buffer", "8.0"), False),
    # The tuning flags no longer imply --dc, so this must run the dense path.
    ("no-dc", ("--no-dc", "--dc-buffer", "8.0"), False),
    ("kpts", ("--kpts", "1,1,8"), True),
    ("pbc", ("--pbc", "FFT"), True),
    ("smearing-fd", ("--smearing", "fermi-dirac", "--smearing-width", "0.05"), True),
    ("smearing-gauss", ("--smearing", "gaussian"), True),
    ("charged-none", ("--charged-cell", "none"), True),
    ("charged-mp", ("--charged-cell", "makov-payne"), True),
    ("undersampled", ("--kpts", "1,1,1", "--allow-undersampled-cell"), True),
    ("pbc-axis", ("--pbc-x", "false", "--pbc-z", "true"), True),
    ("pbc-name", ("--pbc", "z"), True),
    ("kpts-scalar", ("--kpts", "8"), True),
    ("relax-ions", ("--relax", "ions"), True),
    ("relax-cell", ("--relax", "cell", "--cell-mask", "0,0,1,0,0,0"), True),
    # `response` on a chain works as long as the dielectric tensor is not asked for.
    ("properties", ("--properties", "born,polarizability"), True),
    ("scf-tuning", ("--max-scf", "300", "--damping", "0.4", "--level-shift", "1.0"), False),
    ("no-diis", ("--no-diis",), False),
    ("h4-smoothing", ("--h4-smoothing", "c2", "--method", "pm6-d3h4"), False),
    ("sanity", ("--sanity",), False),
    ("mm-correction", ("--mm-correction",), False),
    ("mm-correction-cell", ("--mm-correction",), True),
)


@dataclasses.dataclass(frozen=True)
class Case:
    command: str
    system: System
    extra: tuple[str, ...]
    label: str

    @property
    def argv(self) -> list[str]:
        required = list(REQUIRED_ARGS.get(self.command, ()))
        if self.command == "phonons":
            required = ["--supercell", self.system.phonon_supercell]
        return [
            self.command,
            self.system.xyz,
            *self.system.args,
            *required,
            *self.extra,
        ]


def extra_text(case: Case) -> str:
    """The case's extra arguments as one string, for rules that depend on them."""
    return " ".join(case.extra)


#: The commands that run through the one entry point which knows both.
REPORTING = {"energy", "charges", "gradient", "forces", "stress"}


def expected_refusal(case: Case) -> str | None:
    """The message this combination must be refused with, or ``None`` if it must work.

    This is the specification, not a description of current behaviour: a combination
    missing from here is one the CLI is required to carry out.
    """
    cmd, sys_ = case.command, case.system
    extra = set(case.extra)

    if not sys_.periodic and cmd in ("stress", "phonons", "phonons-dfpt", "bands", "response"):
        return "needs a periodic cell"
    # An option that a command cannot honour is an error, not a remark that goes missing.
    if "--properties" in extra and cmd != "response":
        return "--properties is for response"
    if "--relax" in extra and "ions" not in extra and cmd != "optimize":
        return "--relax is for optimize"
    if "--dc" in extra and cmd not in REPORTING | {"optimize"}:
        return "no divide-and-conquer form"
    if extra & {"--sanity", "--strict"} and cmd not in REPORTING:
        return "no physical-validity report"

    if "rhf" in extra and sys_.open_shell:
        # A closed-shell determinant cannot represent an odd electron count. Refusing beats
        # silently promoting the request to UHF, which is what `auto` is for.
        return "RHF requested for an open-shell system"
    if "--charge" in extra and sys_.open_shell:
        # The option group sets charge +1 with multiplicity 2; on a doublet that is an even
        # electron count with an odd multiplicity.
        return "multiplicit"

    if "--field" in extra and sys_.periodic:
        # A uniform potential is not lattice-periodic, so it has no meaning for a cell.
        return "molecular-only"

    if sys_.periodic:
        if cmd == "frequencies":
            return "use `phonons`"
        if cmd == "orbitals":
            return "use `bands`"
        if cmd == "molden":
            return r"no \[MO\] block"
        if cmd == "ir":
            return "use `phonons`"
        if cmd == "saddle":
            # `optimize` relaxes a cell as of 0.2.6; a periodic P-RFO does not exist.
            return "there is no periodic P-RFO"
        if cmd == "dipole-derivatives":
            # A cell has Born effective charges instead; `response` computes them.
            return "molecular"
        if cmd == "orbital-response":
            return "molecular only"
        if cmd == "response" and sys_.dimensionality < 3 and "born" not in extra_text(case):
            # `response` defaults to born + dielectric, and the dielectric tensor needs three
            # periodic axes: on a slab or a chain the depolarizing field is direction-dependent
            # and no single tensor describes it. Refusing beats returning one axis's answer.
            return "3-D cell"
    elif sys_.open_shell or "uhf" in extra or "--charge" in extra:
        if cmd == "orbital-response":
            return "closed-shell only"
        if cmd in ("ir", "dipole-derivatives") and sys_.name == "h2s":
            return "s/p only"

    return None


#: Commands that may legitimately fail on some inputs, and the message they must fail with.
#:
#: `saddle` is a *local* first-order saddle-point search, and the matrix hands it ordinary
#: equilibrium geometries because that is what a user will do. P-RFO then walks uphill from a
#: minimum with no saddle to find, and on H2S it reaches a geometry whose SCF does not
#: converge in 500 iterations. Refusing loudly there is correct -- returning a "transition
#: state" from a point where the wavefunction does not exist would not be -- so this is an
#: accepted outcome rather than a required one: exit 0 is fine too.
TOLERATED_FAILURES = {
    "saddle": r"did not converge",
    "optimize": r"did not converge",
}


def _build_cases() -> tuple[list[Case], list[Case]]:
    """Return (fast, slow). The two are disjoint, so `--runslow` adds work rather than
    repeating it."""
    fast: list[Case] = []
    seen: set[tuple[str, ...]] = set()

    def add(target: list[Case], command: str, system: System, extra=(), label="") -> None:
        case = Case(command, system, tuple(extra), label)
        key = tuple(case.argv)
        if key in seen:
            return
        seen.add(key)
        target.append(case)

    # Pairwise: every command against a molecule and against a cell ...
    for command in COMMANDS:
        for system in SYSTEMS:
            if system.heavy or (system.name not in ("water", "chain")):
                continue
            add(fast, command, system)
    # ... every method and every reference against commands that read them ...
    for method in METHODS:
        for command in ("energy", "gradient", "frequencies"):
            add(fast, command, SYSTEMS[0], ("--method", method), method)
        add(fast, "energy", SYSTEMS[3], ("--method", method), method)
    for reference in REFERENCES:
        for system in (SYSTEMS[0], SYSTEMS[1]):
            add(fast, "energy", system, ("--reference", reference), reference)
    # ... and every option group against one command it applies to.
    for label, args, needs_cell in OPTION_GROUPS:
        system = SYSTEMS[3] if needs_cell else SYSTEMS[0]
        add(fast, "energy", system, args, label)

    # The full product.
    slow: list[Case] = []
    for command in COMMANDS:
        for system in SYSTEMS:
            if system.heavy and command in EXPENSIVE:
                continue
            for method in METHODS:
                for reference in REFERENCES:
                    add(slow, command, system, ("--method", method, "--reference", reference))
    for label, args, needs_cell in OPTION_GROUPS:
        for command in COMMANDS:
            for system in SYSTEMS:
                if system.periodic != needs_cell or system.heavy:
                    continue
                if command in EXPENSIVE and system.periodic:
                    continue
                add(slow, command, system, args, label)
    return fast, slow


FAST_CASES, SLOW_CASES = _build_cases()


def _case_id(case: Case) -> str:
    tail = "-" + case.label if case.label else ""
    extra = "" if case.label else ("-" + "_".join(case.extra).replace("--", "") if case.extra else "")
    return f"{case.command}-{case.system.name}{tail}{extra}"


@pytest.fixture(scope="session")
def cli_dir(tmp_path_factory):
    """A scratch directory holding the example inputs.

    ``optimize`` and ``molden`` write next to their input, so the matrix runs in a copy
    rather than dirtying ``examples/`` -- and running there also proves the CLI works on
    a relative path in the current directory, which is how it is actually used.
    """
    d = tmp_path_factory.mktemp("cli_matrix")
    for xyz in EXAMPLES.glob("*.xyz"):
        shutil.copy(xyz, d / xyz.name)
    return d


def _run(case: Case, cli_dir) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pm6_rs.cli", *case.argv],
        capture_output=True,
        cwd=str(cli_dir),
    )
    stderr = proc.stderr.decode("utf-8", "replace")
    stdout = proc.stdout.decode("utf-8", "replace")
    shown = " ".join(case.argv)

    # Unconditional. A traceback is this program failing in a way it did not anticipate,
    # whatever the combination -- and it is what the 0.2.5 `optimize` defect looked like.
    assert "Traceback" not in stderr, f"pm6-rs {shown} raised:\n{stderr}"

    expected = expected_refusal(case)
    if expected is None:
        tolerated = TOLERATED_FAILURES.get(case.command)
        if proc.returncode != 0 and tolerated and re.search(tolerated, stderr + stdout):
            return
        assert proc.returncode == 0, (
            f"pm6-rs {shown} should have run, exit {proc.returncode}:\n{stderr}\n{stdout}"
        )
        assert stdout.strip(), f"pm6-rs {shown} exited 0 and printed nothing"
    else:
        assert proc.returncode != 0, (
            f"pm6-rs {shown} should have been refused ({expected!r}) and instead "
            f"returned:\n{stdout}"
        )
        combined = stderr + stdout
        assert re.search(expected, combined), (
            f"pm6-rs {shown} was refused with the wrong message.\n"
            f"expected to match {expected!r}, got:\n{combined}"
        )


@pytest.mark.parametrize("case", FAST_CASES, ids=[_case_id(c) for c in FAST_CASES])
def test_command_matrix(case, cli_dir):
    _run(case, cli_dir)


@pytest.mark.slow
@pytest.mark.parametrize("case", SLOW_CASES, ids=[_case_id(c) for c in SLOW_CASES])
def test_command_matrix_full(case, cli_dir):
    _run(case, cli_dir)


# --- the argument-level refusals, which are about the command line rather than physics ---


@pytest.mark.parametrize(
    "argv, message",
    [
        (["bands", "polyethylene.xyz"], "needs --path"),
        (["phonons-dfpt", "polyethylene.xyz"], "needs --qpoints"),
        (["energy", "polyethylene.xyz", "--pbc", "TT"], "three flags"),
        (["energy", "polyethylene.xyz", "--pbc", "maybe"], "three flags"),
        (["energy", "polyethylene.xyz", "--pbc", "T,maybe,F"], "true/false"),
        (["energy", "polyethylene.xyz", "--pbc-x", "maybe"], "true/false"),
        (["energy", "polyethylene.xyz", "--kpts", "0,0,0"], "must be positive"),
        (["energy", "polyethylene.xyz", "--kpts", "2,2"], "one or three integers"),
        # --pbc describes a lattice, and a molecule has none.
        (["energy", "water.xyz", "--pbc", "TFF"], "there is no lattice"),
        (["energy", "water.xyz", "--pbc-z", "true"], "there is no lattice"),
        (["optimize", "polyethylene.xyz", "--cell-mask", "1,0"], "six flags"),
        (["optimize", "polyethylene.xyz", "--relax", "nonsense"], "invalid choice"),
        (["energy", "water.xyz", "--field", "0.01,0"], "three components"),
        (["energy", "water.xyz", "--cell", "1 2"], "three edge lengths or nine"),
        (["energy", "no_such_file.xyz"], "no_such_file"),
        (["nonsense", "water.xyz"], "invalid choice"),
    ],
)
def test_malformed_requests_are_refused_without_a_traceback(argv, message, cli_dir):
    proc = subprocess.run(
        [sys.executable, "-m", "pm6_rs.cli", *argv], capture_output=True, cwd=str(cli_dir)
    )
    combined = (proc.stderr + proc.stdout).decode("utf-8", "replace")
    assert proc.returncode != 0, f"pm6-rs {' '.join(argv)} should have been refused"
    assert "Traceback" not in combined, combined
    assert re.search(message, combined), f"expected {message!r} in:\n{combined}"


def test_the_matrix_covers_every_command():
    """A command added to the CLI and not to `COMMANDS` would otherwise go untested."""
    from pm6_rs import cli

    parser_commands = None
    for action in cli.build_parser()._actions:
        if action.dest == "command":
            parser_commands = set(action.choices)
    assert parser_commands is not None, "the CLI no longer has a `command` positional"
    assert parser_commands == set(COMMANDS), (
        "tests/test_cli_matrix.py is out of step with the CLI: "
        f"only in the CLI {sorted(parser_commands - set(COMMANDS))}, "
        f"only in the matrix {sorted(set(COMMANDS) - parser_commands)}"
    )
