# SPDX-License-Identifier: GPL-3.0-or-later
"""Native PM6 API (atomic units: Hartree, Bohr).

Thin wrapper over the compiled ``pm6_rs._native`` extension. Input coordinates
are Ångström; energies are returned in Hartree (and, for convenience, the heat
of formation in kcal/mol). This is the raw model surface; the ASE calculator
layer converts to eV/Å.

Every function takes ``charge`` and ``multiplicity``, a ``reference`` selecting
the SCF reference, and a ``method`` selecting the correction variant:

``reference``
    - ``"auto"`` (default): RHF for a closed shell, UHF for an open shell;
    - ``"rhf"``: force restricted (error if the system is open-shell);
    - ``"uhf"``: force unrestricted even for a singlet (spin-symmetry breaking).

``method``
    - ``"pm6"`` (default): plain PM6, no post-SCF corrections;
    - ``"pm6-d3"``: Grimme D3 dispersion (+ the simple H-bond term);
    - ``"pm6-d3h4"``: D3 dispersion + the Řezáč H4 hydrogen-bond correction;
    - ``"pm6-d3h4x"``: D3 + H4 + the halogen-bond (X) correction.

The correction energy, gradient **and Hessian** all track ``method``.

Whatever the method, the results are those of MOPAC **with its keyword** ``NOMM``: without
the molecular-mechanics correction that MOPAC otherwise adds to the rotation about ``CO-NH``
bonds. ``scf={"mm_correction": True}`` adds it, to everything computed from the energy.

``scf``
    An optional dict of SCF and Hessian settings that were previously unreachable from
    Python: ``max_scf``, ``e_tol``, ``p_tol``, ``use_diis``, ``level_shift_ev``,
    ``damping``, ``check_stability`` (molecules: leave saddles and look for the lowest state;
    default ``True``), ``mm_correction`` (see ``method``; default ``False``),
    ``cphf_max_iterations``, ``cphf_tolerance``, ``hessian_memory_mb``, ``hessian_cutoff``
    and ``h4_smoothing`` (``"mopac"`` or ``"c2"``). An unknown key raises rather than being ignored, so a
    typo does not silently leave the default in place.

    ``hessian_memory_mb`` matters for :func:`orbital_response`, which refuses up front
    when the retained ``U`` matrices would exceed it.

``electric_field``
    An optional uniform external field ``[Fx, Fy, Fz]`` in **V/Å**, or ``None``
    (the default) for no field. It enters the SCF, so the energy, the analytic
    gradient and the analytic Hessian all carry it. The convention is
    ``E = −µ·F``; note that **MOPAC's ``FIELD=`` keyword is the negative of this
    vector**, so a triple copied from a MOPAC input must be negated.

    Molecular only — including divide-and-conquer, which is a molecular engine.
    A field combined with a periodic ``cell`` raises rather than being ignored:
    a uniform potential is not lattice-periodic, so it has no meaning there.

    For a **charged** molecule the field energy depends on where the origin is.
    That is physics, not a defect, and the origin is the coordinate origin.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _native


def _as_field(field):
    """Normalize an electric field to three plain floats, or ``None``.

    Units are **V/Å** at this boundary, as everywhere else in the Python API; the
    Rust layer converts to its internal V/Bohr. ``None`` is not the same as a zero
    field internally — it takes the untouched, field-free code path — though the two
    give identical numbers.
    """
    if field is None:
        return None
    v = np.asarray(field, dtype=float).reshape(-1)
    if v.size != 3:
        raise ValueError(
            "electric_field must have three components [Fx, Fy, Fz] in V/Angstrom"
        )
    return [float(x) for x in v]


def _whole(name, value, least=0):
    """``value`` as an int of at least ``least``. ``int`` alone would cut 8.9 to 8."""
    number = int(value)
    if number != value or number < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    return number


def _positive(name, value, zero=False):
    """A finite float above zero, or with ``zero`` not below it."""
    number = float(value)
    if not (number > 0 or (zero and number == 0)) or number == float("inf"):
        raise ValueError(f"{name} must be {'zero or more' if zero else 'above zero'}, got {value!r}")
    return number


def _mesh(name, value):
    """Three whole numbers above zero."""
    value = list(value)
    if len(value) != 3:
        raise ValueError(f"{name} must be three whole numbers, got {value!r}")
    return [_whole(name, v, 1) for v in value]


def _flags(name, value, count):
    """``count`` booleans, or one for all of them."""
    if isinstance(value, (bool, np.bool_)):
        return [bool(value)] * count
    # The string "TFF" has three true characters.
    if isinstance(value, (str, bytes)) or len(value) != count or any(v not in (0, 1) for v in value):
        raise ValueError(f"{name} must be {count} booleans, got {value!r}")
    return [bool(v) for v in value]


def _as_lists(numbers, positions):
    numbers = [_whole("an atomic number", z) for z in np.asarray(numbers).reshape(-1)]
    positions = np.asarray(positions, dtype=float)
    # A flat list of 3N numbers has one reading; a (3, N) array has the wrong one.
    if positions.shape not in ((len(numbers), 3), (3 * len(numbers),)):
        raise ValueError(
            "positions must have shape (%d, 3) for %d atoms, got %s"
            % (len(numbers), len(numbers), positions.shape)
        )
    return numbers, positions.reshape(len(numbers), 3).tolist()


def single_point(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
    strict: bool = False,
) -> dict:
    """PM6 single-point energy and properties.

    The result carries a ``sanity`` list: the physical validity checks that ran on it.
    An entry has ``check``, ``severity`` (``"violation"`` or ``"suspicion"``) and
    ``detail``. A **violation** breaks an exact identity and raises rather than being
    reported, since no physically odd system produces one; a **suspicion** is a bounded
    quantity outside its plausible range and is reported. ``strict=True`` raises on either.

    Parameters
    ----------
    numbers : sequence of int
        Atomic numbers, one per atom.
    positions : array-like, shape (N, 3)
        Cartesian coordinates in **Ångström**.
    charge : float
        Total molecular charge (electrons = Σ Z_valence − charge).
    multiplicity : int
        Spin multiplicity; 1 = singlet, 2 = doublet, …
    reference : {"auto", "rhf", "uhf"}
        SCF reference (see module docstring).
    method : {"pm6", "pm6-d3", "pm6-d3h4", "pm6-d3h4x"}
        Correction variant (see module docstring).

    Returns
    -------
    dict with keys ``energy_hartree``, ``energy_ev``, ``heat_of_formation_kcal``,
    ``electronic_ev``, ``core_ev``, ``charges`` (Mulliken, e),
    ``dipole_debye`` ([x, y, z]), ``homo_ev``, ``lumo_ev``, ``converged``,
    ``unrestricted``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.single_point(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
        strict=bool(strict),
    )


def gradient(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """PM6 energy and analytic nuclear **gradient** dE/dR (Hellmann–Feynman).

    Coordinates in **Ångström**. Returns ``energy_hartree``, ``energy_ev``,
    ``heat_of_formation_kcal``, ``gradient_hartree_per_bohr`` and
    ``gradient_ev_per_angstrom``. (Forces = −gradient; see :func:`forces`.)
    """
    n, p = _as_lists(numbers, positions)
    return _native.gradient(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def forces(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """PM6 energy and **forces** (= −dE/dR).

    Coordinates in **Ångström**. Returns ``energy_hartree``, ``energy_ev``,
    ``heat_of_formation_kcal``, ``forces_hartree_per_bohr`` and
    ``forces_ev_per_angstrom``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.forces(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def optimize(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    max_iter: int = 200,
    gtol: float = 1.0e-3,
    history: int = 8,
    electric_field: Sequence[float] | None = None,
    dc=None,
    scf: dict | None = None,
    stability_every: int = 0,
) -> dict:
    """L-BFGS geometry optimization on the analytic PM6 gradient.

    ``gtol`` is on the largest gradient component in eV/Bohr; ``history`` is the
    L-BFGS memory depth. These were fixed at their defaults before 0.2.6.

    ``dc={...}`` relaxes on the divide-and-conquer energy and its analytic gradient
    instead of the dense ones — which a system large enough to want divide-and-conquer
    is exactly a system one wants to relax. Before 0.2.6 the two could not be combined
    at any level. The **same** L-BFGS runs either way; only the evaluation differs.

    For a **periodic** system use :func:`relax_cell`, which also relaxes the lattice.

    Coordinates in **Ångström**. Returns ``positions_angstrom``,
    ``energy_hartree``, ``energy_ev``, ``heat_of_formation_kcal``,
    ``max_gradient_ev_per_bohr``, ``converged``, ``iterations``, ``engine``.

    ``stability_every=n`` runs an SCF stability analysis every ``n`` energy
    evaluations (``0``, the default, runs none) and adds
    ``stability_curvature_ev``, ``stability_stable``, ``stability_converged`` and
    ``stability_unstable_checks``. It **reports**; it does not repair. Swapping to a
    lower SCF solution part-way through moves the energy surface discontinuously
    under the L-BFGS history and line search, so the repair belongs before the
    optimization — see :func:`stability` with ``follow=True``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.optimize(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        _whole("max_iter", max_iter, 0), float(gtol), _whole("history", history, 1),
        electric_field=_as_field(electric_field),
        dc=dc,
        scf=scf,
        stability_every=_whole("stability_every", stability_every, 0),
    )


def stability(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
    follow: bool = False,
    external: bool = False,
    max_follows: int = 4,
    tolerance: float = 1.0e-6,
    max_iterations: int = 60,
    negative_threshold: float = 1.0e-4,
) -> dict:
    """SCF stability analysis: is the converged solution a minimum, or a saddle?

    Every molecular calculation already leaves saddles by itself and, where the gap is
    small or the shell open, looks for lower states too, so ``stable`` is True here unless
    ``scf={"check_stability": False}`` turned that off. What this adds is the number, and
    the triplet channel.

    This diagonalizes the **orbital Hessian**, the same operator the coupled-perturbed
    solver inverts, and returns its lowest eigenvalue scaled to the energy: the
    curvature ``d2E/dt2`` along the softest real occupied-virtual rotation. Positive
    is a minimum; negative is a saddle.

    ``follow=True`` does something about it: rotate the orbitals along the downhill
    direction, re-converge, and repeat up to ``max_follows`` times. A follow is kept
    only when it lands somewhere **lower**, so this can never return a worse solution
    than the one it started from.

    Three channels of the Seeger-Pople classification are available:

    ===================  ==========================  ===========================
    channel              rotation                    operator
    ===================  ==========================  ===========================
    singlet, real        RHF -> RHF                  ``A + B``, full ``G``
    triplet, real        RHF -> UHF (alpha = -beta)  ``A + B``, exchange only
    UHF internal         UHF -> UHF                  ``A + B``, both spin blocks
    ===================  ==========================  ===========================

    The first and third are what this returns by default, chosen by the reference the
    SCF used. ``external=True`` adds the second (closed-shell input only) as
    ``triplet_curvature_ev`` / ``triplet_stable``, and with ``follow=True`` will
    **switch to an unrestricted reference** when that finds a lower solution.

    A negative triplet curvature is ordinary rather than exceptional -- every stretched
    bond has one, and it is the textbook failure of restricted Hartree-Fock to
    dissociate, not a defect in the solution the SCF found. That is why ``external`` is
    off by default, and why taking the switch is recorded in ``warnings`` and
    ``switched_to_uhf``: an unrestricted energy is not comparable with a restricted one,
    and the spin density is no longer zero. Check ``spin_contamination``.

    The real->complex branch (which needs ``A - B``) is not implemented.

    Coordinates in **Angstrom**. Returns ``curvature_ev``, ``stable``, ``converged``
    (whether the eigenvalue itself converged), ``iterations``, ``follows``,
    ``lowered_ev``, ``switched_to_uhf``, ``warnings``, ``energy_ev``,
    ``heat_of_formation_kcal``, ``charges`` and ``unrestricted``; plus
    ``triplet_curvature_ev`` / ``triplet_stable`` when the external test ran, and
    ``spin_squared`` / ``spin_squared_exact`` / ``spin_contamination`` whenever the
    returned solution is unrestricted.
    """
    n, p = _as_lists(numbers, positions)
    return _native.stability(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
        follow=bool(follow),
        external=bool(external),
        max_follows=_whole("max_follows", max_follows, 0),
        tolerance=float(tolerance),
        max_iterations=_whole("max_iterations", max_iterations, 1),
        negative_threshold=float(negative_threshold),
    )


def optimize_transition_state(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    max_iter: int = 100,
    gtol: float = 1.0e-3,
    follow_mode: int = 0,
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """Transition-state (first-order saddle point) search by P-RFO.

    Partitioned rational-function optimization on the **analytic** Hessian:
    ascends the selected Hessian mode while minimizing along all others.
    Translations/rotations are projected out at every step, so the search
    cannot follow a gradient-contaminated rotational mode.

    The input geometry must already be a reasonable transition-state guess —
    this is a *local* saddle-point search, not a reaction-path finder.
    ``follow_mode`` selects which Hessian mode to maximize along (0 = lowest,
    the usual reaction coordinate).

    Coordinates in **Ångström**. Returns ``positions_angstrom``,
    ``energy_hartree``, ``energy_ev``, ``heat_of_formation_kcal``,
    ``converged``, ``iterations`` and ``n_negative`` (should be ``1`` for a
    genuine transition state — confirm with :func:`frequencies`).
    """
    n, p = _as_lists(numbers, positions)
    return _native.optimize_transition_state(
        n,
        p,
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        _whole("max_iter", max_iter, 0),
        float(gtol),
        _whole("follow_mode", follow_mode, 0),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def frequencies(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """Harmonic vibrational frequencies from the analytic (CPHF) Hessian.

    Overall translations and rotations are **projected out** (Eckart) before
    diagonalization, so they come back as exactly ``0.0`` instead of spurious
    small imaginary modes, and the imaginary count is a reliable saddle-order
    indicator.

    Coordinates in **Ångström**. Returns ``vibrational_frequencies_cm`` (the
    genuine vibrations alone), ``n_imaginary`` (0 = minimum, 1 = transition
    state), ``n_zero_modes`` (6, or 5 if linear), ``is_transition_state``, plus
    the full ``frequencies_cm`` and mass-weighted ``eigenvalues``
    (eV/(Å²·amu)).
    """
    n, p = _as_lists(numbers, positions)
    return _native.frequencies(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def hessian(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    projected: bool = False,
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """Analytic Cartesian Hessian from coupled-perturbed SCF (+ the classical
    D3/H4/X second derivatives for the correction variants).

    ``projected=False`` (default) returns the **raw** Cartesian Hessian:
    translations and rotations are *not* removed, which is what external
    geometry/saddle optimizers expect. ``projected=True`` applies the Eckart
    projection so those six (five, if linear) modes are exactly zero.

    Coordinates in **Ångström**. Returns ``hessian_hartree_per_bohr2`` (a
    ``3N × 3N`` nested list, atomic units), ``ndof`` and ``projected``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.hessian(
        n,
        p,
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        bool(projected),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


# ---------------------------------------------------------------------------
# Periodic and divide-and-conquer
# ---------------------------------------------------------------------------


def _cell_list(cell):
    """Normalise a 3x3 cell to plain nested lists, or pass through ``None``."""
    if cell is None:
        return None
    return [[float(v) for v in row] for row in np.asarray(cell, dtype=float)]


def calculate(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    cell=None,
    pbc=(True, True, True),
    kpts=None,
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    dc=None,
    forces: bool = True,
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
    strict: bool = False,
) -> dict:
    """Energy, forces and (for a periodic cell) stress, through one entry point.

    Which engine runs is decided by the arguments, not by a mode flag:

    =========  =======  ===================================================
    ``cell``   ``dc``   engine
    =========  =======  ===================================================
    ``None``   ``None``  ordinary molecular SCF
    ``None``   set       linear-scaling divide-and-conquer
    set        ``None``  k-point sampled periodic SCF (``[1,1,1]`` is Gamma)
    set        set       real-space divide-and-conquer, no zone sampling
    =========  =======  ===================================================

    Coordinates and ``cell`` in **Angstrom**; ``charge`` is the molecular charge
    for a molecule and the **net charge per cell** for a periodic system.

    ``heat_of_formation_kcal`` is ``None`` for a periodic system: the heat of
    formation is referenced to isolated atoms and has no per-cell meaning.
    """
    n, p = _as_lists(numbers, positions)
    if cell is None and (kpts is not None or smearing is not None or charged_cell != "background"):
        raise ValueError("kpts, smearing and charged_cell are for a crystal: give a cell")
    return _native.calculate(
        n,
        p,
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        _cell_list(cell),
        tuple(_flags("pbc", pbc, 3)),
        None if kpts is None else _mesh("kpts", kpts),
        smearing,
        float(smearing_width_ev),
        str(charged_cell),
        bool(allow_undersampled_cell),
        dc,
        bool(forces),
        electric_field=_as_field(electric_field),
        scf=scf,
        strict=bool(strict),
    )


def stress(
    numbers: Sequence[int],
    positions,
    cell,
    pbc=(True, True, True),
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    kpts=None,
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    dc=None,
    scf: dict | None = None,
) -> dict:
    """Analytic stress of a periodic system.

    Returns ``stress_voigt_ev_per_angstrom3`` in ASE's order
    (``xx, yy, zz, yz, xz, xy``) alongside the full tensor in eV/Bohr^3.
    """
    n, p = _as_lists(numbers, positions)
    return _native.stress(
        n,
        p,
        _cell_list(cell),
        tuple(_flags("pbc", pbc, 3)),
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        None if kpts is None else _mesh("kpts", kpts),
        smearing,
        float(smearing_width_ev),
        str(charged_cell),
        bool(allow_undersampled_cell),
        dc,
        scf=scf,
    )


def relax_cell(
    numbers: Sequence[int],
    positions,
    cell,
    pbc=(True, True, True),
    relax: str = "ions",
    cell_mask=None,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    kpts=None,
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    max_iter: int = 200,
    fmax: float = 1.0e-3,
    smax: float = 1.0e-5,
    scf: dict | None = None,
) -> dict:
    """Relax a periodic system: ions, lattice, or both.

    ``relax`` is ``"ions"`` (default; the lattice is held fixed), ``"cell"`` or
    ``"all"``. ``cell_mask`` is six booleans in ASE's Voigt order
    (``xx, yy, zz, yz, xz, xy``) selecting which strain components may move --
    ``[0, 0, 1, 0, 0, 0]`` relaxes the c axis alone. A non-periodic axis is masked
    off whatever the caller asks for.

    Ions move in **fractional** coordinates, so relaxing the lattice carries them
    with it. Convergence is on the largest force, ``fmax`` in **eV/Bohr**, **and**, when
    the lattice moves, on the largest stress component, ``smax`` in **eV/Bohr^3**. The
    result has both in eV and Angstrom.

    Returns ``positions_angstrom``, ``cell_angstrom``, ``energy_ev``,
    ``max_force_ev_per_angstrom``, ``max_stress_ev_per_angstrom3``,
    ``stress_voigt_ev_per_angstrom3``, ``converged``, ``iterations``, and
    ``cutoff_shell_crossed``.

    That last one is not decoration. The integral sum runs to a fixed radius, so the
    energy steps when a shell of images crosses it (0.517 eV on cubic SrTiO3), and by
    some meV when a single pair of atoms does. The pairs in range are therefore held
    fixed while the geometry relaxes. ``cutoff_shell_crossed`` says that a shell crossed
    during this run, or that the pairs of the relaxed geometry are others: forces
    calculated there afresh can then exceed ``fmax`` by some 0.01 eV/A.
    ``kpts_needed`` is ``None``, or the mesh that the relaxed cell would need.

    ASE's ``FrechetCellFilter`` remains a perfectly good alternative and is what
    the README's polyethylene example uses; this exists so the analytic stress the
    crate already computes can be used without one.
    """
    n, p = _as_lists(numbers, positions)
    if cell_mask is not None and str(relax) == "ions":
        raise ValueError("cell_mask says which strains may relax, and relax='ions' keeps the cell")
    return _native.relax_cell(
        n,
        p,
        _cell_list(cell),
        tuple(_flags("pbc", pbc, 3)),
        str(relax),
        None if cell_mask is None else _flags("cell_mask", cell_mask, 6),
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        None if kpts is None else _mesh("kpts", kpts),
        smearing,
        float(smearing_width_ev),
        str(charged_cell),
        bool(allow_undersampled_cell),
        _whole("max_iter", max_iter, 0),
        float(fmax),
        float(smax),
        scf=scf,
    )


def phonons(
    numbers: Sequence[int],
    positions,
    cell,
    pbc=(True, True, True),
    supercell=(2, 2, 2),
    qpoints=None,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    kpts=None,
    displacement_bohr: float = 0.01,
    temperature_k: float = 298.15,
    allow_undersampled_cell: bool = False,
    eigenvectors: bool = False,
    scf: dict | None = None,
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
) -> dict:
    """Phonon frequencies (cm^-1) at each requested ``q``, plus thermodynamics.

    One set of real-space force constants gives every ``q``, so ``qpoints`` costs
    almost nothing beyond the first. ``decay_ratio`` in the result says how far
    the force constants have decayed at the supercell boundary; the interpolation
    between commensurate ``q`` is trustworthy only when it is small. It is ``None`` for a
    1x1x1 supercell, which has no boundary to judge by.

    ``charge`` and ``multiplicity`` are those of one cell. Without ``kpts`` the supercell is
    sampled at Gamma alone; a ``smearing`` applies either way.

    ``eigenvectors=True`` adds ``eigenvectors_real`` and ``eigenvectors_imag`` —
    the mass-weighted polarization vectors, one **column** per mode, indexed
    ``[q][row][mode]``, the same convention :func:`phonons_dfpt` uses. Off by
    default because they are ``3N x 3N`` per ``q``; before 0.2.6 this route could
    not return them at all.
    """
    n, p = _as_lists(numbers, positions)
    return _native.phonons(
        n,
        p,
        _cell_list(cell),
        tuple(_flags("pbc", pbc, 3)),
        tuple(_mesh("supercell", supercell)),
        None if qpoints is None else [[float(v) for v in q] for q in qpoints],
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        None if kpts is None else _mesh("kpts", kpts),
        _positive("displacement_bohr", displacement_bohr),
        _positive("temperature_k", temperature_k, zero=True),
        bool(allow_undersampled_cell),
        bool(eigenvectors),
        scf=scf,
        smearing=smearing,
        smearing_width_ev=float(smearing_width_ev),
        charged_cell=str(charged_cell),
    )


def band_structure(
    numbers: Sequence[int],
    positions,
    cell,
    path,
    pbc=(True, True, True),
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    kpts=None,
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    scf: dict | None = None,
) -> dict:
    """Electronic bands (eV) along a path of fractional k points.

    The path takes no part in the self-consistency: the density is converged on
    ``kpts`` and the path is then a set of non-self-consistent diagonalisations
    of that fixed Hamiltonian, which is what a band structure is.
    """
    n, p = _as_lists(numbers, positions)
    return _native.band_structure(
        n,
        p,
        _cell_list(cell),
        [[float(v) for v in q] for q in path],
        tuple(_flags("pbc", pbc, 3)),
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        None if kpts is None else _mesh("kpts", kpts),
        smearing,
        float(smearing_width_ev),
        str(charged_cell),
        bool(allow_undersampled_cell),
        scf=scf,
    )


def phonons_dfpt(
    numbers: Sequence[int],
    positions,
    cell,
    qpoints,
    pbc=(True, True, True),
    kpts=None,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    max_iterations: int = 250,
    tolerance: float = 1.0e-10,
    mixing: float = 0.5,
    long_range: str = "auto",
    eigenvectors: bool = False,
    scf: dict | None = None,
) -> dict:
    """Phonons at arbitrary ``q`` by perturbation theory.

    The supercell route in :func:`phonons` reaches every ``q`` from one set of
    force constants, but is exact only at the ``q`` commensurate with the
    supercell and interpolates between them. This computes ``D(q)`` at each
    requested ``q`` directly from the primitive cell, at a cost that does not
    depend on ``q``.

    ``qpoints`` is a sequence of fractional reciprocal coordinates. Returns a
    dict with ``modes`` (one entry per ``q``, each carrying ``q``,
    ``frequencies_cm``, ``iterations``, ``converged`` and the sparsity counters
    ``bare_nonzeros``/``bare_dense_elements``), plus ``converged`` and
    ``residual`` for the set.

    ``long_range`` selects how the long-range monopole (Ewald) term enters:
    ``"auto"`` includes it wherever there is a lattice to sum over, ``"require"``
    makes a cell with no periodic direction an error rather than a quiet
    difference, and ``"off"`` leaves it out. ``"off"`` exists so the term's size
    can be *measured* — the difference between ``"auto"`` and ``"off"`` is
    exactly what the long-range physics contributes.

    ``eigenvectors=True`` additionally returns ``eigenvectors_real`` and
    ``eigenvectors_imag`` per ``q``, the mass-weighted polarization vectors with
    one **column** per mode. They are complex because ``D(q)`` is Hermitian away
    from the zone centre: a travelling wave carries a phase between atoms, and
    the real part alone is a standing wave.

    RHF and UHF: the response is spin-resolved, and the two channels are solved
    together because they are coupled — Coulomb sees the sum of both response
    densities while exchange sees only its own spin.

    The long-range monopole term — the one that produces LO-TO splitting in 3-D —
    has a kernel per dimensionality: 3-D Ewald, the Parry bracket for a slab, and
    a direct sum for a wire. Only 3-D opens at the zone centre; the slab kernel
    closes linearly in ``|q|`` and the wire's as ``q**2 log(1/q)``, which is
    physics rather than an omission. If the kernel cannot be formed at all for a
    cell that is an error, not a silent drop.
    """
    numbers, positions = _as_lists(numbers, positions)
    return _native.phonons_dfpt(
        numbers,
        positions,
        [list(row) for row in cell],
        [list(q) for q in qpoints],
        pbc=tuple(_flags("pbc", pbc, 3)),
        kpts=None if kpts is None else _mesh("kpts", kpts),
        charge=float(charge),
        multiplicity=_whole("multiplicity", multiplicity, 1),
        reference=reference,
        method=method,
        smearing=smearing,
        smearing_width_ev=float(smearing_width_ev),
        charged_cell=charged_cell,
        allow_undersampled_cell=bool(allow_undersampled_cell),
        max_iterations=_whole("max_iterations", max_iterations, 1),
        tolerance=float(tolerance),
        mixing=float(mixing),
        long_range=str(long_range),
        eigenvectors=bool(eigenvectors),
        scf=scf,
    )


def response_properties(
    numbers: Sequence[int],
    positions,
    cell,
    pbc=(True, True, True),
    kpts=None,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    properties: Sequence[str] | None = None,
    origin_sensitivity: bool = False,
    scf: dict | None = None,
) -> dict:
    """Born effective charges, polarizability and the dielectric tensor of a cell.

    ``properties`` selects what to compute — any of ``"born"``,
    ``"polarizability"``, ``"dielectric"`` — and defaults to
    ``["born", "dielectric"]``. Each costs its own set of coupled-perturbed
    solves, so asking for all three when you wanted one is a threefold bill.

    Returns a dict carrying, for the properties requested:

    ``born_charges``
        One ``3x3`` tensor per atom, in electrons, indexed ``[atom][alpha][beta]``
        for ``Z*_{a,alpha beta} = d(mu_alpha)/d(u_a,beta)``. **Not** symmetric in
        general, and not the Mulliken charge — the difference is the charge that
        flows when the atom moves, which is the whole content of the quantity.
    ``born_charge_sum_rule_e``
        ``max|sum_a Z*_a - delta_ab Q_total|``. Zero for an exact response;
        reported rather than imposed, because it is the cheapest available check
        on how well the response was solved and subtracting it away would destroy
        that.
    ``polarizability_bohr3``
        The clamped-ion polarizability ``alpha_{alpha beta} = d(mu_alpha)/dF_beta``
        in Bohr**3 — the electronic response with the nuclei held fixed.
    ``polarizability_asymmetry_bohr3``
        ``max|alpha_ab - alpha_ba|`` before symmetrisation. A Maxwell relation
        makes it exactly zero, and the two halves come from different solves, so
        this measures their agreement.
    ``dielectric_tensor``
        ``eps_inf = 1 + 4 pi alpha / Omega``. **3-D cells only**: for a slab or a
        chain the depolarizing field depends on direction and no single tensor
        describes it, so this raises rather than returning a number that is right
        along one axis. Ask for ``"polarizability"`` there instead, which is well
        defined in any dimensionality.
    ``origin_sensitivity``
        Only with ``origin_sensitivity=True``. How much ``alpha`` moves when the
        home cell is re-wrapped with its origin at the middle of each periodic
        axis, relative to ``alpha``'s own magnitude.

    That last one is next to zero: which image of an atom is given does not matter, so
    what is left measures how well the response converged.
    """
    numbers, positions = _as_lists(numbers, positions)
    return _native.response_properties(
        numbers,
        positions,
        [list(row) for row in cell],
        pbc=tuple(_flags("pbc", pbc, 3)),
        kpts=None if kpts is None else _mesh("kpts", kpts),
        charge=float(charge),
        multiplicity=_whole("multiplicity", multiplicity, 1),
        reference=reference,
        method=method,
        smearing=smearing,
        smearing_width_ev=float(smearing_width_ev),
        charged_cell=charged_cell,
        allow_undersampled_cell=bool(allow_undersampled_cell),
        properties=None if properties is None else [str(p) for p in properties],
        origin_sensitivity=bool(origin_sensitivity),
        scf=scf,
    )


def orbitals(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """Converged molecular orbitals: energies, coefficients and occupations.

    Coordinates in **Ångström**. Keys: ``mo_energies_ev``, ``mo_energies_hartree``,
    ``mo_coefficients`` (``[ao][mo]``), ``n_occupied``, ``homo_ev``, ``lumo_ev``,
    ``homo_lumo_gap_ev``, ``unrestricted``, ``converged``. For an open shell the beta
    channel appears under the same names with a ``beta_`` prefix, and ``homo_ev`` /
    ``lumo_ev`` are the frontier orbitals over **both** spins.

    The coefficients are in NDDO's orthonormal minimal basis; see :func:`molden`.
    """
    n, p = _as_lists(numbers, positions)
    return _native.orbitals(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def molden(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    vibrations: bool = False,
    step: float = 1.0e-3,
    basis: str = "gto",
    primitives: int = 6,
    raw_coefficients: bool = False,
    scf: dict | None = None,
) -> str:
    """The wavefunction as a molden-format string.

    Writes ``[Atoms] Angs``, a basis block, and ``[MO]``. ``vibrations=True`` appends
    ``[FREQ]``, ``[FR-COORD]`` and ``[FR-NORM-COORD]``, which costs an analytic Hessian
    and is therefore opt-in.

    ``basis`` selects the block:

    * ``"gto"`` (default) writes ``[GTO]``: an STO-``primitives``G expansion of PM6's own
      Slater functions, computed rather than taken from a table. This is what other
      viewers read -- Jmol, Avogadro and VMD ignore ``[STO]`` and show the geometry with
      no orbitals -- and it is the only one that can represent a d shell, which is
      written with ``[5D]`` in Molden's ordering.
    * ``"sto"`` writes ``[STO]``: the exact Slater primitives. **Raises for a d-block
      element**, because a ``[STO]`` line is a single Cartesian monomial and two of the
      five real d functions are sums of monomials. Kept for a reader that wants the
      exact primitives.

    NDDO assumes an orthonormal AO basis, so its converged coefficients are not in the
    basis the file lists; the two differ by ``S^-1/2``. That transformation is applied by
    default, so ``C^T S C = I`` for the functions actually declared. ``raw_coefficients=True``
    writes NDDO's own instead, which is what releases before 0.2.6 did.
    """
    n, p = _as_lists(numbers, positions)
    return _native.molden(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        vibrations=bool(vibrations),
        step=float(step),
        basis=str(basis),
        primitives=_whole("primitives", primitives, 1),
        raw_coefficients=bool(raw_coefficients),
        scf=scf,
    )


def dipole_derivatives(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """The atomic polar tensor ``d(mu)/dR``, uncontracted.

    Keys: ``dipole_derivatives_e`` (``3N x 3``, units of ``e``, row ``3a+beta``),
    ``charges``, ``charge_sum_rule_residual_e``.

    Computed by the interchange theorem — three coupled-perturbed solves in the field
    rather than ``3N`` over the nuclei — so the cost does not grow with system size the
    way a Hessian does.

    Closed **and** open shell; the unrestricted case solves the coupled alpha/beta
    response. It is s/p only, and raises rather
    than returning a restricted answer for an unrestricted d-block system.
    """
    n, p = _as_lists(numbers, positions)
    return _native.dipole_derivatives(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def ir_spectrum(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    step: float = 1.0e-3,
    scf: dict | None = None,
) -> dict:
    """Infrared spectrum, in both forms.

    Keys: ``vibrational_frequencies_cm`` and ``vibrational_intensities_km_per_mol``
    (the genuine vibrations, translations/rotations dropped); ``frequencies_cm``,
    ``intensities_km_per_mol``, ``transition_dipoles`` and ``mode_vectors`` over all
    ``3N`` modes; ``dipole_derivatives_e`` for the dense raw tensor; ``n_zero_modes``.

    ``mode_vectors`` are Cartesian displacements ``L = M^-1/2 v`` normalized so that
    ``sum_i m_i |L_i|^2 = 1``, which is the convention in which
    ``d(mu)/dQ = APT^T . L`` needs no further mass factor.

    **Expensive**: an analytic Hessian plus three field solves. Never computed as part
    of an energy or force evaluation.
    """
    n, p = _as_lists(numbers, positions)
    return _native.ir_spectrum(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        step=float(step),
        scf=scf,
    )


def orbital_response(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    electric_field: Sequence[float] | None = None,
    scf: dict | None = None,
) -> dict:
    """First-order orbital response ``U^b``, one matrix per nuclear coordinate.

    Keys: ``u`` (``3N`` matrices of shape ``n_virtual x n_occupied``), ``n_occupied``,
    ``n_virtual``, ``mo_energies_ev`` and ``mo_coefficients`` (AOs in rows, one orbital per
    column): the orbitals ``u`` refers to. Their signs, and their mixture within a degenerate
    level, are those of this run and need not be those of :func:`orbitals`.

    **Expensive in memory, not time.** The analytic Hessian deliberately streams these
    in chunks so the full ``O(3N . n_occ . n_vir)`` set is never resident; asking for all
    of them undoes that. The size is checked against the Hessian memory budget and
    refused up front rather than discovered by an allocation failure. Closed shell only.
    """
    n, p = _as_lists(numbers, positions)
    return _native.orbital_response(
        n, p, float(charge), _whole("multiplicity", multiplicity, 1), str(reference), str(method),
        electric_field=_as_field(electric_field),
        scf=scf,
    )


def periodic_hessian(
    numbers: Sequence[int],
    positions,
    cell,
    pbc=(True, True, True),
    kpts: Sequence[int] | None = None,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    smearing: str | None = None,
    smearing_width_ev: float = 0.01,
    charged_cell: str = "background",
    allow_undersampled_cell: bool = False,
    scf: dict | None = None,
) -> dict:
    """Analytic Hessian of a periodic cell at ``q = 0``.

    Keys: ``hessian_ev_per_bohr2``, ``hessian_hartree_per_bohr2`` (both ``3N x 3N``),
    ``ndof``, ``energy_ev``, ``converged``.

    This is the second derivative **per cell** at zero wavevector, not a phonon
    dispersion: for that use :func:`phonons` or :func:`phonons_dfpt`. Closed or open shell.
    """
    n, p = _as_lists(numbers, positions)
    return _native.periodic_hessian(
        n,
        p,
        _cell_list(cell),
        tuple(_flags("pbc", pbc, 3)),
        None if kpts is None else _mesh("kpts", kpts),
        float(charge),
        _whole("multiplicity", multiplicity, 1),
        str(reference),
        str(method),
        smearing,
        float(smearing_width_ev),
        str(charged_cell),
        bool(allow_undersampled_cell),
        scf=scf,
    )
