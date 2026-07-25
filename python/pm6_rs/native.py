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
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _native


def _as_lists(numbers, positions):
    numbers = [int(z) for z in np.asarray(numbers).reshape(-1)]
    positions = np.asarray(positions, dtype=float).reshape(len(numbers), 3).tolist()
    return numbers, positions


def single_point(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
) -> dict:
    """PM6 single-point energy and properties.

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
        n, p, float(charge), int(multiplicity), str(reference), str(method)
    )


def gradient(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
) -> dict:
    """PM6 energy and analytic nuclear **gradient** dE/dR (Hellmann–Feynman).

    Coordinates in **Ångström**. Returns ``energy_hartree``, ``energy_ev``,
    ``heat_of_formation_kcal``, ``gradient_hartree_per_bohr`` and
    ``gradient_ev_per_angstrom``. (Forces = −gradient; see :func:`forces`.)
    """
    n, p = _as_lists(numbers, positions)
    return _native.gradient(
        n, p, float(charge), int(multiplicity), str(reference), str(method)
    )


def forces(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
) -> dict:
    """PM6 energy and **forces** (= −dE/dR).

    Coordinates in **Ångström**. Returns ``energy_hartree``, ``energy_ev``,
    ``heat_of_formation_kcal``, ``forces_hartree_per_bohr`` and
    ``forces_ev_per_angstrom``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.forces(
        n, p, float(charge), int(multiplicity), str(reference), str(method)
    )


def optimize(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
) -> dict:
    """L-BFGS geometry optimization on the analytic PM6 gradient.

    Coordinates in **Ångström**. Returns ``positions_angstrom``,
    ``energy_hartree``, ``heat_of_formation_kcal``, ``converged``, ``iterations``.
    """
    n, p = _as_lists(numbers, positions)
    return _native.optimize(
        n, p, float(charge), int(multiplicity), str(reference), str(method)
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
        int(multiplicity),
        str(reference),
        str(method),
        int(max_iter),
        float(gtol),
        int(follow_mode),
    )


def frequencies(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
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
        n, p, float(charge), int(multiplicity), str(reference), str(method)
    )


def hessian(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = "pm6",
    projected: bool = False,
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
        int(multiplicity),
        str(reference),
        str(method),
        bool(projected),
    )
