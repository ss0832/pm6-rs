# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE calculator for PM6.

Uses ASE's convention throughout: energies in **eV**, forces in **eV/Å**,
positions in **Å**, and the Hessian in **eV/Å²**. Internally it calls the
native (atomic-unit) API and converts at this boundary. PM6 is natively an eV
method, so energies and forces pass through without a Hartree round-trip.

``charge``, ``multiplicity``, ``reference`` and ``method`` are set at construction
and used for every property evaluation.

- ``reference`` selects the SCF reference: ``"auto"`` (default; RHF closed shell,
  UHF open shell), ``"rhf"`` (force restricted) or ``"uhf"`` (force unrestricted).
- ``method`` selects the correction variant: ``"pm6"`` (default), ``"pm6-d3"``,
  ``"pm6-d3h4"`` or ``"pm6-d3h4x"``.

Energy, forces, charges and dipole are computed eagerly in :meth:`calculate` and
served through ASE's standard accessors (:meth:`get_potential_energy`,
:meth:`get_forces`, …). The Hessian and vibrational frequencies are **not**
standard ASE properties and are computed lazily, on demand, via
:meth:`get_hessian` / :meth:`get_frequencies` (they are never part of a
``calculate`` cycle).
"""

from __future__ import annotations

import numpy as np

try:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Bohr, Hartree
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The PM6 ASE calculator requires ASE. Install with `pip install pm6-rs-python[ase]`."
    ) from exc

from . import native

# Debye → e·Å (ASE dipole unit).
_DEBYE_TO_E_ANGSTROM = 0.2081943


class PM6(Calculator):
    """PM6 semiempirical calculator (ASE units: eV, eV/Å, Å, eV/Å²).

    Parameters
    ----------
    charge : int
        Total (formal) molecular charge.
    multiplicity : int
        Spin multiplicity (2S+1); 1 = singlet, 2 = doublet, …
    reference : {"auto", "rhf", "uhf"}
        Restricted/unrestricted SCF reference (default "auto").
    method : {"pm6", "pm6-d3", "pm6-d3h4", "pm6-d3h4x"}
        PM6 correction variant (default "pm6").

    ``results`` is populated with ``energy`` (eV), ``forces`` (eV/Å),
    ``charges`` (Mulliken, e), ``dipole`` (e·Å) and ``heat_of_formation_kcal``
    (kcal/mol) — each declared in :attr:`implemented_properties` so it is reachable
    through ASE's ``get_property`` / ``get_charges`` / ``get_dipole_moment`` API.
    """

    # Every entry here is populated by `calculate`, so `get_property(name)` works for each.
    # `hessian` (eV/Å²) is declared so it is reachable through the standard ASE property API,
    # but it is computed **lazily** — only when a caller actually requests it (via
    # `get_hessian`/`get_property("hessian")`); a plain energy/forces cycle never builds it.
    implemented_properties = [
        "energy",
        "forces",
        "charges",
        "dipole",
        "heat_of_formation_kcal",
        "hessian",
    ]

    def __init__(
        self,
        charge: int = 0,
        multiplicity: int = 1,
        reference: str = "auto",
        method: str = "pm6",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.charge = int(charge)
        self.multiplicity = int(multiplicity)
        self.reference = str(reference)
        self.method = str(method)

    def _args(self, atoms):
        return (
            atoms.get_atomic_numbers(),
            atoms.get_positions(),  # Å
            self.charge,
            self.multiplicity,
            self.reference,
            self.method,
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)

        if "forces" in properties:
            f = native.forces(*self._args(self.atoms))
            energy_ev = f["energy_ev"]
            self.results["forces"] = np.asarray(f["forces_ev_per_angstrom"], dtype=float)
        else:
            energy_ev = None

        sp = native.single_point(*self._args(self.atoms))
        if energy_ev is None:
            energy_ev = sp["energy_ev"]

        self.results["energy"] = energy_ev
        self.results["charges"] = np.asarray(sp["charges"], dtype=float)
        self.results["dipole"] = np.asarray(sp["dipole_debye"], dtype=float) * _DEBYE_TO_E_ANGSTROM
        self.results["heat_of_formation_kcal"] = sp["heat_of_formation_kcal"]

        # Lazy: the Hessian is only built when explicitly requested (never during a plain
        # energy/forces cycle), then cached in `results` like any other ASE property.
        if "hessian" in properties:
            h = native.hessian(*self._args(self.atoms))
            hess = np.asarray(h["hessian_hartree_per_bohr2"], dtype=float)
            self.results["hessian"] = hess * (Hartree / Bohr**2)  # Hartree/Bohr² → eV/Å²

    # ---- standard ASE property accessors ----

    def get_forces(self, atoms=None):
        """Cartesian forces in **eV/Å** (ASE-standard accessor).

        Delegates to ASE's cached property mechanism (:meth:`get_property`), so a
        calculation is triggered only when the geometry or parameters change.
        """
        return self.get_property("forces", atoms)

    def get_hessian(self, atoms=None):
        """**Raw** analytic Cartesian Hessian in **eV/Å²** (shape ``(3N, 3N)``).

        Overall translations and rotations are **not** projected out — this is the true
        Cartesian second-derivative matrix, which is what external optimizers (e.g. Sella,
        or a dimer/eigenvector-following method) expect to receive. For a Hessian whose
        translation/rotation modes are exactly zero use :meth:`get_projected_hessian`; for
        physical frequencies and a trustworthy imaginary-mode count use
        :meth:`get_frequencies` / :meth:`get_vibrations`, which project internally.

        A declared but **lazy** ASE property: computed on demand via :meth:`get_property`
        (and cached) — the coupled-perturbed SCF Hessian plus the classical D3/H4/X second
        derivatives for the correction variants. Never built during an energy/forces cycle.
        """
        return self.get_property("hessian", atoms)

    # ---- lazy accessors for properties outside the standard ASE property set ----

    def get_projected_hessian(self, atoms=None):
        """Cartesian Hessian in **eV/Å²** with translations/rotations projected out (Eckart).

        Same vibrational content as :meth:`get_hessian`, but the six (five, if linear)
        translation/rotation modes are exactly zero instead of carrying small
        gradient-proportional eigenvalues.
        """
        atoms = atoms if atoms is not None else self.atoms
        h = native.hessian(*self._args(atoms), projected=True)
        hess = np.asarray(h["hessian_hartree_per_bohr2"], dtype=float)
        return hess * (Hartree / Bohr**2)

    def get_frequencies(self, atoms=None):
        """Genuine harmonic vibrational frequencies in cm⁻¹ (`3N−6`, or `3N−5` if linear).

        Translations and rotations are projected out (Eckart), so they are excluded rather
        than appearing as spurious small imaginary modes. Use :meth:`get_vibrations` for the
        full analysis including the imaginary-mode count.
        """
        atoms = atoms if atoms is not None else self.atoms
        vib = native.frequencies(*self._args(atoms))
        return np.asarray(vib["vibrational_frequencies_cm"], dtype=float)

    def get_vibrations(self, atoms=None):
        """Full projected vibrational analysis as a dict.

        Keys: ``vibrational_frequencies_cm``, ``n_imaginary`` (0 = minimum, 1 = transition
        state), ``n_zero_modes``, ``is_transition_state``, ``frequencies_cm``,
        ``eigenvalues``.
        """
        atoms = atoms if atoms is not None else self.atoms
        return native.frequencies(*self._args(atoms))

    def optimize_transition_state(self, atoms=None, max_iter=100, gtol=1.0e-3, follow_mode=0):
        """Locate a transition state with P-RFO on the analytic Hessian.

        Updates ``atoms`` in place with the located geometry and returns the result dict
        (``converged``, ``iterations``, ``n_negative``, energies). ``n_negative == 1``
        indicates a genuine first-order saddle point; confirm with :meth:`get_vibrations`.
        The starting geometry must already be a reasonable transition-state guess.
        """
        atoms = atoms if atoms is not None else self.atoms
        res = native.optimize_transition_state(
            *self._args(atoms),
            max_iter=max_iter,
            gtol=gtol,
            follow_mode=follow_mode,
        )
        atoms.set_positions(np.asarray(res["positions_angstrom"], dtype=float))
        self.reset()
        return res


__all__ = ["PM6"]
