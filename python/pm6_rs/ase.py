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

import copy
import warnings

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


def _whole(value):
    """An integer setting; ``int`` alone would turn a charge of 0.5 into 0 without a word."""
    if float(value) != int(value):
        raise ValueError(f"expected a whole number, got {value!r}")
    return int(value)


def _one_of(name, value, *known):
    """``value`` if the native layer knows it; for a molecule nothing else would look at it."""
    if str(value).lower().replace("_", "-") not in known:
        raise ValueError(f"{name} must be one of {', '.join(known[:3])}, got {value!r}")
    return value


class PM6(Calculator):
    """PM6 semiempirical calculator (ASE units: eV, eV/Å, Å, eV/Å²).

    What the checks of the last calculation noticed is in ``sanity``, and a new finding is also a
    Python warning.

    Parameters
    ----------
    charge : int
        Total (formal) molecular charge.
    multiplicity : int
        Spin multiplicity (2S+1); 1 = singlet, 2 = doublet, …

        Both come from here alone. The initial charges and magnetic moments that ASE keeps on
        the atoms are not read.
    reference : {"auto", "rhf", "uhf"}
        Restricted/unrestricted SCF reference (default "auto").
    method : {"pm6", "pm6-d3", "pm6-d3h4", "pm6-d3h4x"}
        PM6 correction variant (default "pm6").
    mm_correction : bool
        Add MOPAC's molecular-mechanics correction to the rotation about ``CO-NH`` bonds
        (default ``False``, which is MOPAC with the keyword ``NOMM``). The same as
        ``scf={"mm_correction": True}``.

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
        "free_energy",
        "forces",
        "stress",
        "charges",
        "dipole",
        "heat_of_formation_kcal",
        "hessian",
    ]

    # A settings change must invalidate `results`, not just the derived cache. ASE's own
    # `check_state` compares the `Atoms` and nothing else, so without this a
    # `calc.set(method=...)` would be recorded and then ignored.
    discard_results_on_any_change = True

    # Every setting this calculator owns, with the normalisation it gets on the way in.
    # `__init__` and `set` both go through this table, so `PM6(kpts=(2,2,2))` and
    # `calc.set(kpts=(2,2,2))` store the same thing and cannot drift apart.
    _SETTINGS = {
        "charge": _whole,
        "multiplicity": _whole,
        "reference": str,
        "method": str,
        # MOPAC's correction to the rotation about CO-NH bonds. Off, as with its keyword NOMM.
        "mm_correction": bool,
        "kpts": lambda v: None if v is None else native._mesh("kpts", v),
        "smearing": lambda v: None if v is None else _one_of(
            "smearing", v, "none", "fermi-dirac", "gaussian", "", "sharp", "fermi", "fd", "gauss"),
        "smearing_width_ev": float,
        "charged_cell": lambda v: _one_of("charged_cell", v, "background", "makov-payne", "none", "", "makovpayne", "forbid"),
        # Proceed even when the k-mesh is Gamma-only on a cell whose nearest image lies
        # inside the integral cutoff. Off by default: such a cell does not give a slightly
        # worse answer but a different one — measured at -3777.7 eV against a converged
        # -485.2 eV — and the failure used to be masked by the SCF not converging at all.
        "allow_undersampled_cell": bool,
        # `None` means no divide-and-conquer; an **empty dict** means DC with its defaults,
        # which is what `parse_dc` and the CLI's bare `--dc` both mean by it. A falsy test
        # here would collapse the second onto the first and silently turn DC off.
        "dc": lambda v: None if v is None else dict(v),
        # Uniform external field [Fx, Fy, Fz] in V/Å, or None. ASE speaks eV/Å throughout and
        # V/Å is the matching field unit, so no conversion happens at this boundary.
        "electric_field": lambda v: None if v is None else [float(x) for x in v],
        # SCF controls: `max_scf`, `e_tol`, `p_tol`, `use_diis`, `level_shift_ev`, `damping`,
        # `check_stability`, `hessian_memory_mb`, `hessian_cutoff`, `h4_smoothing`. The native layer refuses
        # unknown keys and names the valid ones, so they are not re-listed here.
        #
        # Reachable from the calculator because `h4_smoothing="c2"` is the setting the docs
        # say you need for "optimization, MD, Hessians or phonons" with `pm6-d3h4` — and this
        # is the calculator that exists to do MD. It had no way to ask for it.
        "scf": lambda v: None if v is None else dict(v),
        # Escalate every physical-validity *suspicion* to an error. Violations already raise.
        "strict": bool,
    }

    def __init__(
        self,
        charge: int = 0,
        multiplicity: int = 1,
        reference: str = "auto",
        method: str = "pm6",
        kpts=None,
        smearing: str | None = None,
        smearing_width_ev: float = 0.01,
        charged_cell: str = "background",
        allow_undersampled_cell: bool = False,
        dc=None,
        electric_field=None,
        scf=None,
        strict: bool = False,
        mm_correction: bool = False,
        **kwargs,
    ):
        # Derived products, keyed by (name, arguments, system fingerprint). See `_cached`.
        self._derived_key = None
        self._derived: dict = {}
        # The settings the last completed `calculate` ran under. See `check_state`.
        self._state_key = None
        self.sanity: list = []
        super().__init__(**kwargs)
        self.set(
            charge=charge,
            multiplicity=multiplicity,
            reference=reference,
            method=method,
            kpts=kpts,
            smearing=smearing,
            smearing_width_ev=smearing_width_ev,
            charged_cell=charged_cell,
            allow_undersampled_cell=allow_undersampled_cell,
            dc=dc,
            electric_field=electric_field,
            scf=scf,
            strict=strict,
            mm_correction=mm_correction,
        )

    def set(self, **kwargs):
        """Normalise and record settings, mirroring them onto attributes.

        ASE's `set` writes only to `self.parameters`, so a calculator that reads its
        settings from attributes ignores it. Both are kept, and both are the same object's
        worth of state: `parameters` so `todict`/`set` behave as ASE promises, attributes
        because that is how the rest of this class reads them.

        Unknown keys are refused rather than absorbed. ASE's base class accepts arbitrary
        kwargs, which turns `PM6(mehtod="pm6-d3")` into a silently ignored typo — the same
        failure the Rust side refuses on purpose in `apply_scf_options` and `parse_dc`.
        """
        unknown = sorted(set(kwargs) - set(self._SETTINGS))
        if unknown:
            raise TypeError(
                f"unknown PM6 calculator setting(s): {', '.join(unknown)}. "
                f"Valid settings are: {', '.join(sorted(self._SETTINGS))}."
            )
        normalised = {key: self._SETTINGS[key](value) for key, value in kwargs.items()}
        changed = super().set(**normalised)
        for key, value in normalised.items():
            setattr(self, key, value)
        return changed

    def _scf(self):
        """The ``scf`` dict that the native layer gets, with ``mm_correction`` in it."""
        if not self.mm_correction:
            return self.scf
        scf = self.scf or {}
        if not scf.get("mm_correction", True):
            raise ValueError(
                "mm_correction=True and scf={'mm_correction': False} contradict each other"
            )
        return {**scf, "mm_correction": True}

    def get_property(self, name, atoms=None, allow_calculation=True):
        """ASE's, with a usable message when there are no atoms."""
        return super().get_property(name, self._resolve(atoms), allow_calculation)

    @staticmethod
    def _standard_masses(atoms, what):
        """Refuse masses that were set on the atoms: vibrations use those of the elements."""
        from ase.data import atomic_masses

        if atoms.has("masses") and not np.allclose(
            atoms.get_masses(), atomic_masses[atoms.numbers], rtol=0, atol=0.02
        ):
            raise NotImplementedError(
                f"{what} uses the standard masses of the elements, and these atoms have others. "
                "ase.vibrations.Vibrations and ase.phonons.Phonons read them, on the forces of "
                "this calculator"
            )

    def check_state(self, atoms, tol=1e-15):
        """ASE's system check, plus the settings.

        `Calculator.check_state` compares the `Atoms` only, so a settings change between
        two calls to the same geometry would return the first answer. Assigning an
        attribute directly (`calc.method = "pm6-d3h4"`) bypasses `set` entirely, which is
        why this compares the values rather than trusting a change to have been recorded.
        """
        changes = super().check_state(atoms, tol=tol)
        if self._state_key is not None and self._state_key != self._settings_key():
            return list(all_changes)
        return changes

    # ---- memoization of the derived products ----

    def _settings_key(self):
        """Every calculator setting that reaches the native layer, as a hashable tuple."""
        return tuple(
            (
                key,
                tuple(np.ravel(value).tolist())
                if isinstance(value, (list, np.ndarray))
                else tuple(sorted(value.items()))
                if isinstance(value, dict)
                else value,
            )
            for key, value in ((k, getattr(self, k)) for k in sorted(self._SETTINGS))
        )

    def _fingerprint(self, atoms):
        """What a cached derived product is a function of.

        Everything that can change the answer: the system, and every calculator setting
        that reaches the native layer. Keying on the *contents* rather than trusting
        ASE's `system_changes` matters because these getters accept an explicit `atoms`
        that need not be the one ASE last ran, so there is no invalidation signal to
        listen to — two calls with different `atoms` must simply not collide.
        """
        cell = atoms.get_cell()
        return (
            atoms.get_atomic_numbers().tobytes(),
            atoms.get_positions().tobytes(),
            np.asarray(cell).tobytes(),
            tuple(bool(x) for x in atoms.get_pbc()),
            self._settings_key(),
        )

    def _cached(self, atoms, key, build):
        """Return `build()`, computing it at most once per (system, settings, key).

        Only the most recent fingerprint is retained. A derived product is `O(N²)` or
        worse in memory, and keeping one per geometry an optimizer visits would turn a
        cache into a leak.

        The stored value is deep-copied on the way out, so a caller who edits the array
        they were handed cannot corrupt what the next caller receives. That copy is a
        memcpy against a Hessian's `O(N³)` build; the asymmetry is the whole point.
        """
        fingerprint = self._fingerprint(atoms)
        if self._derived_key != fingerprint:
            self._derived_key = fingerprint
            self._derived = {}
        if key not in self._derived:
            self._derived[key] = build()
        return copy.deepcopy(self._derived[key])

    def _args(self, atoms):
        return (
            atoms.get_atomic_numbers(),
            atoms.get_positions(),  # Å
            self.charge,
            self.multiplicity,
            self.reference,
            self.method,
        )

    def _resolve(self, atoms):
        """The Atoms to work on, with a usable message when there are none.

        `self.atoms` is only populated once ASE has run a calculation through this
        calculator, so calling any of these methods first — which is the natural thing to
        do for a property that is not part of an energy cycle — used to fail with
        ``'NoneType' object has no attribute 'get_atomic_numbers'``.
        """
        resolved = atoms if atoms is not None else self.atoms
        if resolved is None:
            raise ValueError(
                "this calculator has no atoms yet: pass them explicitly, e.g. "
                "calc.get_ir_spectrum(atoms), or run a calculation first"
            )
        return resolved

    def _field(self):
        """The field as a keyword bundle, empty when there is none.

        Kept separate from `_args` because the periodic entry points take no field at all —
        passing one there is an error, not a no-op.
        """
        return {} if self.electric_field is None else {"electric_field": self.electric_field}

    def _molecular(self, atoms, what):
        """Keywords for a molecular native call, after refusing what it cannot honour.

        These entry points know no cell and no divide-and-conquer. Handing them the atoms of a
        crystal would answer for one isolated cell of it, which is a different system.
        """
        if any(atoms.get_pbc()):
            raise NotImplementedError(
                f"{what} is molecular; these atoms are periodic. Clear `atoms.pbc` if one "
                "isolated cell is what you mean"
            )
        self._no_dc(what)
        return {"scf": self._scf(), **self._field()}

    def _no_dc(self, what):
        if self.dc is not None:
            raise NotImplementedError(
                f"{what} has no divide-and-conquer form; set `dc=None` to use the full "
                "calculation"
            )

    def _crystal(self, atoms, what):
        """Positional and keyword arguments of a native call that needs a cell."""
        cell, pbc = self._cell_args(atoms)
        if cell is None:
            raise ValueError(f"{what} needs a periodic cell")
        self._no_dc(what)
        if self.electric_field is not None:
            raise ValueError(
                "an external electric field is molecular-only: a uniform potential is not "
                "lattice-periodic"
            )
        return (atoms.get_atomic_numbers(), atoms.get_positions(), cell), dict(
            pbc=pbc,
            charge=self.charge,
            multiplicity=self.multiplicity,
            reference=self.reference,
            method=self.method,
            kpts=self.kpts,
            smearing=self.smearing,
            smearing_width_ev=self.smearing_width_ev,
            charged_cell=self.charged_cell,
            allow_undersampled_cell=self.allow_undersampled_cell,
            scf=self._scf(),
        )

    def _cell_args(self, atoms):
        """Cell and periodicity as the native layer wants them, or ``None``.

        ``atoms.cell`` and ``atoms.pbc`` are read straight off the Atoms object,
        so a periodic system simply works and there is no separate "periodic
        mode" to remember to switch on. A cell that is present but has ``pbc``
        false everywhere is a molecule, which is what ASE means by it.
        """
        pbc = tuple(bool(p) for p in atoms.get_pbc())
        if not any(pbc):
            return None, pbc
        cell = np.asarray(atoms.get_cell(), dtype=float)
        if not np.any(cell):
            raise ValueError(
                "atoms.pbc is set but atoms.cell is empty; a periodic calculation "
                "needs lattice vectors"
            )
        return [list(row) for row in cell], pbc

    def _kwargs(self, atoms):
        cell, pbc = self._cell_args(atoms)
        # One calculator may serve a crystal and a molecule; these are for the crystal.
        crystal = {} if cell is None else dict(
            kpts=self.kpts,
            smearing=self.smearing,
            smearing_width_ev=self.smearing_width_ev,
            charged_cell=self.charged_cell,
        )
        return dict(
            cell=cell,
            pbc=pbc,
            **crystal,
            allow_undersampled_cell=self.allow_undersampled_cell,
            dc=self.dc,
            scf=self._scf(),
            strict=self.strict,
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if system_changes:
            # ASE clears these before it calls; a direct call must not leave those of other atoms.
            self.results = {}
        super().calculate(atoms, properties, system_changes)
        # What `check_state` compares against, so that changing a setting between two
        # calls on the same geometry recomputes instead of returning the first answer.
        self._state_key = self._settings_key()

        kw = self._kwargs(self.atoms)
        periodic = kw["cell"] is not None
        want_forces = "forces" in properties or "stress" in properties

        # Another system gets its warnings again.
        known = set() if "numbers" in system_changes else {f["check"] for f in self.sanity}
        self.sanity = []
        r = native.calculate(
            *self._args(self.atoms), forces=want_forces, **kw, **self._field()
        )
        self.sanity = r["sanity"]
        for f in self.sanity:
            if f["check"] not in known:
                warnings.warn(f"{f['check']}: {f['detail']}", stacklevel=2)
        energy_ev = r["energy_ev"]
        if want_forces:
            self.results["forces"] = np.asarray(r["forces_ev_per_angstrom"], dtype=float)
        if "stress_voigt_ev_per_angstrom3" in r:
            self.results["stress"] = np.asarray(
                r["stress_voigt_ev_per_angstrom3"], dtype=float
            )

        if periodic:
            # ΔH_f and the dipole are molecular quantities. ΔH_f is referenced to
            # isolated atoms, and the dipole of a periodic cell is not defined
            # without choosing a surface termination. Reporting either would be
            # reporting a number that does not mean what its name says.
            # ASE reads `free_energy` for anything that minimises a free energy, which is
            # what a smeared occupation does: the SCF minimises the Mermin functional
            # `F_el = E_el - T*S_el` over the fractional orbital occupations, and the analytic
            # gradient and stress are derivatives of it -- so that is the potential an
            # optimizer or an MD integrator must be handed. `energy` is the usual `E0`
            # extrapolation back to zero broadening. Both used to be set to `E`, which left
            # `free_energy` short by `-T*S_el` and inconsistent with its own forces. Without
            # smearing all three coincide, so nothing changes for a gapped cell.
            #
            # This is the *electronic* free energy. The harmonic free energy of the nuclei is
            # a separate quantity, reported by `get_phonons` as `vibrational_free_energy_ev`;
            # the two are independent contributions and are deliberately not combined here.
            self.results["energy"] = r["energy_zero_broadening_ev"]
            self.results["free_energy"] = r["electronic_free_energy_ev"]
            self.results["charges"] = np.asarray(r["charges"], dtype=float)
            self.results["heat_of_formation_kcal"] = None
            if "hessian" in properties:
                # The periodic analytic Hessian at q = 0, in ASE units. This used to raise:
                # the capability existed in the Rust crate and had no Python binding.
                system, settings = self._crystal(self.atoms, "the Hessian")
                h = native.periodic_hessian(*system, **settings)
                hess = np.asarray(h["hessian_hartree_per_bohr2"], dtype=float)
                self.results["hessian"] = hess * (Hartree / Bohr**2)
            return

        # Everything below comes from the `calculate` call above. It used to run a second full
        # SCF here via `single_point`, purely to obtain the dipole — doubling the cost of every
        # optimizer and MD step. `calculate` now reports `dipole_debye` itself.
        self.results["energy"] = energy_ev
        self.results["free_energy"] = energy_ev
        self.results["charges"] = np.asarray(r["charges"], dtype=float)
        self.results["dipole"] = (
            np.asarray(r["dipole_debye"], dtype=float) * _DEBYE_TO_E_ANGSTROM
        )
        self.results["heat_of_formation_kcal"] = r["heat_of_formation_kcal"]

        # Lazy: the Hessian is only built when explicitly requested (never during a plain
        # energy/forces cycle), then cached in `results` like any other ASE property.
        if "hessian" in properties:
            h = native.hessian(
                *self._args(self.atoms), **self._molecular(self.atoms, "this Hessian")
            )
            hess = np.asarray(h["hessian_hartree_per_bohr2"], dtype=float)
            self.results["hessian"] = hess * (Hartree / Bohr**2)  # Hartree/Bohr² → eV/Å²

    # ---- standard ASE property accessors ----

    def get_forces(self, atoms=None):
        """Cartesian forces in **eV/Å** (ASE-standard accessor).

        Delegates to ASE's cached property mechanism (:meth:`get_property`), so a
        calculation is triggered only when the geometry or parameters change.
        """
        return self.get_property("forces", atoms)

    def get_gradient(self, atoms=None):
        """Cartesian energy gradient ``dE/dR`` in **eV/Å** — the negative of the forces.

        ASE speaks in forces throughout, so this is not part of its property set;
        it is here because optimisers and interfaces outside ASE routinely want
        the gradient and converting by hand is an easy sign to get wrong.
        """
        return -self.get_property("forces", atoms)

    def get_stress(self, atoms=None):
        """Stress as the six Voigt components ``xx, yy, zz, yz, xz, xy`` in eV/Å³.

        ASE's order and units, so ``StrainFilter``, ``FrechetCellFilter`` and the
        constant-pressure dynamics in ``ase.md`` work directly.
        """
        return self.get_property("stress", atoms)

    def get_phonons(
        self,
        atoms=None,
        supercell=(2, 2, 2),
        qpoints=None,
        temperature_k: float = 298.15,
        displacement_bohr: float = 0.01,
        eigenvectors: bool = False,
    ):
        """Phonon frequencies (cm⁻¹) at each requested ``q``, plus thermodynamics.

        Returns the native dict, which also carries ``decay_ratio`` — how far the
        force constants have decayed at the supercell boundary. It is worth
        checking: the interpolation between commensurate ``q`` is trustworthy
        only when that is small, and a value near 1 means the supercell is too
        small and the branches between commensurate points are not to be
        believed.

        ``eigenvectors=True`` adds ``eigenvectors_real`` / ``eigenvectors_imag``,
        the mass-weighted polarization vectors with one **column** per mode,
        indexed ``[q][row][mode]`` — the same shape :meth:`get_phonons_dfpt`
        returns. New in 0.2.6; this route returned frequencies only before, so
        animating a supercell mode meant going through DFPT.
        """
        atoms = self._resolve(atoms)
        self._standard_masses(atoms, "phonons")
        system, settings = self._crystal(atoms, "get_phonons")
        key = (
            "phonons",
            tuple(int(s) for s in supercell),
            None if qpoints is None else tuple(tuple(float(x) for x in q) for q in qpoints),
            float(temperature_k),
            float(displacement_bohr),
            # Part of the cache key: a cached frequencies-only result must not be
            # handed back to a caller who asked for the vectors too.
            bool(eigenvectors),
        )
        return self._cached(atoms, key, lambda: native.phonons(
            *system,
            supercell=tuple(int(s) for s in supercell),
            qpoints=None if qpoints is None else [list(q) for q in qpoints],
            displacement_bohr=float(displacement_bohr),
            temperature_k=float(temperature_k),
            eigenvectors=bool(eigenvectors),
            **settings,
        ))

    def get_phonons_dfpt(
        self,
        qpoints,
        atoms=None,
        max_iterations: int = 250,
        tolerance: float = 1.0e-10,
        mixing: float = 0.5,
    ):
        """Phonons at any ``q`` **of the k-mesh**, by perturbation theory (cm⁻¹).

        Where :meth:`get_phonons` is exact only at the ``q`` commensurate with its
        supercell and interpolates between them, this computes ``D(q)`` directly from
        the primitive cell at a cost independent of ``q``.

        ``q`` must be a vector of the k-mesh — every component of ``q * kpts`` an
        integer. The response density carries wavevector ``q`` and is represented by a
        Bloch sum over that mesh, which closes only when ``k -> k + q`` maps the mesh
        onto itself; off it the iteration diverges rather than degrading, so it is
        refused with a message naming a mesh that would accept the ``q``.

        RHF and UHF, in 1D, 2D and 3D. The long-range monopole term has a kernel per
        dimension, and only in 3D does it open at the zone centre — a slab closes
        linearly in ``|q|`` and a wire as ``q^2 ln(1/q)``, so neither has LO-TO
        splitting.

        **Lazy and expensive**: a self-consistent response per perturbation per ``q``.
        Never touched by an energy or force cycle.
        """
        atoms = self._resolve(atoms)
        self._standard_masses(atoms, "phonons")
        system, settings = self._crystal(atoms, "get_phonons_dfpt")
        key = (
            "phonons_dfpt",
            tuple(tuple(float(x) for x in q) for q in qpoints),
            int(max_iterations),
            float(tolerance),
            float(mixing),
        )
        return self._cached(atoms, key, lambda: native.phonons_dfpt(
            *system,
            [list(q) for q in qpoints],
            max_iterations=int(max_iterations),
            tolerance=float(tolerance),
            mixing=float(mixing),
            **settings,
        ))

    @staticmethod
    def _unconstrained(atoms, what):
        if atoms.constraints:
            raise NotImplementedError(
                f"{what} moves every atom and these have constraints; use an optimizer from "
                "ase.optimize, which applies them"
            )

    def optimize(self, atoms=None, relax: str = "ions", cell_mask=None):
        """L-BFGS geometry optimization on the analytic gradient; updates ``atoms``.

        ASE has its own optimizers and they are often the better choice — they apply
        constraints and write trajectories. Constrained atoms are refused here. This exists so the ASE surface is not missing
        something the native one has, and because it works directly on the analytic
        gradient and stress with no ASE round trip.

        For a **periodic** system, ``relax`` is ``"ions"`` (default; the lattice is held),
        ``"cell"`` or ``"all"``, and ``cell_mask`` is six booleans in ASE's Voigt order —
        the same meaning ``FrechetCellFilter(mask=...)`` gives them. The lattice is updated
        on ``atoms`` along with the positions.

        Returns the native result dict, which for a periodic run includes
        ``cutoff_shell_crossed``: the periodic energy is discontinuous in the lattice
        parameter, and that flag says whether the relaxation walked over a step.
        """
        atoms = self._resolve(atoms)
        self._unconstrained(atoms, "optimize")
        cell, _ = self._cell_args(atoms)
        if cell is None:
            if relax != "ions" or cell_mask is not None:
                raise ValueError("`relax` and `cell_mask` are for a periodic system")
            res = native.optimize(
                *self._args(atoms), dc=self.dc, scf=self._scf(), **self._field()
            )
            self._moved(atoms, res["positions_angstrom"])
            return res
        system, settings = self._crystal(atoms, "a cell relaxation")
        res = native.relax_cell(*system, relax=relax, cell_mask=cell_mask, **settings)
        held = relax.lower() in ("ions", "atoms", "positions")
        self._moved(atoms, res["positions_angstrom"], None if held else res["cell_angstrom"])
        return res

    def export_properties(self):
        """ASE's typed properties. ASE knows no heat of formation, which stays in ``results``."""
        from ase.outputs import Properties, all_outputs

        known = {k: v for k, v in self.results.items() if k in all_outputs}
        return Properties(known)

    def _moved(self, atoms, positions, cell=None):
        """Put ``atoms`` where an optimizer left them, and keep them as the system to ask about."""
        if cell is not None:
            atoms.set_cell(np.asarray(cell, dtype=float))
        atoms.set_positions(np.asarray(positions, dtype=float))
        self.reset()
        self.sanity = []
        self.atoms = atoms.copy()

    def get_orbitals(self, atoms=None):
        """Molecular orbital energies (eV), coefficients and occupations.

        Both spin channels for an open shell; ``homo_ev``/``lumo_ev`` are the frontier
        orbitals over both. Coefficients are in NDDO's orthonormal minimal basis.
        """
        atoms = self._resolve(atoms)
        molecular = self._molecular(atoms, "get_orbitals")
        return self._cached(
            atoms,
            ("orbitals",),
            lambda: native.orbitals(*self._args(atoms), **molecular),
        )

    def get_stability(
        self,
        atoms=None,
        follow: bool = False,
        external: bool = False,
        max_follows: int = 4,
    ):
        """SCF stability analysis: is the converged solution a minimum, or a saddle?

        An SCF iteration finds a *stationary* point with respect to occupied-virtual
        orbital rotations and cannot tell a minimum from a saddle. This diagonalizes the
        orbital Hessian and returns the lowest curvature ``d2E/dt2`` along a real
        rotation: positive is a minimum, negative a saddle.

        ``follow=True`` rotates along the downhill direction and re-converges, keeping the
        result only when it lands somewhere lower. ``external=True`` adds the triplet
        (RHF->UHF) channel and, with ``follow``, will switch to an unrestricted reference
        when that is lower -- recorded in ``switched_to_uhf`` and ``warnings``, since an
        unrestricted energy is not comparable with a restricted one.

        The SCF behind every energy already looks for a lower solution and reports a minimum,
        unless ``scf={"check_stability": False}`` turned that off. So expect a saddle here only
        with that setting, or in the external channel.

        Periodic systems are not supported -- the analysis is molecular.

        See :func:`pm6_rs.native.stability` for the full key list.
        """
        atoms = self._resolve(atoms)
        molecular = self._molecular(atoms, "get_stability")
        return self._cached(
            atoms,
            ("stability", bool(follow), bool(external), int(max_follows)),
            lambda: native.stability(
                *self._args(atoms),
                follow=bool(follow),
                external=bool(external),
                max_follows=int(max_follows),
                **molecular,
            ),
        )

    def get_molden(self, atoms=None, vibrations: bool = False, basis: str = "gto",
                   primitives: int = 6):
        """The wavefunction as a molden-format string.

        ``vibrations=True`` appends the normal modes, which costs an analytic Hessian.
        ``basis`` is ``"gto"`` (default; readable by Jmol/Avogadro/VMD and able to carry a
        d shell) or ``"sto"`` (the exact Slater primitives, which cannot represent d).
        """
        atoms = self._resolve(atoms)
        if vibrations:
            self._standard_masses(atoms, "get_molden(vibrations=True)")
        molecular = self._molecular(atoms, "get_molden")
        return self._cached(
            atoms,
            ("molden", bool(vibrations), str(basis), int(primitives)),
            lambda: native.molden(
                *self._args(atoms), vibrations=bool(vibrations),
                basis=str(basis), primitives=int(primitives), **molecular
            ),
        )

    def write_molden(self, path, atoms=None, vibrations: bool = False, basis: str = "gto",
                     primitives: int = 6):
        """:meth:`get_molden` straight to a file, in UTF-8 rather than the locale codepage."""
        text = self.get_molden(atoms=atoms, vibrations=vibrations, basis=basis,
                               primitives=primitives)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return path

    def get_dipole_derivatives(self, atoms=None):
        """The atomic polar tensor ``d(mu)/dR`` (``3N x 3``, units of ``e``), uncontracted.

        Three coupled-perturbed solves in the field, not ``3N`` over the nuclei, so this
        is far cheaper than a Hessian.

        **Lazy and cached**: never computed during an energy or force cycle, and computed
        once per geometry and settings thereafter.
        """
        atoms = self._resolve(atoms)

        molecular = self._molecular(atoms, "get_dipole_derivatives")

        def build():
            r = native.dipole_derivatives(*self._args(atoms), **molecular)
            r["dipole_derivatives_e"] = np.asarray(
                r["dipole_derivatives_e"], dtype=float
            )
            return r

        return self._cached(atoms, ("dipole_derivatives",), build)

    def get_ir_spectrum(self, atoms=None):
        """Infrared spectrum: per-mode intensities (km/mol) and the raw tensor.

        **Lazy and expensive** — an analytic Hessian plus three field solves — so it is a
        method rather than an ASE property, and nothing triggers it implicitly. Cached per
        geometry and settings, and it also satisfies :meth:`get_frequencies` and
        :meth:`get_vibrations` for free: this result is a strict superset of theirs, and
        both come from the same analytic Hessian.
        """
        atoms = self._resolve(atoms)
        self._standard_masses(atoms, "an infrared spectrum")

        molecular = self._molecular(atoms, "get_ir_spectrum")

        def build():
            r = native.ir_spectrum(*self._args(atoms), **molecular)
            for key in ("dipole_derivatives_e", "mode_vectors", "transition_dipoles"):
                r[key] = np.asarray(r[key], dtype=float)
            return r

        return self._cached(atoms, ("ir_spectrum",), build)

    def get_orbital_response(self, atoms=None):
        """First-order orbital response ``U^b``, one per nuclear coordinate.

        **Lazy, and expensive in memory rather than time**: the Hessian streams these in
        chunks precisely so they are never all resident. The request is checked against
        the Hessian memory budget and refused up front if it would not fit. Cached per
        geometry and settings — which is a second reason to keep the budget honest, since
        a cached copy stays resident until the geometry moves.
        """
        atoms = self._resolve(atoms)

        molecular = self._molecular(atoms, "get_orbital_response")

        def build():
            r = native.orbital_response(*self._args(atoms), **molecular)
            r["u"] = np.asarray(r["u"], dtype=float)
            return r

        return self._cached(atoms, ("orbital_response",), build)

    def get_band_structure(self, path, atoms=None):
        """Electronic bands (eV) along a path of fractional k points."""
        atoms = self._resolve(atoms)
        system, settings = self._crystal(atoms, "get_band_structure")
        return self._cached(
            atoms,
            ("band_structure", tuple(tuple(float(x) for x in q) for q in path)),
            lambda: native.band_structure(*system, [list(q) for q in path], **settings),
        )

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
        return self.get_property("hessian", self._resolve(atoms))

    # ---- lazy accessors for properties outside the standard ASE property set ----

    def _vibrations(self, atoms):
        """The projected vibrational analysis, computed at most once.

        Served from a cached IR spectrum when there is one. `native.ir_spectrum` reports
        every key `native.frequencies` does — they run the same analysis on the same
        analytic Hessian, and the IR path simply used to discard `eigenvalues`,
        `n_imaginary` and `is_transition_state` on the way out. Carrying them means a
        caller who wants both pays for that Hessian once instead of twice.

        The reverse does not hold: an IR spectrum additionally needs the atomic polar
        tensor, so it cannot be served from a cached frequency list. Asking for
        frequencies *first* and the spectrum second therefore still builds two Hessians.
        Asking in the other order builds one.
        """
        self._standard_masses(atoms, "a vibrational analysis")
        molecular = self._molecular(atoms, "a vibrational analysis")
        if self._derived_key == self._fingerprint(atoms):
            cached = self._derived.get(("ir_spectrum",))
            if cached is not None:
                return copy.deepcopy(cached)
        return self._cached(
            atoms,
            ("vibrations",),
            lambda: native.frequencies(*self._args(atoms), **molecular),
        )

    def get_projected_hessian(self, atoms=None):
        """Cartesian Hessian in **eV/Å²** with translations/rotations projected out (Eckart).

        Same vibrational content as :meth:`get_hessian`, but the six (five, if linear)
        translation/rotation modes are exactly zero instead of carrying small
        gradient-proportional eigenvalues.
        """
        atoms = self._resolve(atoms)
        self._standard_masses(atoms, "the projection of a Hessian")

        molecular = self._molecular(atoms, "get_projected_hessian")

        def build():
            h = native.hessian(*self._args(atoms), projected=True, **molecular)
            hess = np.asarray(h["hessian_hartree_per_bohr2"], dtype=float)
            return hess * (Hartree / Bohr**2)

        return self._cached(atoms, ("projected_hessian",), build)

    def get_frequencies(self, atoms=None):
        """Genuine harmonic vibrational frequencies in cm⁻¹ (`3N−6`, or `3N−5` if linear).

        Translations and rotations are projected out (Eckart), so they are excluded rather
        than appearing as spurious small imaginary modes. Use :meth:`get_vibrations` for the
        full analysis including the imaginary-mode count.

        Free if :meth:`get_ir_spectrum` has already run for this geometry — that result is a
        strict superset and both build the same analytic Hessian. The reverse does not hold,
        so asking for a spectrum *after* frequencies still builds a second one.
        """
        atoms = self._resolve(atoms)
        vib = self._vibrations(atoms)
        return np.asarray(vib["vibrational_frequencies_cm"], dtype=float)

    def get_vibrations(self, atoms=None):
        """Full projected vibrational analysis as a dict.

        Keys: ``vibrational_frequencies_cm``, ``n_imaginary`` (0 = minimum, 1 = transition
        state), ``n_zero_modes``, ``is_transition_state``, ``frequencies_cm``,
        ``eigenvalues``.
        """
        atoms = self._resolve(atoms)
        return self._vibrations(atoms)

    def optimize_transition_state(self, atoms=None, max_iter=100, gtol=1.0e-3, follow_mode=0):
        """Locate a transition state with P-RFO on the analytic Hessian.

        Updates ``atoms`` in place with the located geometry and returns the result dict
        (``converged``, ``iterations``, ``n_negative``, energies). ``n_negative == 1``
        indicates a genuine first-order saddle point; confirm with :meth:`get_vibrations`.
        The starting geometry must already be a reasonable transition-state guess.
        """
        atoms = self._resolve(atoms)
        molecular = self._molecular(atoms, "optimize_transition_state")
        self._unconstrained(atoms, "optimize_transition_state")
        res = native.optimize_transition_state(
            *self._args(atoms),
            max_iter=max_iter,
            gtol=gtol,
            follow_mode=follow_mode,
            **molecular,
        )
        self._moved(atoms, res["positions_angstrom"])
        return res


__all__ = ["PM6"]
