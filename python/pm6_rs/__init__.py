# SPDX-License-Identifier: GPL-3.0-or-later
"""pm6-rs: Rust-native PM6 semiempirical method with a Python API.

Top-level convenience re-exports the native (atomic-unit) functions. The ASE
calculator lives in :mod:`pm6_rs.ase` and is imported lazily so that ASE remains
an optional dependency (``pip install pm6-rs-python[ase]``).
"""

from . import native

single_point = native.single_point
gradient = native.gradient
forces = native.forces
optimize = native.optimize
stability = native.stability
optimize_transition_state = native.optimize_transition_state
frequencies = native.frequencies
hessian = native.hessian
calculate = native.calculate
stress = native.stress
relax_cell = native.relax_cell
phonons = native.phonons
band_structure = native.band_structure
phonons_dfpt = native.phonons_dfpt
response_properties = native.response_properties
orbitals = native.orbitals
molden = native.molden
dipole_derivatives = native.dipole_derivatives
ir_spectrum = native.ir_spectrum
orbital_response = native.orbital_response
periodic_hessian = native.periodic_hessian

__all__ = [
    "native",
    "single_point",
    "gradient",
    "forces",
    "optimize",
    "stability",
    "optimize_transition_state",
    "frequencies",
    "hessian",
    "calculate",
    "stress",
    "relax_cell",
    "phonons",
    "band_structure",
    "phonons_dfpt",
    "response_properties",
    "orbitals",
    "molden",
    "dipole_derivatives",
    "ir_spectrum",
    "orbital_response",
    "periodic_hessian",
]


def _detect_version() -> str:
    """Read the installed distribution's version.

    The version has one source of truth, ``version`` in ``Cargo.toml``; maturin
    copies it into the wheel metadata. Reading it back from the metadata keeps
    it from being restated here, where it would drift.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pm6-rs-python")
    except PackageNotFoundError:
        # Running from a source tree that was never installed.
        return "0.0.0+unknown"


__version__ = _detect_version()
