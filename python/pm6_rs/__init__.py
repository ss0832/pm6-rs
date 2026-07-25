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
optimize_transition_state = native.optimize_transition_state
frequencies = native.frequencies
hessian = native.hessian

__all__ = [
    "native",
    "single_point",
    "gradient",
    "forces",
    "optimize",
    "optimize_transition_state",
    "frequencies",
    "hessian",
]
__version__ = "0.1.2"
