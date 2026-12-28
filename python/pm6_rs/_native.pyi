# SPDX-License-Identifier: GPL-3.0-or-later
"""Type stubs for the compiled ``pm6_rs._native`` extension.

The extension carries no type information of its own, so this file is what makes
``py.typed`` meaningful for anything that reaches past :mod:`pm6_rs.native`.
Signatures mirror the ``#[pyo3(signature = ...)]`` attributes in
``src/python.rs`` and ``src/python_pbc.rs``; keep them in step.

Every function returns a plain ``dict`` of JSON-shaped values (floats, and
nested lists for vectors and matrices) so the boundary stays free of numpy.
"""

from __future__ import annotations

from typing import Any, Sequence

_Vec3 = Sequence[float]
_Positions = Sequence[_Vec3]
_Cell = Sequence[_Vec3]
_Pbc = tuple[bool, bool, bool]
_Kpts = Sequence[int] | None
_Dc = dict[str, Any] | None
_Result = dict[str, Any]

def single_point(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
    strict: bool = ...,
) -> _Result: ...
def gradient(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def forces(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def optimize(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    max_iter: int = ...,
    gtol: float = ...,
    history: int = ...,
    electric_field: _Vec3 | None = ...,
    dc: _Dc = ...,
    scf: dict[str, Any] | None = ...,
    stability_every: int = ...,
) -> _Result: ...
def stability(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
    follow: bool = ...,
    external: bool = ...,
    max_follows: int = ...,
    tolerance: float = ...,
    max_iterations: int = ...,
    negative_threshold: float = ...,
) -> _Result: ...
def frequencies(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def hessian(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    projected: bool = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def optimize_transition_state(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    max_iter: int = ...,
    gtol: float = ...,
    follow_mode: int = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def calculate(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    cell: _Cell | None = ...,
    pbc: _Pbc = ...,
    kpts: _Kpts = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    dc: _Dc = ...,
    forces: bool = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
    strict: bool = ...,
) -> _Result: ...
def stress(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    pbc: _Pbc = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    kpts: _Kpts = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    dc: _Dc = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def relax_cell(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    pbc: _Pbc = ...,
    relax: str = ...,
    cell_mask: Sequence[bool] | None = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    kpts: _Kpts = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    max_iter: int = ...,
    fmax: float = ...,
    smax: float = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def phonons(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    pbc: _Pbc = ...,
    supercell: tuple[int, int, int] = ...,
    qpoints: Sequence[_Vec3] | None = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    kpts: _Kpts = ...,
    displacement_bohr: float = ...,
    temperature_k: float = ...,
    allow_undersampled_cell: bool = ...,
    eigenvectors: bool = ...,
    scf: dict[str, Any] | None = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
) -> _Result: ...
def band_structure(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    path: Sequence[_Vec3],
    pbc: _Pbc = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    kpts: _Kpts = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def phonons_dfpt(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    qpoints: Sequence[_Vec3],
    pbc: _Pbc = ...,
    kpts: _Kpts = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    max_iterations: int = ...,
    tolerance: float = ...,
    mixing: float = ...,
    long_range: str = ...,
    eigenvectors: bool = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def response_properties(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    pbc: _Pbc = ...,
    kpts: _Kpts = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    properties: Sequence[str] | None = ...,
    origin_sensitivity: bool = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def orbitals(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def molden(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
    vibrations: bool = ...,
    step: float = ...,
    basis: str = ...,
    primitives: int = ...,
    raw_coefficients: bool = ...,
) -> str: ...
def dipole_derivatives(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def ir_spectrum(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
    step: float = ...,
) -> _Result: ...
def orbital_response(
    numbers: Sequence[int],
    positions: _Positions,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    electric_field: _Vec3 | None = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
def periodic_hessian(
    numbers: Sequence[int],
    positions: _Positions,
    cell: _Cell,
    pbc: _Pbc = ...,
    kpts: _Kpts = ...,
    charge: float = ...,
    multiplicity: int = ...,
    reference: str = ...,
    method: str = ...,
    smearing: str | None = ...,
    smearing_width_ev: float = ...,
    charged_cell: str = ...,
    allow_undersampled_cell: bool = ...,
    scf: dict[str, Any] | None = ...,
) -> _Result: ...
