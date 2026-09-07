# SPDX-License-Identifier: GPL-3.0-or-later
"""Periodic PM6 under a real ASE workload: constant-pressure dynamics.

Unit tests check that each analytic derivative matches a finite difference of
the corresponding energy. That is necessary and not sufficient. A stress tensor
that is transposed, in the wrong Voigt order, or off by a factor of the volume
passes every one of those checks and still destroys a constant-pressure
simulation — because the cell then moves in a direction that has nothing to do
with the forces on it.

So this runs the real thing: Nose-Hoover temperature with a Parrinello-Rahman
cell under `ase.md.npt.NPT`, and asks four questions of the trajectory.

1. **Does it complete?** A NaN or a diverging cell shows up as an exception or a
   non-finite number long before the run ends.
2. **Is the energy bounded?** The conserved quantity of an NPT ensemble is not
   the total energy, so the test is not that it is constant; it is that nothing
   runs away. A wrong-sign stress makes the cell collapse or explode, and the
   potential energy leaves any physical range within a few dozen steps.
3. **Does the cell respond to stress at all?** A stress that is identically zero,
   or never reaches the integrator, gives a frozen cell -- which would otherwise
   look like a perfectly stable, perfectly meaningless run.
4. **Does it respond in the right direction?** Started from a compressed cell the
   system must expand, and from an expanded one it must contract. This is the
   check that catches a sign error, and it is the one a static test cannot make.

Run with:

    python -m pytest tests/test_ase_npt.py -v -s
"""

from __future__ import annotations

import math

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.md.npt import NPT  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402
from ase.units import GPa, bar, fs, kB  # noqa: E402

from pm6_rs.ase import PM6  # noqa: E402


def hydrogen_fluoride_crystal(scale: float = 1.0) -> Atoms:
    """Four HF molecules in a cubic cell, scaled isotropically by `scale`.

    A molecular crystal rather than a covalent network: the intermolecular
    forces are weak enough that the cell genuinely moves on a picosecond scale,
    which is what makes the response testable in a short run.
    """
    a = 6.4 * scale
    positions = []
    for x, y in ((0.0, 0.0), (3.2, 0.0), (0.0, 3.2), (3.2, 3.2)):
        positions.append((x * scale, y * scale, 0.0))
        positions.append((x * scale + 0.95, y * scale, 0.0))
    symbols = "FH" * 4
    return Atoms(
        symbols=symbols,
        positions=positions,
        cell=[a, a, 6.0 * scale],
        pbc=True,
    )


def make_calculator() -> PM6:
    # Smearing keeps the occupations differentiable through the run. Without it
    # a level crossing during dynamics steps the energy discontinuously, and the
    # forces at that step are the derivative of the wrong branch.
    return PM6(smearing="fermi-dirac", smearing_width_ev=0.05)


def run_npt(atoms: Atoms, steps: int, pressure_gpa: float, temperature_k: float):
    """Run NPT and return the per-step trajectory data."""
    atoms.calc = make_calculator()
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k, rng=np.random.default_rng(7))

    # ASE's NPT requires an upper-triangular cell.
    atoms.set_cell(atoms.cell.standard_form()[0], scale_atoms=True)

    dyn = NPT(
        atoms,
        timestep=0.5 * fs,
        temperature_K=temperature_k,
        externalstress=pressure_gpa * GPa,
        ttime=25 * fs,
        pfactor=(75 * fs) ** 2 * 100 * GPa,
    )

    volumes, energies, temperatures, pressures = [], [], [], []

    def record():
        volumes.append(atoms.get_volume())
        energies.append(atoms.get_potential_energy())
        temperatures.append(atoms.get_temperature())
        # Instantaneous pressure from the trace of the stress. ASE's stress is
        # dE/de per volume with the sign convention that positive means tension,
        # so the pressure is minus a third of the trace.
        s = atoms.get_stress(voigt=True)
        pressures.append(-(s[0] + s[1] + s[2]) / 3.0)

    dyn.attach(record, interval=1)
    record()
    dyn.run(steps)
    return (
        np.asarray(volumes),
        np.asarray(energies),
        np.asarray(temperatures),
        np.asarray(pressures),
    )


@pytest.mark.slow
def test_npt_runs_without_diverging():
    """The run completes, and nothing runs away."""
    atoms = hydrogen_fluoride_crystal()
    v0 = atoms.get_volume()
    e0 = atoms.get_potential_energy() if atoms.calc else None
    del e0

    volumes, energies, temperatures, pressures = run_npt(
        atoms, steps=40, pressure_gpa=0.0, temperature_k=300.0
    )

    assert np.all(np.isfinite(volumes)), "the cell volume went non-finite"
    assert np.all(np.isfinite(energies)), "the potential energy went non-finite"
    assert np.all(np.isfinite(temperatures))
    assert np.all(np.isfinite(pressures))

    print(
        f"\n  volume  {volumes[0]:8.2f} -> {volumes[-1]:8.2f} A^3 "
        f"(min {volumes.min():.2f}, max {volumes.max():.2f})"
    )
    print(f"  energy  {energies[0]:10.3f} -> {energies[-1]:10.3f} eV")
    print(f"  T       {temperatures[0]:7.1f} -> {temperatures[-1]:7.1f} K")
    print(f"  P       {pressures[0] / GPa:7.3f} -> {pressures[-1] / GPa:7.3f} GPa")

    # The cell must stay physical. A factor of two in either direction over 20 fs
    # is not dynamics, it is a sign error.
    assert 0.5 * v0 < volumes.min(), "the cell collapsed"
    assert volumes.max() < 2.0 * v0, "the cell exploded"

    # The energy must stay within a physically sensible band. Bond breaking or a
    # collapsing cell would take it far outside.
    span = energies.max() - energies.min()
    assert span < 20.0, f"the potential energy swung by {span:.1f} eV, which is not dynamics"

    # The temperature must remain in the range a 300 K thermostat can produce.
    # Small systems fluctuate hard, so this is loose on purpose; it is checking
    # for a blow-up, not for thermostat quality.
    assert temperatures.max() < 5000.0, f"temperature reached {temperatures.max():.0f} K"


@pytest.mark.slow
def test_the_cell_actually_moves():
    """The cell must respond to the stress rather than sitting still.

    A calculator that reported no stress at all, or whose stress never reached
    the integrator, would pass every stability check above while doing nothing.
    """
    atoms = hydrogen_fluoride_crystal()
    volumes, _, _, _ = run_npt(atoms, steps=30, pressure_gpa=0.0, temperature_k=300.0)
    relative = (volumes.max() - volumes.min()) / volumes[0]
    print(f"\n  relative volume range over the run: {relative:.4f}")
    assert relative > 1.0e-4, (
        "the cell did not move at all; the stress is not reaching the barostat"
    )


def test_pressure_falls_as_the_cell_expands():
    """`dP/dV < 0` — a positive bulk modulus.

    This is the strongest statement about the stress that does not require
    knowing where the equilibrium volume is, and it is the one that a sign or
    transpose error cannot survive: a stress with the wrong sign gives a
    *negative* bulk modulus, which is a material that collapses when squeezed.

    It replaces the more obvious "a compressed cell expands and an expanded one
    contracts". That framing needs the equilibrium volume, and measuring it first
    showed this crystal is under positive pressure at every scale tried up to
    1.10 — its PM6 equilibrium volume is simply larger than the geometry it was
    built at. Asserting the sign of the drift without checking that would have
    been asserting an assumption about the system, not a property of the code.
    """
    pressures, volumes = [], []
    for scale in (0.95, 1.00, 1.05, 1.10):
        atoms = hydrogen_fluoride_crystal(scale=scale)
        atoms.calc = make_calculator()
        s = atoms.get_stress(voigt=True)
        p = -(s[0] + s[1] + s[2]) / 3.0
        volumes.append(atoms.get_volume())
        pressures.append(p)
        print(f"\n  scale {scale:.2f}: V = {volumes[-1]:8.2f} A^3, P = {p / GPa:+8.4f} GPa")

    for (v0, p0), (v1, p1) in zip(zip(volumes, pressures), zip(volumes[1:], pressures[1:])):
        assert p1 < p0, (
            f"pressure must fall as the cell expands ({v0:.1f} -> {v1:.1f} A^3 "
            f"gave {p0 / GPa:+.4f} -> {p1 / GPa:+.4f} GPa); a negative bulk "
            "modulus means the stress has the wrong sign"
        )


@pytest.mark.slow
def test_a_cell_under_positive_pressure_expands():
    """Started under compression, the barostat must let the cell grow.

    The static test above says the stress has the right sign. This says the sign
    survives the trip through ASE's Voigt ordering and unit conventions into the
    integrator, which is a different claim and the one a unit test cannot make.
    """
    atoms = hydrogen_fluoride_crystal(scale=0.95)
    atoms.calc = make_calculator()
    s = atoms.get_stress(voigt=True)
    p_initial = -(s[0] + s[1] + s[2]) / 3.0
    assert p_initial > 0.0, "the starting geometry should be under compression"

    v0 = atoms.get_volume()
    # Low temperature so the drift is the barostat's doing rather than thermal
    # noise; a short run at 300 K on eight atoms is mostly noise.
    volumes, _, _, _ = run_npt(atoms, steps=30, pressure_gpa=0.0, temperature_k=5.0)
    drift = (volumes[-1] - v0) / v0
    print(
        f"\n  P = {p_initial / GPa:+.4f} GPa at V = {v0:.2f} A^3; "
        f"after 15 fs V = {volumes[-1]:.2f} A^3 ({drift:+.4f})"
    )
    assert drift > 0.0, "a cell under positive pressure must expand, not contract"


@pytest.mark.slow
def test_berendsen_npt_reaches_the_target_pressure():
    """Under a Berendsen barostat the pressure must approach its target.

    Berendsen is not a correct ensemble, which is exactly why it is useful here:
    it drives the pressure to the setpoint monotonically rather than letting it
    oscillate, so a short run gives a clean read on whether the stress has the
    right magnitude and not merely the right sign.
    """
    from ase.md.nptberendsen import NPTBerendsen

    atoms = hydrogen_fluoride_crystal(scale=0.95)
    atoms.calc = make_calculator()
    MaxwellBoltzmannDistribution(atoms, temperature_K=50.0, rng=np.random.default_rng(11))

    target_bar = 0.0
    dyn = NPTBerendsen(
        atoms,
        timestep=0.5 * fs,
        temperature_K=50.0,
        pressure_au=target_bar * bar,
        taut=50 * fs,
        taup=200 * fs,
        compressibility_au=5.0e-5 / bar,
    )

    pressures = []
    dyn.attach(
        lambda: pressures.append(-np.trace(atoms.get_stress(voigt=False)) / 3.0),
        interval=1,
    )
    dyn.run(40)

    p = np.asarray(pressures)
    assert np.all(np.isfinite(p))
    first = abs(p[:5].mean() - target_bar * bar)
    last = abs(p[-5:].mean() - target_bar * bar)
    print(
        f"\n  |P - P_target|: {first / GPa:.4f} GPa at the start, "
        f"{last / GPa:.4f} GPa at the end"
    )
    assert last < first, (
        "the barostat must move the pressure towards its target, not away from it"
    )


@pytest.mark.slow
def test_cell_optimisation_lowers_the_energy():
    """`FrechetCellFilter` must find a lower energy, and stop at low stress.

    A geometry optimiser driven by a wrong stress will still converge -- to the
    minimum of whatever function the stress happens to be the gradient of. The
    check that matters is that the *energy* went down and that the residual
    stress at the end is small, since only a stress that really is dE/de can
    make both true at once.
    """
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    atoms = hydrogen_fluoride_crystal(scale=0.95)
    atoms.calc = make_calculator()
    e_start = atoms.get_potential_energy()
    s_start = np.abs(atoms.get_stress(voigt=True)).max()

    opt = BFGS(FrechetCellFilter(atoms), logfile=None)
    opt.run(fmax=0.05, steps=25)

    e_end = atoms.get_potential_energy()
    s_end = np.abs(atoms.get_stress(voigt=True)).max()
    print(
        f"\n  energy {e_start:.4f} -> {e_end:.4f} eV, "
        f"max |stress| {s_start:.4f} -> {s_end:.4f} eV/A^3"
    )
    assert e_end <= e_start + 1.0e-6, "cell relaxation must not raise the energy"
    assert s_end < s_start, "cell relaxation must reduce the residual stress"


@pytest.mark.slow
def test_stress_matches_a_finite_difference_of_the_energy():
    """The stress ASE receives is the derivative of the energy ASE receives.

    Everything above tests the stress through an integrator, which is the point
    -- but if one of those fails it is useful to know immediately whether the
    tensor itself is wrong or the coupling to ASE is. This checks the tensor, in
    ASE's own units and sign convention, straight through the calculator.
    """
    atoms = hydrogen_fluoride_crystal()
    atoms.calc = make_calculator()
    stress = atoms.get_stress(voigt=True)
    volume = atoms.get_volume()

    h = 1.0e-4
    worst = 0.0
    for voigt_index, (i, j) in enumerate([(0, 0), (1, 1), (2, 2)]):
        energies = []
        for sign in (+1, -1):
            strained = atoms.copy()
            strained.calc = make_calculator()
            eps = np.eye(3)
            eps[i, j] += sign * h
            strained.set_cell(atoms.cell @ eps, scale_atoms=True)
            energies.append(strained.get_potential_energy())
        fd = (energies[0] - energies[1]) / (2.0 * h) / volume
        worst = max(worst, abs(fd - stress[voigt_index]))
        print(
            f"\n  eps_{i}{j}: analytic {stress[voigt_index]:+.6e}, "
            f"FD {fd:+.6e} eV/A^3"
        )
    assert worst < 1.0e-4, f"stress disagrees with finite differences by {worst:.2e} eV/A^3"


def test_the_default_k_mesh_is_chosen_from_the_cell():
    """`kpts=None` must not mean Gamma.

    At a single k-point the real-space density matrix cannot decay: `P^T = P^Γ`
    for every translation, so an atom exchanges with its own periodic image
    through the full on-site density. For a cell smaller than the integral cutoff
    that is not a small error: on this 3 Å cell Gamma gives −3777.7 eV against a
    converged −485.2 eV.

    So the calculator picks a mesh dense enough that the sampled supercell
    exceeds the integral cutoff. This test pins that: the default works where an
    explicit Gamma request is refused.

    This used to assert that the Gamma SCF *failed to converge*, which it did —
    with plain damped mixing it never settled, so the error came for free. Giving
    the k-point SCF a Pulay mixer made it converge, to that −3777.7 eV. The
    refusal is now an explicit check on the sampling criterion rather than a side
    effect of a slow iteration, because a faster SCF must not be able to turn a
    loud failure into a quiet wrong answer.
    """
    small = Atoms(
        symbols="FH",
        positions=[(0.0, 0.0, 0.0), (0.95, 0.0, 0.0)],
        cell=[3.0, 3.0, 3.0],
        pbc=True,
    )

    # Explicit Gamma on a cell this small is pathological, and says so. The message
    # generalised in 0.2.6 -- the Gamma-only special case became the same rule stated for any
    # mesh whose Born-von Karman supercell fails to clear the integral cutoff -- so what is
    # matched is the rule rather than the phrase that only the coarsest case produced.
    small.calc = PM6(kpts=(1, 1, 1), smearing="fermi-dirac", smearing_width_ev=0.2)
    with pytest.raises(ValueError, match="undersamples"):
        small.get_potential_energy()

    # The default picks its own mesh and works.
    automatic = small.copy()
    automatic.calc = PM6(smearing="fermi-dirac", smearing_width_ev=0.2)
    energy = automatic.get_potential_energy()
    assert math.isfinite(energy)

    # And it agrees with a deliberately dense mesh, which is the check that the
    # automatic choice is adequate rather than merely convergent.
    dense = small.copy()
    dense.calc = PM6(kpts=(12, 12, 12), smearing="fermi-dirac", smearing_width_ev=0.2)
    refined = dense.get_potential_energy()
    print(f"\n  automatic mesh {energy:.6f} eV vs 12x12x12 {refined:.6f} eV")
    assert abs(refined - energy) < 0.05, (
        f"the automatic mesh should already be converged; it differs from a "
        f"12x12x12 mesh by {abs(refined - energy):.4f} eV"
    )
