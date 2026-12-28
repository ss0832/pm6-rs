// SPDX-License-Identifier: GPL-3.0-or-later

//! Python bindings for the periodic and divide-and-conquer paths.
//!
//! Kept beside [`crate::python`] rather than inside it because the dispatch is
//! the interesting part: one set of keyword arguments selects between four
//! engines, and putting that logic in one place is what stops the molecular,
//! periodic, divide-and-conquer and periodic-divide-and-conquer routes drifting
//! apart in what they accept and what they return.
//!
//! ```text
//! cell   dc     engine
//! ────────────────────────────────────────────────
//! None   None   run_pm6                (molecular)
//! None   set    run_pm6_dc             (linear-scaling molecular)
//! set    None   run_pm6_kpoints        (zone sampled; 1×1×1 is Γ)
//! set    set    run_pm6_dc_periodic    (real space, no zone sampling)
//! ```
//!
//! Units follow the rest of the native layer: coordinates and cell vectors in
//! Ångström on the way in, results in atomic units with eV and eV/Å alongside.

use crate::constants::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use crate::dc::periodic::{dc_periodic_gradient, run_pm6_dc_periodic};
use crate::dc::{gradient::dc_gradient, run_pm6_dc, DcOptions};
use crate::gradient::closed_form_gradient;
use crate::math::{Mat3, Vec3};
use crate::params::Pm6Parameters;
use crate::pbc::ewald::ChargedCellCorrection;
use crate::pbc::kgradient::kpoint_gradient;
use crate::pbc::kpoints::KMesh;
use crate::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
use crate::pbc::Cell;
use crate::python::run;
use crate::scf::{run_pm6, Pm6Options};
use crate::system::Molecule;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn err(e: crate::error::Pm6Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Parse a 3×3 cell given in Ångström into a [`Cell`] in Bohr.
pub(crate) fn parse_cell(
    cell: Option<Vec<Vec<f64>>>,
    pbc: (bool, bool, bool),
) -> PyResult<Option<Cell>> {
    let Some(rows) = cell else {
        return Ok(None);
    };
    if rows.len() != 3 || rows.iter().any(|r| r.len() != 3) {
        return Err(PyValueError::new_err(
            "cell must be a 3x3 array of lattice vectors in Angstrom",
        ));
    }
    let v = |i: usize| Vec3::new(rows[i][0], rows[i][1], rows[i][2]) * ANGSTROM_TO_BOHR;
    let c = Cell::new(v(0), v(1), v(2)).with_pbc([pbc.0, pbc.1, pbc.2]);
    if c.dimensionality() == 0 {
        return Err(PyValueError::new_err(
            "a cell was given but pbc is False in every direction; pass cell=None \
             for a molecule",
        ));
    }
    Ok(Some(c.completed().map_err(err)?))
}

/// [`parse_cell`] for the entry points that *require* a cell.
///
/// Returning [`Cell`] rather than `Option<Cell>` is the point: `parse_cell(Some(..))` can only
/// yield `Some` or an error, but saying so with `.expect()` puts a panic on a path reachable from
/// Python. Encoding it in the return type removes the panic instead of documenting it.
pub(crate) fn parse_cell_required(cell: Vec<Vec<f64>>, pbc: (bool, bool, bool)) -> PyResult<Cell> {
    parse_cell(Some(cell), pbc)?.ok_or_else(|| {
        PyValueError::new_err("this calculation requires lattice vectors, but no cell was given")
    })
}

fn parse_charged(s: &str) -> PyResult<ChargedCellCorrection> {
    match s.to_ascii_lowercase().replace('_', "-").as_str() {
        "background" | "" => Ok(ChargedCellCorrection::Background),
        "makov-payne" | "makovpayne" => Ok(ChargedCellCorrection::MakovPayne),
        "none" | "forbid" => Ok(ChargedCellCorrection::Forbid),
        other => Err(PyValueError::new_err(format!(
            "charged_cell must be 'background', 'makov-payne' or 'none' (got {other:?})"
        ))),
    }
}

fn parse_smearing(smearing: Option<&str>, width_ev: f64) -> PyResult<Smearing> {
    match smearing.unwrap_or("").to_ascii_lowercase().as_str() {
        "" if width_ev != 0.01 => Err(PyValueError::new_err(
            "smearing_width_ev is the width of a smearing that was asked for: set `smearing` too",
        )),
        "" => Ok(Smearing::default()),
        "none" | "sharp" => Ok(Smearing::None),
        "fermi-dirac" | "fermi" | "fd" => Ok(Smearing::FermiDirac { width_ev }),
        "gaussian" | "gauss" => Ok(Smearing::Gaussian { width_ev }),
        other => Err(PyValueError::new_err(format!(
            "smearing must be 'none', 'fermi-dirac' or 'gaussian' (got {other:?})"
        ))),
    }
}

/// Read divide-and-conquer settings from a dict, falling back to the defaults
/// for anything not given.
pub(crate) fn parse_dc(dc: Option<&Bound<'_, PyDict>>) -> PyResult<Option<DcOptions>> {
    let Some(d) = dc else { return Ok(None) };
    let mut o = DcOptions::default();
    for (key, value) in d.iter() {
        let name: String = key.extract()?;
        match name.as_str() {
            "core_size" => o.core_size = value.extract()?,
            "buffer_radius" => o.buffer_radius = value.extract()?,
            "integral_cutoff" => o.integral_cutoff = value.extract()?,
            "far_field_theta" => o.far_field_theta = value.extract()?,
            "fermi_width_ev" => o.fermi_width_ev = value.extract()?,
            "damping" => o.damping = value.extract()?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown divide-and-conquer option {other:?}; expected one of \
                     core_size, buffer_radius, integral_cutoff, far_field_theta, \
                     fermi_width_ev, damping"
                )))
            }
        }
    }
    Ok(Some(o))
}

/// The molecular SCF settings a periodic entry point runs under, including the `scf` dict.
///
/// The dict used to be unreachable from every periodic entry point: they all called
/// `options_pub`, which is `options(..., None)`, so `max_scf`, `e_tol`, `level_shift_ev`,
/// `damping`, `hessian_memory_mb` and `h4_smoothing` could be set on `calculate(cell=…)` and on
/// nothing else. The asymmetry was undocumented and there was no reason for it — the periodic
/// engines run the same SCF.
fn periodic_scf_options(
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Pm6Options> {
    crate::python::apply_scf_options(
        crate::python::options_pub(
            charge,
            multiplicity,
            crate::python::parse_reference_pub(reference)?,
            crate::python::parse_variant_pub(method)?,
        ),
        scf,
    )
}

/// Build the k-point options for a periodic run.
pub(crate) fn kpoint_options(
    molecule: &Molecule,
    cell: &Cell,
    scf: Pm6Options,
    kpts: Option<Vec<usize>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
) -> PyResult<KpointOptions> {
    cell.check_atoms(molecule).map_err(err)?;
    let grid = match kpts {
        // Never Γ alone where that is not enough: a primitive cell needs the zone.
        None => crate::pbc::kpoints::automatic_mesh(
            molecule,
            cell,
            crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
        ),
        Some(k) if k.len() == 3 => [k[0].max(1), k[1].max(1), k[2].max(1)],
        Some(_) => {
            return Err(PyValueError::new_err(
                "kpts must be a sequence of three integers",
            ))
        }
    };
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, grid, true));
    o.scf = scf;
    o.smearing = parse_smearing(smearing, smearing_width_ev)?;
    o.electrostatics.charged = parse_charged(charged_cell)?;
    o.allow_undersampled_cell = allow_undersampled_cell;
    Ok(o)
}

/// Run `calculation` on the mesh of `options`, and where the caller named none on a denser one as
/// long as it turns out too coarse.
fn on_a_mesh<T: Send>(
    py: Python<'_>,
    automatic: bool,
    cell: &Cell,
    options: &mut KpointOptions,
    calculation: impl Fn(&KpointOptions) -> crate::error::Result<T> + Send + Sync,
) -> PyResult<T> {
    run(py, || loop {
        let out = calculation(options);
        let next = match &out {
            Err(e) if automatic => {
                crate::pbc::kscf::denser_mesh(cell, options.mesh.grid, options.integral_cutoff, e)
            }
            _ => None,
        };
        match next {
            Some(grid) => options.mesh = KMesh::monkhorst_pack(cell, grid, true),
            None => return out,
        }
    })
}

/// Everything the bindings might want to report, from whichever engine ran.
pub(crate) struct Computed {
    pub energy_ev: f64,
    /// `∂E/∂R` in eV/Bohr.
    pub gradient: Vec<Vec3>,
    /// `∂E/∂ε / V` in eV/Bohr³, for periodic runs.
    pub stress: Option<Mat3>,
    pub charges: Vec<f64>,
    /// Absent for periodic systems, where ΔH_f is not defined.
    pub heat_of_formation_kcal: Option<f64>,
    /// Dipole (Debye), molecular engines only.
    ///
    /// `None` for a periodic cell, where the dipole depends on the surface termination and so is
    /// not a property of the cell. Reported here rather than left to a second `single_point`
    /// call: the ASE calculator used to run the whole SCF twice for this one vector.
    pub dipole_debye: Option<[f64; 3]>,
    pub homo_ev: Option<f64>,
    pub lumo_ev: Option<f64>,
    pub fermi_ev: Option<f64>,
    /// The gap, in eV, as the engine that ran defines it.
    ///
    /// Not derived here from `homo_ev`/`lumo_ev`: for a zone-sampled cell those are the band
    /// edges over the whole mesh and the engine already knows whether a gap exists at all — a
    /// smeared metal has none, and `None` says so where a subtraction would invent a small
    /// positive number. `None` also for divide-and-conquer, which reports a common chemical
    /// potential rather than band edges.
    pub band_gap_ev: Option<f64>,
    /// `energy_ev` divided by the atom count.
    ///
    /// Trivial arithmetic, and carried anyway: it is the form a periodic energy is almost
    /// always compared in, and leaving every caller to divide invites each of them to disagree
    /// about what the atom count is for a supercell.
    pub energy_per_atom_ev: f64,
    /// `−T·S` from the occupation broadening (eV), periodic engines only.
    ///
    /// `None` where there is no broadening to have an entropy — the molecular engines, and
    /// divide-and-conquer, which fills from a bisected chemical potential without a smeared
    /// functional. It is separate from [`Computed::energy_ev`] because the two are different
    /// quantities: `E` is what the Hamiltonian gives, `F = E − TS` is what the SCF minimises
    /// and what the analytic gradient and stress are derivatives of. Reporting only `E` and
    /// calling it the free energy — which is what this boundary used to do — hands an ASE
    /// optimizer a potential that does not match its forces.
    pub entropy_ev: Option<f64>,
    /// `E₀ = E + ½(−T·S)`, the usual extrapolation back to zero broadening.
    pub energy_zero_broadening_ev: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub unrestricted: bool,
    /// `⟨S²⟩` and its value for a pure spin state, of an unrestricted molecule.
    pub spin_squared: Option<(f64, f64)>,
    pub engine: &'static str,
    /// Divide-and-conquer diagnostics, when that path ran.
    pub subsystems: Option<usize>,
    pub largest_region: Option<usize>,
    /// The physical-validity report for this result.
    ///
    /// Carried on `Computed` so that **every** engine produces one and the binding layer has
    /// nothing to decide. `single_point` has run these checks since 0.2.1 while `calculate` —
    /// the entry point the ASE calculator actually uses, and so the one most results come
    /// through — ran none at all, which inverts the design note in `crate::sanity`: a guardrail
    /// is only worth having on the path people take.
    pub sanity: crate::sanity::SanityReport,
}

/// Run whichever engine the arguments select, with gradients if asked.
#[allow(clippy::too_many_arguments)]
/// A periodic run is a cell **and** the sampling to use with it, and whether that is automatic.
///
/// One argument rather than two `Option`s, because "cell without k-point options" is not a state
/// this function can do anything with: it used to be an `expect()` in both periodic arms.
pub(crate) type Periodic = (Cell, KpointOptions, bool);

pub(crate) fn compute(
    py: Python<'_>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: Pm6Options,
    periodic: Option<Periodic>,
    dc: Option<DcOptions>,
    want_gradient: bool,
) -> PyResult<Computed> {
    // The geometry check is worth running before anything else even though the result checks
    // repeat it: a coincident pair makes the two-centre integrals diverge, so the SCF fails
    // without ever having had a chance, and `ScfNotConverged` reports only how far from
    // tolerance it stopped — never that the geometry was the reason. This already knows why.
    let limits = crate::sanity::SanityLimits::default();
    match (periodic, dc) {
        (None, None) => {
            if want_gradient {
                let g = run(py, || closed_form_gradient(molecule, params, &scf))?;
                let sanity =
                    crate::sanity::check_molecular(molecule, params, &scf, &g.scf, &limits)
                        .map_err(err)?;
                Ok(Computed {
                    energy_ev: g.energy_ev,
                    gradient: g.gradient,
                    stress: None,
                    charges: g.scf.charges.clone(),
                    heat_of_formation_kcal: Some(g.scf.heat_of_formation_kcal),
                    dipole_debye: Some(g.scf.dipole_debye.to_array()),
                    homo_ev: g.scf.homo_ev,
                    lumo_ev: g.scf.lumo_ev,
                    fermi_ev: None,
                    band_gap_ev: gap_of(g.scf.homo_ev, g.scf.lumo_ev),
                    energy_per_atom_ev: g.energy_ev / molecule.atoms.len().max(1) as f64,
                    entropy_ev: None,
                    energy_zero_broadening_ev: None,
                    iterations: g.scf.iterations,
                    converged: g.scf.converged,
                    unrestricted: g.scf.unrestricted,
                    spin_squared: g.scf.spin_squared.zip(g.scf.spin_squared_exact),
                    engine: "molecular",
                    subsystems: None,
                    largest_region: None,
                    sanity,
                })
            } else {
                let r = run(py, || run_pm6(molecule, params, &scf))?;
                let sanity = crate::sanity::check_molecular(molecule, params, &scf, &r, &limits)
                    .map_err(err)?;
                Ok(Computed {
                    energy_ev: r.total_ev,
                    gradient: Vec::new(),
                    stress: None,
                    charges: r.charges.clone(),
                    heat_of_formation_kcal: Some(r.heat_of_formation_kcal),
                    dipole_debye: Some(r.dipole_debye.to_array()),
                    homo_ev: r.homo_ev,
                    lumo_ev: r.lumo_ev,
                    fermi_ev: None,
                    band_gap_ev: gap_of(r.homo_ev, r.lumo_ev),
                    energy_per_atom_ev: r.total_ev / molecule.atoms.len().max(1) as f64,
                    entropy_ev: None,
                    energy_zero_broadening_ev: None,
                    iterations: r.iterations,
                    converged: r.converged,
                    unrestricted: r.unrestricted,
                    spin_squared: r.spin_squared.zip(r.spin_squared_exact),
                    engine: "molecular",
                    subsystems: None,
                    largest_region: None,
                    sanity,
                })
            }
        }
        (None, Some(d)) => {
            let (r, gradient) = if want_gradient {
                let g = run(py, || dc_gradient(molecule, params, &scf, &d))?;
                (g.scf, g.gradient)
            } else {
                (
                    run(py, || run_pm6_dc(molecule, params, &scf, &d))?,
                    Vec::new(),
                )
            };
            Ok(Computed {
                energy_ev: r.total_ev,
                gradient,
                stress: None,
                charges: r.charges.clone(),
                heat_of_formation_kcal: Some(r.heat_of_formation_kcal),
                // Divide-and-conquer is a molecular engine, so the dipole is defined. It is
                // computed from the DC density with the same operator the dense path uses,
                // rather than being reported as absent or — worse — silently taken from a
                // separate dense calculation.
                dipole_debye: Some(dc_dipole(molecule, params, &r.density, &r.charges)?),
                homo_ev: None,
                lumo_ev: None,
                fermi_ev: Some(r.fermi_ev),
                // No band edges to take a gap between: the common-level search gives one
                // chemical potential, not a HOMO and a LUMO.
                band_gap_ev: None,
                energy_per_atom_ev: r.total_ev / molecule.atoms.len().max(1) as f64,
                // Divide-and-conquer bisects a common chemical potential rather than
                // minimising a smeared functional, so there is no `−TS` to report.
                entropy_ev: None,
                energy_zero_broadening_ev: None,
                iterations: r.iterations,
                converged: r.converged,
                unrestricted: r.unrestricted,
                spin_squared: None,
                engine: "divide-and-conquer",
                subsystems: Some(r.subsystems),
                largest_region: Some(r.largest_region),
                // Geometry only: `check_molecular` wants a dense `Pm6Result`, and the checks it
                // adds on top — the trace of the density against the electron count, the
                // per-atom populations — are statements about a matrix divide-and-conquer never
                // forms. Reporting the checks that *do* apply is better than reporting none,
                // and better than pretending the rest were run.
                sanity: {
                    let mut report = crate::sanity::check_geometry(molecule, &limits);
                    let part = crate::dc::partition(molecule, &d);
                    let divided = !crate::dc::undivided(&part, molecule.atoms.len());
                    if divided {
                        report.note_divided();
                    }
                    report
                },
            })
        }
        (Some((c, mut o, automatic)), None) => {
            if want_gradient {
                let g = on_a_mesh(py, automatic, &c, &mut o, |o| {
                    kpoint_gradient(molecule, params, &c, o)
                })?;
                periodic_result(
                    molecule,
                    params,
                    &c,
                    &o,
                    g.scf,
                    g.gradient,
                    Some(g.stress),
                    "k-points",
                )
            } else {
                let r = on_a_mesh(py, automatic, &c, &mut o, |o| {
                    run_pm6_kpoints(molecule, params, &c, o)
                })?;
                periodic_result(molecule, params, &c, &o, r, Vec::new(), None, "k-points")
            }
        }
        (Some((c, o, _)), Some(d)) => {
            if want_gradient {
                let g = run(py, || dc_periodic_gradient(molecule, params, &c, &o, &d))?;
                let mut out = periodic_result(
                    molecule,
                    params,
                    &c,
                    &o,
                    g.scf,
                    g.gradient,
                    Some(g.stress),
                    "divide-and-conquer PBC",
                )?;
                out.subsystems = Some(crate::dc::partition(molecule, &d).len());
                out.sanity.note_divided();
                Ok(out)
            } else {
                let r = run(py, || run_pm6_dc_periodic(molecule, params, &c, &o, &d))?;
                let subs = r.subsystems;
                let largest = r.largest_region;
                let mut out = periodic_result(
                    molecule,
                    params,
                    &c,
                    &o,
                    r.scf,
                    Vec::new(),
                    None,
                    "divide-and-conquer PBC",
                )?;
                out.subsystems = Some(subs);
                out.largest_region = Some(largest);
                out.sanity.note_divided();
                Ok(out)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn periodic_result(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    r: crate::pbc::kscf::KpointResult,
    gradient: Vec<Vec3>,
    stress: Option<Mat3>,
    engine: &'static str,
) -> PyResult<Computed> {
    let limits = crate::sanity::SanityLimits::default();
    let mut sanity =
        crate::sanity::check_periodic(molecule, params, options, &r, &limits).map_err(err)?;
    if engine == "k-points" {
        sanity
            .check_shared_electrons(molecule, params, cell, options, &r)
            .map_err(err)?;
    }
    Ok(Computed {
        energy_ev: r.total_ev,
        gradient,
        stress,
        charges: r.charges.clone(),
        // ΔH_f is a molecular quantity: it is referenced to isolated atoms and
        // to experimental atomic heats, neither of which has a per-cell meaning.
        // Reporting `None` says that, where reporting a number would not.
        heat_of_formation_kcal: None,
        // Likewise the dipole: for a periodic cell it depends on where the surface is cut, so
        // it is not a property of the cell and `None` is the only honest answer.
        dipole_debye: None,
        homo_ev: r.homo_ev,
        lumo_ev: r.lumo_ev,
        fermi_ev: Some(r.fermi_ev),
        band_gap_ev: r.band_gap_ev,
        energy_per_atom_ev: r.energy_per_atom_ev,
        entropy_ev: Some(r.entropy_ev),
        energy_zero_broadening_ev: Some(r.energy_zero_broadening_ev),
        iterations: r.iterations,
        converged: r.converged,
        unrestricted: r.unrestricted,
        spin_squared: None,
        engine,
        subsystems: None,
        largest_region: None,
        sanity,
    })
}

/// Analytic Hessian of a periodic cell, at `q = 0`.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, pbc=(true, true, true), kpts=None, charge=0.0,
    multiplicity=1, reference="auto", method="pm6", smearing=None, smearing_width_ev=0.01,
    charged_cell="background", allow_undersampled_cell=false, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn periodic_hessian(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    kpts: Option<Vec<usize>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let automatic = kpts.is_none();
    let mut kopts = kpoint_options(
        &mol,
        &c,
        scf,
        kpts,
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;
    // One entry point for both: the k-point routine reduces to the Γ one on a 1x1x1 mesh, so
    // routing by mesh size here would be two code paths agreeing by inspection.
    let h = on_a_mesh(py, automatic, &c, &mut kopts, |o| {
        crate::pbc::hessian::kpoint_hessian(&mol, &params, &c, o)
    })?;

    let n = h.hessian.rows;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| h.hessian[(i, j)]).collect())
        .collect();
    let d = PyDict::new(py);
    d.set_item("hessian_ev_per_bohr2", rows)?;
    d.set_item(
        "hessian_hartree_per_bohr2",
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| h.hessian[(i, j)] * EV_TO_HARTREE)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>(),
    )?;
    d.set_item("ndof", n)?;
    d.set_item("energy_ev", h.scf.total_ev)?;
    d.set_item("converged", h.scf.converged)?;
    Ok(d.into())
}

/// The dipole of a divide-and-conquer solution, in Debye.
///
/// Same operator as the dense path ([`crate::dipole`]); only the density differs.
fn dc_dipole(
    molecule: &Molecule,
    params: &Pm6Parameters,
    density: &crate::linalg::Matrix,
    charges: &[f64],
) -> PyResult<[f64; 3]> {
    let basis = crate::basis::Basis::build(molecule, params).map_err(err)?;
    let mu = crate::dipole::dipole_au(molecule, params, &basis, density, charges)
        .and_then(|mu| crate::dipole::about_centre_of_mass(molecule, params, mu, charges))
        .map_err(err)?;
    Ok((mu * crate::constants::AU_DIPOLE_TO_DEBYE).to_array())
}

/// Fill a dict with the fields every engine reports.
pub(crate) fn fill_common(d: &Bound<'_, PyDict>, c: &Computed) -> PyResult<()> {
    d.set_item("energy_hartree", c.energy_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", c.energy_ev)?;
    // **Electronic** entropy and free energy, and named so.
    //
    // This is the Mermin finite-temperature functional of the *electrons*: `S` is the entropy
    // of the fractional orbital occupations produced by the smearing, and
    // `F_el = E_el − T·S_el` is what the k-point SCF minimises and what its analytic gradient
    // and stress are derivatives of.
    //
    // It is a different quantity from `vibrational_free_energy_ev`, which `phonons` reports:
    // that one is the harmonic free energy of the *nuclei*, summed over phonon modes at a
    // temperature. The two are independent contributions to a thermodynamic total and must not
    // be added up by accident, which a shared name would invite — hence the prefixes.
    //
    // `electronic_entropy_ev` is `None` where there is no broadening to have an entropy, which
    // says something a `0.0` would not. The two derived energies are always numbers, because
    // without smearing they simply coincide with `E` — so a caller never has to branch on
    // whether smearing was on to know which quantity it is holding.
    d.set_item("electronic_entropy_ev", c.entropy_ev)?;
    d.set_item(
        "electronic_free_energy_ev",
        c.energy_ev + c.entropy_ev.unwrap_or(0.0),
    )?;
    d.set_item(
        "energy_zero_broadening_ev",
        c.energy_zero_broadening_ev.unwrap_or(c.energy_ev),
    )?;
    d.set_item("heat_of_formation_kcal", c.heat_of_formation_kcal)?;
    d.set_item("charges", c.charges.clone())?;
    d.set_item("dipole_debye", c.dipole_debye)?;
    d.set_item("homo_ev", c.homo_ev)?;
    d.set_item("lumo_ev", c.lumo_ev)?;
    d.set_item("fermi_ev", c.fermi_ev)?;
    d.set_item("band_gap_ev", c.band_gap_ev)?;
    d.set_item("energy_per_atom_ev", c.energy_per_atom_ev)?;
    d.set_item("iterations", c.iterations)?;
    d.set_item("converged", c.converged)?;
    d.set_item("unrestricted", c.unrestricted)?;
    if let Some((s2, exact)) = c.spin_squared {
        d.set_item("spin_squared", s2)?;
        d.set_item("spin_squared_exact", exact)?;
        d.set_item("spin_contamination", s2 - exact)?;
    }
    d.set_item("engine", c.engine)?;
    if let Some(s) = c.subsystems {
        d.set_item("subsystems", s)?;
    }
    if let Some(s) = c.largest_region {
        d.set_item("largest_region", s)?;
    }
    Ok(())
}

/// `LUMO − HOMO`, when both exist and the result is not negative.
///
/// A negative difference would mean the two came from different states, so it is reported as
/// no gap rather than as a negative one.
fn gap_of(homo: Option<f64>, lumo: Option<f64>) -> Option<f64> {
    match (homo, lumo) {
        (Some(h), Some(l)) if l >= h => Some(l - h),
        _ => None,
    }
}

/// `∂E/∂R` as `[[f64; 3]]` in eV/Å.
pub(crate) fn gradient_ev_per_angstrom(g: &[Vec3]) -> Vec<[f64; 3]> {
    g.iter()
        .map(|v| {
            [
                v.x * ANGSTROM_TO_BOHR,
                v.y * ANGSTROM_TO_BOHR,
                v.z * ANGSTROM_TO_BOHR,
            ]
        })
        .collect()
}

/// Stress as the six Voigt components in eV/Å³, ASE's order and units.
///
/// ASE wants `xx, yy, zz, yz, xz, xy`; the native tensor is in eV/Bohr³, so the
/// conversion is one factor of `Bohr³ per Å³`.
pub(crate) fn stress_voigt_ev_per_angstrom3(s: &Mat3) -> [f64; 6] {
    let f = 1.0 / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
    let at = |i: usize, j: usize| s.row(i).get(j) * f;
    [
        at(0, 0),
        at(1, 1),
        at(2, 2),
        0.5 * (at(1, 2) + at(2, 1)),
        0.5 * (at(0, 2) + at(2, 0)),
        0.5 * (at(0, 1) + at(1, 0)),
    ]
}

// ---------------------------------------------------------------------------
// Exported functions
// ---------------------------------------------------------------------------

/// Analytic stress of a periodic system, as the six Voigt components in eV/Å³.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, pbc=(true, true, true), charge=0.0, multiplicity=1,
    reference="auto", method="pm6", kpts=None, smearing=None, smearing_width_ev=0.01,
    charged_cell="background", allow_undersampled_cell=false, dc=None, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn stress(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    kpts: Option<Vec<usize>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    dc: Option<&Bound<'_, PyDict>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let automatic = kpts.is_none();
    let kopts = kpoint_options(
        &mol,
        &c,
        scf.clone(),
        kpts,
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;
    let out = compute(
        py,
        &mol,
        &params,
        scf,
        Some((c, kopts, automatic)),
        parse_dc(dc)?,
        true,
    )?;
    let s = out
        .stress
        .ok_or_else(|| PyValueError::new_err("no stress available for this system"))?;
    let d = PyDict::new(py);
    fill_common(&d, &out)?;
    d.set_item(
        "stress_voigt_ev_per_angstrom3",
        stress_voigt_ev_per_angstrom3(&s),
    )?;
    d.set_item(
        "stress_ev_per_bohr3",
        [
            [s.row(0).x, s.row(0).y, s.row(0).z],
            [s.row(1).x, s.row(1).y, s.row(1).z],
            [s.row(2).x, s.row(2).y, s.row(2).z],
        ],
    )?;
    d.set_item("forces_ev_per_angstrom", {
        let neg: Vec<Vec3> = out.gradient.iter().map(|v| *v * -1.0).collect();
        gradient_ev_per_angstrom(&neg)
    })?;
    Ok(d.into())
}

/// Relax a periodic system: ions, lattice, or both.
///
/// `relax` is `"ions"` (the default — the lattice is held fixed), `"cell"` or `"all"`.
/// `cell_mask` selects which of the six Voigt strain components may move, in ASE's
/// `xx yy zz yz xz xy` order; a non-periodic axis is masked off regardless.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, pbc=(true, true, true), relax="ions", cell_mask=None,
    charge=0.0, multiplicity=1, reference="auto", method="pm6", kpts=None,
    smearing=None, smearing_width_ev=0.01, charged_cell="background",
    allow_undersampled_cell=false, max_iter=200, fmax=1.0e-3, smax=1.0e-5, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn relax_cell(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    relax: &str,
    cell_mask: Option<Vec<bool>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    kpts: Option<Vec<usize>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    max_iter: usize,
    fmax: f64,
    smax: f64,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    use crate::pbc::relax::{relax_periodic, RelaxMode, RelaxOptions};

    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf_opts = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let automatic = kpts.is_none();
    let mut kopts = kpoint_options(
        &mol,
        &c,
        scf_opts,
        kpts,
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;
    let mode = match relax.to_ascii_lowercase().as_str() {
        "ions" | "atoms" | "positions" => RelaxMode::Ions,
        "cell" | "lattice" => RelaxMode::Cell,
        "all" | "both" => RelaxMode::All,
        other => {
            return Err(PyValueError::new_err(format!(
                "relax must be 'ions', 'cell' or 'all', got {other:?}"
            )))
        }
    };
    let mut mask = [true; 6];
    if let Some(m) = cell_mask {
        if m.len() != 6 {
            return Err(PyValueError::new_err(
                "cell_mask takes six flags, in Voigt order xx yy zz yz xz xy",
            ));
        }
        mask.copy_from_slice(&m);
    }
    let opts = RelaxOptions {
        mode,
        max_iter,
        fmax,
        smax,
        history: 8,
        cell_mask: mask,
    };
    let out = on_a_mesh(py, automatic, &c, &mut kopts, |o| {
        relax_periodic(&mol, &params, &c, o, &opts)
    })?;

    let coords: Vec<[f64; 3]> = out
        .molecule
        .atoms
        .iter()
        .map(|a| {
            let p = a.position * BOHR_TO_ANGSTROM;
            [p.x, p.y, p.z]
        })
        .collect();
    let v = out.cell.vectors;
    let d = PyDict::new(py);
    d.set_item("positions_angstrom", coords)?;
    d.set_item(
        "cell_angstrom",
        [
            [
                v.col[0].x * BOHR_TO_ANGSTROM,
                v.col[0].y * BOHR_TO_ANGSTROM,
                v.col[0].z * BOHR_TO_ANGSTROM,
            ],
            [
                v.col[1].x * BOHR_TO_ANGSTROM,
                v.col[1].y * BOHR_TO_ANGSTROM,
                v.col[1].z * BOHR_TO_ANGSTROM,
            ],
            [
                v.col[2].x * BOHR_TO_ANGSTROM,
                v.col[2].y * BOHR_TO_ANGSTROM,
                v.col[2].z * BOHR_TO_ANGSTROM,
            ],
        ],
    )?;
    d.set_item("energy_ev", out.scf.total_ev)?;
    d.set_item("energy_hartree", out.scf.total_ev * EV_TO_HARTREE)?;
    d.set_item("energy_per_atom_ev", out.scf.energy_per_atom_ev)?;
    d.set_item("converged", out.converged)?;
    d.set_item("iterations", out.iterations)?;
    // eV/Bohr and eV/Bohr³ internally; report the boundary units the rest of the API uses.
    d.set_item(
        "max_force_ev_per_angstrom",
        out.max_force / BOHR_TO_ANGSTROM,
    )?;
    d.set_item("max_stress_ev_per_angstrom3", {
        let f = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        out.max_stress / f
    })?;
    d.set_item("stress_voigt_ev_per_angstrom3", {
        let f = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        out.stress_voigt.map(|s| s / f)
    })?;
    // Not a warning that can be ignored: the periodic energy has a step in it wherever a
    // shell of images crosses the integral cutoff, and this says the relaxation walked over
    // one. See `pm6_rs::pbc::relax`.
    d.set_item("cutoff_shell_crossed", out.cutoff_shell_crossed)?;
    d.set_item("kpts_needed", out.mesh_needed)?;
    Ok(d.into())
}

/// Phonons of a periodic system from supercell force constants.
///
/// Returns frequencies at each requested `q` (fractional reciprocal
/// coordinates), in cm⁻¹, plus the thermodynamic quantities that follow.
///
/// `eigenvectors=True` adds the mass-weighted polarization vectors — what each mode actually
/// moves — as `eigenvectors_real` / `eigenvectors_imag`, one **column** per mode, matching the
/// convention `phonons_dfpt` uses. They are off by default because they are `3N × 3N` per `q`
/// and most callers want a spectrum; before 0.2.6 there was no way to ask for them at all on
/// this route, so animating a supercell phonon meant going through `phonons_dfpt` or rebuilding
/// the dynamical matrix by hand.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, pbc=(true, true, true), supercell=(2, 2, 2),
    qpoints=None, charge=0.0, multiplicity=1, reference="auto", method="pm6",
    kpts=None, displacement_bohr=0.01, temperature_k=298.15,
    allow_undersampled_cell=false, eigenvectors=false, scf=None,
    smearing=None, smearing_width_ev=0.01, charged_cell="background"
))]
#[allow(clippy::too_many_arguments)]
pub fn phonons(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    supercell: (usize, usize, usize),
    qpoints: Option<Vec<Vec<f64>>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    kpts: Option<Vec<usize>>,
    displacement_bohr: f64,
    temperature_k: f64,
    allow_undersampled_cell: bool,
    eigenvectors: bool,
    scf: Option<&Bound<'_, PyDict>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let n_rep = [
        if c.pbc[0] { supercell.0.max(1) } else { 1 },
        if c.pbc[1] { supercell.1.max(1) } else { 1 },
        if c.pbc[2] { supercell.2.max(1) } else { 1 },
    ];
    parse_smearing(smearing, smearing_width_ev)?;
    // The supercell sets the range of Φ(T); the zone sampling sets how well the
    // electronic structure is converged at each displacement. They are separate
    // choices. If the caller named a k-mesh, fold it onto the supercell and use
    // it — otherwise a small primitive cell would need a supercell big enough to
    // make Γ legitimate, which is a much more expensive way to get the same Φ.
    let sc_cell = Cell::new(
        c.vector(0) * n_rep[0] as f64,
        c.vector(1) * n_rep[1] as f64,
        c.vector(2) * n_rep[2] as f64,
    )
    .with_pbc(c.pbc);
    let sampling = match &kpts {
        Some(g) if g.len() != 3 => {
            return Err(PyValueError::new_err(
                "kpts must be a sequence of three integers",
            ))
        }
        // Fractional occupations exist only in the zone-sampled SCF, so asking for a smearing
        // goes there too, with the one k-point.
        named if smearing.is_some() || named.iter().flatten().any(|&n| n > 1) => {
            let g = named.clone().unwrap_or_else(|| vec![1; 3]);
            let grid = [g[0].max(1), g[1].max(1), g[2].max(1)];
            let mut base = KpointOptions::new(KMesh::gamma());
            base.scf = scf.clone();
            base.allow_undersampled_cell = allow_undersampled_cell;
            base.smearing = parse_smearing(smearing, smearing_width_ev)?;
            base.electrostatics.charged = parse_charged(charged_cell)?;
            crate::pbc::phonon::PhononSampling::from_primitive_mesh(
                &base, &sc_cell, grid, n_rep, true,
            )
        }
        _ => {
            crate::pbc::phonon::PhononSampling::Gamma(Box::new(crate::pbc::scf::PeriodicOptions {
                scf: scf.clone(),
                // The supercell phonon path samples the *supercell* at Gamma, which is only
                // valid when that supercell clears the integral cutoff. Honour the caller's
                // override here too, or the flag would work on one periodic entry point and
                // silently not on another.
                allow_undersampled_cell,
                electrostatics: crate::repulsion::PeriodicElectrostatics {
                    charged: parse_charged(charged_cell)?,
                    ..Default::default()
                },
                ..crate::pbc::scf::PeriodicOptions::default()
            }))
        }
    };
    let fc = run(py, || {
        crate::pbc::phonon::force_constants_sampled(
            &mol,
            &params,
            &c,
            &sampling,
            n_rep,
            displacement_bohr,
        )
    })?;
    // Thermodynamics need a q-mesh, not a single point: the zero-point energy is
    // an integral over the zone, and taking it at Γ alone would miss every
    // branch's dispersion.
    let qmesh = match &kpts {
        Some(k) if k.len() == 3 => {
            KMesh::monkhorst_pack(&c, [k[0].max(1), k[1].max(1), k[2].max(1)], true)
        }
        _ => KMesh::monkhorst_pack(&c, [4, 4, 4], true),
    };

    let qs = qpoints.unwrap_or_else(|| vec![vec![0.0, 0.0, 0.0]]);
    let mut freqs = Vec::with_capacity(qs.len());
    let mut vecs_re: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut vecs_im: Vec<Vec<Vec<f64>>> = Vec::new();
    for q in &qs {
        if q.len() != 3 {
            return Err(PyValueError::new_err(
                "each q point must have three fractional components",
            ));
        }
        let modes = run(py, || fc.modes([q[0], q[1], q[2]]))?;
        freqs.push(modes.frequencies_cm);
        if eigenvectors {
            let (vre, vim) = modes.vectors;
            let n = vre.rows;
            let rows = |m: &crate::linalg::Matrix| -> Vec<Vec<f64>> {
                (0..n)
                    .map(|i| (0..n).map(|j| m[(i, j)]).collect())
                    .collect()
            };
            vecs_re.push(rows(&vre));
            vecs_im.push(rows(&vim));
        }
    }

    let d = PyDict::new(py);
    d.set_item("qpoints", qs)?;
    d.set_item("frequencies_cm", freqs)?;
    if eigenvectors {
        d.set_item("eigenvectors_real", vecs_re)?;
        d.set_item("eigenvectors_imag", vecs_im)?;
    }
    d.set_item(
        "acoustic_residual_cm",
        run(py, || crate::pbc::phonon::acoustic_residual_cm(&fc))?,
    )?;
    // How far the force constants have decayed at the supercell boundary. Small
    // means the interpolation between commensurate q is trustworthy; near 1
    // means the supercell is too small and the branches between them are not.
    d.set_item("decay_ratio", fc.decay_ratio())?;
    let (zero_point, skipped) = run(py, || {
        crate::pbc::phonon::zero_point_energy_reported(&fc, &qmesh)
    })?;
    d.set_item("zero_point_energy_ev", zero_point)?;
    // An imaginary mode has no such energies, and is left out of both sums.
    d.set_item("n_imaginary_skipped", skipped.count)?;
    d.set_item("lowest_imaginary_cm", skipped.worst_cm)?;
    d.set_item(
        "vibrational_free_energy_ev",
        run(py, || {
            crate::pbc::phonon::vibrational_free_energy(&fc, &qmesh, temperature_k)
        })?,
    )?;
    d.set_item("temperature_k", temperature_k)?;
    d.set_item("qmesh", [qmesh.grid[0], qmesh.grid[1], qmesh.grid[2]])?;
    Ok(d.into())
}

/// Electronic band structure along a path of k points (fractional coordinates).
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, path, pbc=(true, true, true), charge=0.0,
    multiplicity=1, reference="auto", method="pm6", kpts=None, smearing=None,
    smearing_width_ev=0.01, charged_cell="background", allow_undersampled_cell=false, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn band_structure(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    path: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    kpts: Option<Vec<usize>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let automatic = kpts.is_none();
    let mut kopts = kpoint_options(
        &mol,
        &c,
        scf,
        kpts,
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;
    let frac: Vec<[f64; 3]> = path
        .iter()
        .map(|q| {
            if q.len() == 3 {
                Ok([q[0], q[1], q[2]])
            } else {
                Err(PyValueError::new_err(
                    "each path point must have three fractional components",
                ))
            }
        })
        .collect::<PyResult<_>>()?;
    let bands = on_a_mesh(py, automatic, &c, &mut kopts, |o| {
        crate::pbc::kscf::bands_along_path(&mol, &params, &c, o, &frac)
    })?;
    let d = PyDict::new(py);
    d.set_item("path", path)?;
    d.set_item("bands_ev", bands.bands)?;
    if let Some(beta) = bands.bands_beta {
        d.set_item("bands_beta_ev", beta)?;
    }
    d.set_item("fermi_ev", bands.fermi_ev)?;
    d.set_item("band_gap_ev", bands.band_gap_ev)?;
    Ok(d.into())
}

/// Phonons at arbitrary `q` by perturbation theory.
///
/// The supercell route in [`phonons`] reaches every `q` from one set of force constants, but is
/// exact only at the `q` commensurate with the supercell and interpolates between them. This
/// computes `D(q)` at each requested `q` directly from the primitive cell, at a cost that does
/// not depend on `q`.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, qpoints, pbc=(true, true, true), kpts=None, charge=0.0,
    multiplicity=1, reference="auto", method="pm6", smearing=None, smearing_width_ev=0.01,
    charged_cell="background", allow_undersampled_cell=false, max_iterations=250, tolerance=1.0e-10, mixing=0.5,
    long_range="auto", eigenvectors=false, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn phonons_dfpt(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    qpoints: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    kpts: Option<Vec<usize>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    max_iterations: usize,
    tolerance: f64,
    mixing: f64,
    long_range: &str,
    eigenvectors: bool,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let grid = match &kpts {
        Some(k) if k.len() == 3 => [k[0].max(1), k[1].max(1), k[2].max(1)],
        Some(_) => {
            return Err(PyValueError::new_err(
                "kpts must be a sequence of three integers",
            ))
        }
        None => crate::pbc::kpoints::automatic_mesh(
            &mol,
            &c,
            crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
        ),
    };
    let automatic = kpts.is_none();
    let mut opts = kpoint_options(
        &mol,
        &c,
        scf,
        Some(grid.to_vec()),
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;
    let dfpt = crate::pbc::dfpt::DfptOptions {
        max_iterations,
        tolerance,
        mixing,
        long_range: match long_range.to_ascii_lowercase().as_str() {
            "auto" => crate::pbc::dfpt::LongRange::Auto,
            "require" => crate::pbc::dfpt::LongRange::Require,
            "off" | "none" => crate::pbc::dfpt::LongRange::Off,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown long_range '{other}'; expected one of: auto, require, off"
                )))
            }
        },
        // The response densities are the largest array the method can hold and the caller has
        // not asked for them here; `eigenvectors` is a different and much smaller request.
        keep_response: false,
    };

    // Validate every q before running anything: a malformed point at the end of a long list
    // should not cost a full dispersion first.
    for q in &qpoints {
        if q.len() != 3 {
            return Err(PyValueError::new_err(
                "each q point must be three fractional coordinates",
            ));
        }
    }
    if automatic {
        on_a_mesh(py, automatic, &c, &mut opts, |o| {
            run_pm6_kpoints(&mol, &params, &c, o)
        })?;
    }
    // Prepare once. The SCF, the pair list, the core and Fock blocks and the classical
    // correction Hessian are all q-independent; this loop used to rebuild every one of them per
    // q-point, which for a corrected variant meant repeating the slowest computation in the
    // library once per point of the dispersion curve.
    let ctx = run(py, || {
        crate::pbc::dfpt::DfptContext::prepare(&mol, &params, &c, &opts)
    })?;

    let out = PyList::empty(py);
    let mut all_converged = true;
    let mut worst_residual = 0.0_f64;
    for q in &qpoints {
        let r = run(py, || ctx.at_q([q[0], q[1], q[2]], &dfpt))?;
        all_converged &= r.converged;
        worst_residual = worst_residual.max(r.residual);
        let modes = run(py, || r.modes())?;
        let entry = PyDict::new(py);
        entry.set_item("q", vec![q[0], q[1], q[2]])?;
        // At the zone centre, how far the acoustic modes are from zero.
        //
        // Translational invariance puts them at exactly zero for **any** geometry, converged
        // or not, so this measures the approximations rather than the physics — and it is by
        // far the most sensitive thing in the result to an under-sampled k-mesh. Measured on
        // rocksalt NaCl: a 3x3x3 mesh on the conventional cell gives 139.6 cm^-1 and nine
        // imaginary modes, and a properly sampled primitive cell gives 0.000.
        //
        // The SCF's own under-sampling guard deliberately stops at a Gamma-only mesh, because
        // demanding that the Born-von Karman supercell clear the whole integral cutoff would
        // refuse a great deal of legitimate energy work. That is the right call for an energy
        // and the wrong one for a spectrum, so the spectrum reports its own residual instead of
        // the SCF refusing on its behalf.
        //
        // `None` away from Gamma, where there is no acoustic branch at zero to compare against.
        let at_gamma = q.iter().all(|x| x.abs() < 1.0e-12);
        let acoustic = at_gamma.then(|| {
            let mut f = modes.frequencies_cm.clone();
            f.sort_by(|a, b| {
                a.abs()
                    .partial_cmp(&b.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            f.iter().take(3).fold(0.0_f64, |m, v| m.max(v.abs()))
        });
        entry.set_item("acoustic_residual_cm", acoustic)?;
        entry.set_item("frequencies_cm", modes.frequencies_cm)?;
        entry.set_item("iterations", r.iterations)?;
        entry.set_item("converged", r.converged)?;
        if eigenvectors {
            // Mass-weighted polarization vectors, one **column** per mode, split into real and
            // imaginary parts. Complex because `D(q)` is Hermitian away from Γ: a travelling
            // wave carries a phase between atoms, and returning only the real part would
            // silently hand back a standing wave.
            let (vre, vim) = modes.vectors;
            let n = vre.rows;
            let as_rows = |m: &crate::linalg::Matrix| -> Vec<Vec<f64>> {
                (0..n)
                    .map(|i| (0..n).map(|j| m[(i, j)]).collect())
                    .collect()
            };
            entry.set_item("eigenvectors_real", as_rows(&vre))?;
            entry.set_item("eigenvectors_imag", as_rows(&vim))?;
        }
        // The sparsity actually achieved, so the scaling claim is checkable from a result
        // rather than taken on trust. See `SparseBare`.
        entry.set_item("bare_nonzeros", r.bare_nonzeros)?;
        entry.set_item("bare_dense_elements", r.bare_dense_elements)?;
        out.append(entry)?;
    }

    let d = PyDict::new(py);
    d.set_item("engine", "dfpt")?;
    d.set_item("modes", out)?;
    d.set_item("converged", all_converged)?;
    d.set_item("residual", worst_residual)?;
    Ok(d.into())
}

/// Periodic response properties: Born effective charges, the clamped-ion polarizability, and
/// the high-frequency dielectric tensor.
///
/// `properties` selects what to compute, because each costs a separate set of coupled-perturbed
/// solves and asking for all three when you wanted one is a threefold bill.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, cell, pbc=(true, true, true), kpts=None, charge=0.0,
    multiplicity=1, reference="auto", method="pm6", smearing=None, smearing_width_ev=0.01,
    charged_cell="background", allow_undersampled_cell=false,
    properties=None, origin_sensitivity=false, scf=None
))]
#[allow(clippy::too_many_arguments)]
pub fn response_properties(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    cell: Vec<Vec<f64>>,
    pbc: (bool, bool, bool),
    kpts: Option<Vec<usize>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    properties: Option<Vec<String>>,
    origin_sensitivity: bool,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = crate::python::build_molecule_pub(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(err)?;
    let scf_opts = periodic_scf_options(charge, multiplicity, reference, method, scf)?;
    let c = parse_cell_required(cell, pbc)?;
    let automatic = kpts.is_none();
    let mut opts = kpoint_options(
        &mol,
        &c,
        scf_opts,
        kpts,
        smearing,
        smearing_width_ev,
        charged_cell,
        allow_undersampled_cell,
    )?;

    let wanted: Vec<String> = properties
        .unwrap_or_else(|| vec!["born".to_string(), "dielectric".to_string()])
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    for w in &wanted {
        if !matches!(w.as_str(), "born" | "polarizability" | "dielectric") {
            return Err(PyValueError::new_err(format!(
                "unknown property '{w}'; expected one of: born, polarizability, dielectric"
            )));
        }
    }

    if automatic {
        on_a_mesh(py, automatic, &c, &mut opts, |o| {
            run_pm6_kpoints(&mol, &params, &c, o)
        })?;
    }
    let d = PyDict::new(py);
    d.set_item("engine", "response")?;

    if wanted.iter().any(|w| w == "born") {
        let z = run(py, || {
            crate::pbc::response::born_charges(&mol, &params, &c, &opts)
        })?;
        let rows: Vec<Vec<Vec<f64>>> = z
            .iter()
            .map(|t| t.iter().map(|r| r.to_vec()).collect())
            .collect();
        d.set_item("born_charges", rows)?;
        // The sum rule residual is the cheapest available check on the response's quality, and
        // it is reported rather than imposed for exactly that reason.
        d.set_item(
            "born_charge_sum_rule_e",
            crate::pbc::response::born_charge_sum_rule(&z, charge),
        )?;
    }

    let need_alpha = wanted
        .iter()
        .any(|w| w == "polarizability" || w == "dielectric");
    if need_alpha {
        if wanted.iter().any(|w| w == "dielectric") {
            let (alpha, eps) = run(py, || {
                crate::pbc::hessian::dielectric_tensor(&mol, &params, &c, &opts)
            })?;
            d.set_item(
                "polarizability_bohr3",
                alpha.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            )?;
            d.set_item(
                "dielectric_tensor",
                eps.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            )?;
        } else {
            let alpha = run(py, || {
                crate::pbc::response::polarizability(&mol, &params, &c, &opts)
            })?;
            d.set_item(
                "polarizability_bohr3",
                alpha.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            )?;
        }
        d.set_item(
            "polarizability_asymmetry_bohr3",
            run(py, || {
                crate::pbc::response::polarizability_asymmetry(&mol, &params, &c, &opts)
            })?,
        )?;
        if origin_sensitivity {
            // Off by default: it costs one extra polarizability per periodic axis, and it is a
            // diagnostic rather than an output.
            d.set_item(
                "origin_sensitivity",
                run(py, || {
                    crate::pbc::hessian::polarizability_origin_sensitivity(&mol, &params, &c, &opts)
                })?,
            )?;
        }
    }
    Ok(d.into())
}
