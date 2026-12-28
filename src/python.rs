// SPDX-License-Identifier: GPL-3.0-or-later

//! Python bindings (pyo3), built into the `pm6-rs-python` distribution as
//! `pm6_rs._native`.
//!
//! Every function here returns **atomic units (Hartree, Bohr)** — the raw
//! native surface — plus convenience eV and kcal/mol fields. Input coordinates
//! are Ångström (the common Python convention). The eV/Å ASE boundary is
//! applied in the pure-Python `pm6_rs.ase` layer.
//!
//! Every calculation goes through `run`, which releases the interpreter, answers Ctrl-C, turns
//! a panic into an ordinary exception and works in a forked child.

use crate::constants::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use crate::corrections::Variant;
use crate::error::Result;
use crate::gradient::closed_form_gradient;
use crate::interrupt::Token;
use crate::optimizer::OptOptions;
use crate::params::Pm6Parameters;
use crate::scf::{run_pm6, Pm6Options, Reference};
use crate::system::{Atom, Molecule};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

fn to_py_err(e: crate::error::Pm6Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The process the module was imported in.
static HOME: OnceLock<u32> = OnceLock::new();

/// Run `f` on a thread pool that exists in this process.
///
/// `fork` copies the memory of rayon's global pool and none of its threads, so a child that uses
/// the pool of its parent waits for ever. `multiprocessing` forks by default on Linux up to
/// Python 3.13. A child gets a pool of its own, which its own children in turn do not reuse.
fn in_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    static CHILD: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>> = Mutex::new(None);
    let here = std::process::id();
    if HOME.get().is_none_or(|&home| home == here) {
        return f();
    }
    let pool = {
        let mut slot = CHILD.lock().unwrap_or_else(|e| e.into_inner());
        match &*slot {
            Some((pid, pool)) if *pid == here => Some(pool.clone()),
            _ => {
                let pool = rayon::ThreadPoolBuilder::new().build().ok().map(Arc::new);
                // The parent's pool is not this process's to shut down: joining threads that do
                // not exist would hang here instead.
                std::mem::forget(slot.take());
                *slot = pool.clone().map(|p| (here, p));
                pool
            }
        }
    };
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Run a calculation with the interpreter released.
///
/// The work is done on a thread of its own while this one asks the interpreter for signals, which
/// only the main thread is told about. A Ctrl-C stops the calculation at its next iteration and
/// comes out as `KeyboardInterrupt`; a panic comes out as `RuntimeError`, which `except
/// Exception` catches, unlike pyo3's own `PanicException`.
pub(crate) fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> Result<T> + Send) -> PyResult<T> {
    const STACK: usize = 16 << 20;
    const LOOK: Duration = Duration::from_millis(50);
    let token = Token::new();
    let mut signal: Option<PyErr> = None;
    let outcome = py.detach(|| {
        std::thread::scope(|scope| {
            let (done, finished) = channel();
            let token = &token;
            let worker = std::thread::Builder::new()
                .name("pm6-rs".to_string())
                .stack_size(STACK)
                .spawn_scoped(scope, move || {
                    let result = catch_unwind(AssertUnwindSafe(|| in_pool(|| token.scope(f))));
                    // Nobody is there to listen only if the scope is unwinding.
                    let _ = done.send(());
                    result
                })?;
            while finished.recv_timeout(LOOK) == Err(RecvTimeoutError::Timeout) {
                if signal.is_none() {
                    signal = Python::try_attach(|py| py.check_signals().err()).flatten();
                    if signal.is_some() {
                        token.stop();
                    }
                }
            }
            Ok::<_, std::io::Error>(worker.join())
        })
    });
    if let Some(signal) = signal {
        return Err(signal);
    }
    let panicked = |payload: Box<dyn std::any::Any + Send>| {
        let what = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        PyRuntimeError::new_err(format!(
            "internal error in pm6-rs, please report it: {what}"
        ))
    };
    match outcome {
        Ok(Ok(Ok(result))) => result.map_err(to_py_err),
        Ok(Ok(Err(payload))) | Ok(Err(payload)) => Err(panicked(payload)),
        Err(e) => Err(PyRuntimeError::new_err(format!(
            "cannot start a thread: {e}"
        ))),
    }
}

/// Parse the `reference` string ("auto" | "rhf" | "uhf", case-insensitive).
pub(crate) fn parse_reference_pub(reference: &str) -> PyResult<Reference> {
    parse_reference(reference)
}

fn parse_reference(reference: &str) -> PyResult<Reference> {
    match reference.to_ascii_lowercase().as_str() {
        "auto" | "" => Ok(Reference::Auto),
        "rhf" | "r" | "restricted" => Ok(Reference::Rhf),
        "uhf" | "u" | "unrestricted" => Ok(Reference::Uhf),
        other => Err(PyValueError::new_err(format!(
            "reference must be 'auto', 'rhf' or 'uhf' (got {other:?})"
        ))),
    }
}

/// Parse the `method` string into a correction [`Variant`]
/// ("pm6" | "pm6-d3" | "pm6-d3h4" | "pm6-d3h4x", case-insensitive).
pub(crate) fn parse_variant_pub(method: &str) -> PyResult<Variant> {
    parse_variant(method)
}

fn parse_variant(method: &str) -> PyResult<Variant> {
    if method.is_empty() {
        return Ok(Variant::Pm6);
    }
    Variant::parse(method).ok_or_else(|| {
        PyValueError::new_err(format!(
            "method must be 'pm6', 'pm6-d3', 'pm6-d3h4' or 'pm6-d3h4x' (got {method:?})"
        ))
    })
}

pub(crate) fn build_molecule_pub(
    numbers: &[u8],
    positions: &[Vec<f64>],
    charge: f64,
    mult: usize,
) -> PyResult<Molecule> {
    build_molecule(numbers, positions, charge, mult)
}

fn build_molecule(
    numbers: &[u8],
    positions: &[Vec<f64>],
    charge: f64,
    mult: usize,
) -> PyResult<Molecule> {
    if numbers.len() != positions.len() {
        return Err(PyValueError::new_err(
            "numbers and positions length mismatch",
        ));
    }
    let mut atoms = Vec::with_capacity(numbers.len());
    for (z, p) in numbers.iter().zip(positions) {
        if p.len() != 3 {
            return Err(PyValueError::new_err(
                "each position must have 3 components",
            ));
        }
        if !p.iter().all(|x| x.is_finite()) {
            return Err(PyValueError::new_err(
                "every coordinate must be a finite number",
            ));
        }
        atoms.push(Atom {
            z: *z,
            position: crate::math::Vec3::new(p[0], p[1], p[2]) * ANGSTROM_TO_BOHR,
        });
    }
    Ok(Molecule {
        atoms,
        charge,
        multiplicity: mult.max(1),
    })
}

pub(crate) fn options_pub(
    charge: f64,
    multiplicity: usize,
    reference: Reference,
    variant: Variant,
) -> Pm6Options {
    options(charge, multiplicity, reference, variant, None)
}

fn options(
    charge: f64,
    multiplicity: usize,
    reference: Reference,
    variant: Variant,
    electric_field: Option<crate::math::Vec3>,
) -> Pm6Options {
    Pm6Options {
        charge,
        multiplicity,
        reference,
        variant,
        electric_field,
        ..Pm6Options::default()
    }
}

/// Apply the optional SCF/Hessian settings from an `scf={...}` dict.
///
/// These exist on [`Pm6Options`] and were unreachable from Python entirely, which mattered as
/// soon as `orbital_response` started refusing on `hessian_memory_mb`: a caller could hit the
/// budget and had no way to raise it. Unknown keys are an error rather than being ignored, so a
/// typo does not silently leave the default in place.
pub(crate) fn apply_scf_options(
    mut o: Pm6Options,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Pm6Options> {
    let Some(d) = scf else {
        return Ok(o);
    };
    for (k, v) in d.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "max_scf" => o.max_scf = v.extract()?,
            "e_tol" => o.e_tol = v.extract()?,
            "p_tol" => o.p_tol = v.extract()?,
            "use_diis" => o.use_diis = v.extract()?,
            "level_shift_ev" => o.level_shift_ev = v.extract()?,
            "damping" => o.damping = v.extract()?,
            "check_stability" => o.check_stability = v.extract()?,
            "mm_correction" => o.mm_correction = v.extract()?,
            "hessian_memory_mb" => o.hessian_memory_mb = v.extract()?,
            "hessian_cutoff" => o.hessian_cutoff = v.extract()?,
            // The coupled-perturbed solver's budget, molecular and periodic alike. Both were
            // compile-time constants in two separate files until 0.2.6, so a stiff reference
            // that ran out of iterations could not be given more without editing the source.
            "cphf_max_iterations" => o.cphf_max_iterations = v.extract()?,
            // `None` means "each solver's own default" — they measure different residuals, so
            // one number would mean two things. Passing `None` explicitly restores that.
            "cphf_tolerance" => {
                let tolerance: Option<f64> = v.extract()?;
                if tolerance.is_some_and(|t| !t.is_finite() || t <= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "scf['cphf_tolerance'] must be above zero, got {v}"
                    )));
                }
                o.cphf_tolerance = tolerance;
            }
            "h4_smoothing" => {
                let s: String = v.extract()?;
                o.h4_smoothing = match s.to_ascii_lowercase().as_str() {
                    "mopac" => crate::corrections::h4::H4Smoothing::Mopac,
                    "c2" => crate::corrections::h4::H4Smoothing::C2 {
                        width: crate::DEFAULT_H4_TAPER,
                    },
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "h4_smoothing must be 'mopac' or 'c2' (got {other:?})"
                        )))
                    }
                };
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown scf option {other:?}; expected one of max_scf, e_tol, p_tol, \
                     use_diis, level_shift_ev, damping, check_stability, mm_correction, hessian_memory_mb, \
                     hessian_cutoff, h4_smoothing, cphf_max_iterations, cphf_tolerance"
                )))
            }
        }
    }
    if o.hessian_cutoff.is_some_and(|c| !(c > 0.0)) {
        return Err(PyValueError::new_err(
            "hessian_cutoff must be a positive length",
        ));
    }
    let sound = o.e_tol >= 0.0 && o.p_tol >= 0.0 && (0.0..1.0).contains(&o.damping);
    if !sound {
        return Err(PyValueError::new_err(format!(
            "e_tol and p_tol must not be negative and damping must lie in [0, 1); got {}, {} and {}",
            o.e_tol, o.p_tol, o.damping
        )));
    }
    Ok(o)
}

/// Parse the `electric_field` keyword: three components in **V/Å**, or `None`.
///
/// Converted here to the internal V/Bohr, so V/Å is the only unit any caller sees. `None` and a
/// literal zero field are *not* the same thing internally — `None` takes the untouched code path —
/// but they give identical numbers, which `no_field_is_bit_identical_to_a_zero_field` pins down.
pub(crate) fn parse_field(field: Option<Vec<f64>>) -> PyResult<Option<crate::math::Vec3>> {
    let Some(v) = field else {
        return Ok(None);
    };
    if v.len() != 3 {
        return Err(PyValueError::new_err(
            "electric_field must be three components [Fx, Fy, Fz] in V/Angstrom",
        ));
    }
    Ok(Some(
        crate::math::Vec3::new(v[0], v[1], v[2]) * crate::constants::BOHR_TO_ANGSTROM,
    ))
}

/// Turn a [`SanityReport`](crate::sanity::SanityReport) into a Python list, and refuse the
/// result outright when an exact identity is broken.
///
/// The asymmetry is the point. A broken identity — `tr(P)` not equal to the electron count, an
/// atomic population outside what its minimal basis can hold — cannot happen on a merely unusual
/// system, so it is a bug and the caller is stopped. A quantity outside its plausible *range* is
/// a judgement about physics on a system we may not have anticipated, so it is reported and the
/// caller decides. `strict` collapses the two for anyone who would rather not look.
pub(crate) fn attach_sanity(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    report: crate::sanity::SanityReport,
    strict: bool,
) -> PyResult<()> {
    use crate::sanity::Severity;
    let checked = if strict {
        report.into_strict_result()
    } else {
        report.into_result()
    }
    .map_err(to_py_err)?;

    let items = PyList::empty(py);
    for f in &checked.findings {
        let entry = PyDict::new(py);
        entry.set_item("check", f.check)?;
        entry.set_item(
            "severity",
            match f.severity {
                Severity::Violation => "violation",
                Severity::Suspicion => "suspicion",
            },
        )?;
        entry.set_item("detail", f.detail.clone())?;
        items.append(entry)?;
    }
    d.set_item("sanity", items)?;
    Ok(())
}

/// Single-point PM6. Returns a dict in atomic units (Hartree), plus eV and
/// ΔHf in kcal/mol.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None, strict=false))]
#[allow(clippy::too_many_arguments)]
fn single_point(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
    strict: bool,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let limits = crate::sanity::SanityLimits::default();

    // Before the SCF, not after. A coincident pair makes the two-centre integrals diverge, so
    // the SCF fails without ever having had a chance — and `ScfNotConverged` can say only how
    // far from tolerance it stopped, never that the geometry was the reason. The geometry check
    // costs nothing and already knows why.
    //
    // (That error used to report a hardcoded `NaN`, which made this workaround look like the
    // only option. It reports a real ratio now; the pre-check still earns its place, because a
    // large ratio and "two atoms are on top of each other" are different messages.)
    let geometry = crate::sanity::check_geometry(&mol, &limits);
    let r = run(py, || run_pm6(&mol, &params, &opts)).map_err(|e| {
        if geometry.is_clean() || !e.is_instance_of::<PyValueError>(py) {
            e
        } else {
            PyValueError::new_err(format!(
                "{}\n\nthe geometry was already suspect before the SCF started, which is \
                 the more likely cause:\n{}",
                e.value(py),
                geometry.describe()
            ))
        }
    })?;
    let mut report =
        crate::sanity::check_molecular(&mol, &params, &opts, &r, &limits).map_err(to_py_err)?;
    // `check_molecular` runs the geometry checks itself, so the pre-SCF report is already
    // contained in this one; it exists only to explain an SCF that never returns.
    report
        .findings
        .dedup_by(|a, b| a.check == b.check && a.detail == b.detail);
    let d = PyDict::new(py);
    attach_sanity(py, &d, report, strict)?;
    d.set_item("energy_hartree", r.total_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", r.total_ev)?;
    d.set_item("heat_of_formation_kcal", r.heat_of_formation_kcal)?;
    d.set_item("electronic_ev", r.electronic_ev)?;
    d.set_item("core_ev", r.core_ev)?;
    d.set_item("charges", r.charges)?;
    d.set_item(
        "dipole_debye",
        [r.dipole_debye.x, r.dipole_debye.y, r.dipole_debye.z],
    )?;
    d.set_item("homo_ev", r.homo_ev)?;
    d.set_item("lumo_ev", r.lumo_ev)?;
    d.set_item("converged", r.converged)?;
    // `calculate` has always reported this and `single_point` never did, for no reason but
    // oversight: the two describe the same run through different doors.
    d.set_item("iterations", r.iterations)?;
    d.set_item("stable", r.stable)?;
    d.set_item("unrestricted", r.unrestricted)?;
    // Only present for an unrestricted run: a closed shell has ⟨S²⟩ = 0 by construction, and a
    // key that is always zero would invite reading it as a measurement.
    if let (Some(s2), Some(exact)) = (r.spin_squared, r.spin_squared_exact) {
        d.set_item("spin_squared", s2)?;
        d.set_item("spin_squared_exact", exact)?;
        d.set_item("spin_contamination", s2 - exact)?;
    }
    Ok(d.into())
}

/// Energy + gradient. Gradient in Hartree/Bohr (atomic units) and eV/Å.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn gradient(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let g = run(py, || closed_form_gradient(&mol, &params, &opts))?;
    let grad_au: Vec<[f64; 3]> = g
        .gradient
        .iter()
        .map(|v| {
            [
                v.x * EV_TO_HARTREE,
                v.y * EV_TO_HARTREE,
                v.z * EV_TO_HARTREE,
            ]
        })
        .collect();
    // eV/Å = (eV/Bohr) · (Bohr per Å).
    let grad_ev_ang: Vec<[f64; 3]> = g
        .gradient
        .iter()
        .map(|v| {
            [
                v.x * ANGSTROM_TO_BOHR,
                v.y * ANGSTROM_TO_BOHR,
                v.z * ANGSTROM_TO_BOHR,
            ]
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("energy_hartree", g.energy_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", g.energy_ev)?;
    d.set_item("heat_of_formation_kcal", g.scf.heat_of_formation_kcal)?;
    d.set_item("gradient_hartree_per_bohr", grad_au)?;
    d.set_item("gradient_ev_per_angstrom", grad_ev_ang)?;
    Ok(d.into())
}

/// Energy + forces (= −gradient). Returned in Hartree/Bohr and eV/Å.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn forces(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let g = run(py, || closed_form_gradient(&mol, &params, &opts))?;
    // forces = −gradient.
    let f_au: Vec<[f64; 3]> = g
        .forces
        .iter()
        .map(|v| {
            [
                v.x * EV_TO_HARTREE,
                v.y * EV_TO_HARTREE,
                v.z * EV_TO_HARTREE,
            ]
        })
        .collect();
    let f_ev_ang: Vec<[f64; 3]> = g
        .forces
        .iter()
        .map(|v| {
            [
                v.x * ANGSTROM_TO_BOHR,
                v.y * ANGSTROM_TO_BOHR,
                v.z * ANGSTROM_TO_BOHR,
            ]
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("energy_hartree", g.energy_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", g.energy_ev)?;
    d.set_item("heat_of_formation_kcal", g.scf.heat_of_formation_kcal)?;
    d.set_item("forces_hartree_per_bohr", f_au)?;
    d.set_item("forces_ev_per_angstrom", f_ev_ang)?;
    Ok(d.into())
}

/// SCF stability analysis: is the converged solution a minimum, or a saddle?
///
/// Returns the lowest curvature of the energy under a real occupied–virtual orbital rotation
/// (eV), whether that makes the solution stable, and — with `follow=True` — the result of
/// rotating along the downhill direction and re-converging.
///
/// A calculation leaves saddles by itself unless its `scf` options say `check_stability=False`.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None, follow=false, external=false, max_follows=4, tolerance=1.0e-6, max_iterations=60, negative_threshold=1.0e-4))]
#[allow(clippy::too_many_arguments)]
fn stability(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
    follow: bool,
    external: bool,
    max_follows: usize,
    tolerance: f64,
    max_iterations: usize,
    negative_threshold: f64,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let settings = crate::stability::StabilityOptions {
        tolerance,
        max_iterations,
        negative_threshold,
        ..crate::stability::StabilityOptions::default()
    };

    let d = PyDict::new(py);
    let final_scf = if follow {
        let follow_opts = crate::stability::FollowOptions {
            stability: settings,
            max_follows,
            external,
            ..crate::stability::FollowOptions::default()
        };
        let out = run(py, || {
            crate::stability::run_pm6_stable(&mol, &params, &opts, &follow_opts)
        })?;
        d.set_item("curvature_ev", out.stability.lowest_ev)?;
        d.set_item("stable", out.stability.stable)?;
        d.set_item("converged", out.stability.converged)?;
        d.set_item("iterations", out.stability.iterations)?;
        d.set_item("follows", out.follows)?;
        d.set_item("lowered_ev", out.lowered_ev)?;
        d.set_item("switched_to_uhf", out.switched_to_uhf)?;
        if let Some(t) = &out.triplet {
            d.set_item("triplet_curvature_ev", t.lowest_ev)?;
            d.set_item("triplet_stable", t.stable)?;
        }
        let notes: Vec<String> = out.warnings.iter().map(|w| w.detail.clone()).collect();
        d.set_item("warnings", notes)?;
        out.scf
    } else {
        let result = run(py, || crate::scf::run_pm6(&mol, &params, &opts))?;
        let s = run(py, || {
            crate::stability::analyse(&mol, &params, &opts, &result, &settings)
        })?;
        d.set_item("curvature_ev", s.lowest_ev)?;
        d.set_item("stable", s.stable)?;
        d.set_item("converged", s.converged)?;
        d.set_item("iterations", s.iterations)?;
        d.set_item("follows", 0usize)?;
        d.set_item("lowered_ev", 0.0f64)?;
        d.set_item("switched_to_uhf", false)?;
        // The external test is defined against a closed-shell reference only; asking for it on
        // an unrestricted solution is an error rather than a number, so it is only run where it
        // means something.
        if external && result.beta.is_none() {
            let t = run(py, || {
                crate::stability::analyse_triplet(&mol, &params, &opts, &result, &settings)
            })?;
            d.set_item("triplet_curvature_ev", t.lowest_ev)?;
            d.set_item("triplet_stable", t.stable)?;
        }
        d.set_item("warnings", Vec::<String>::new())?;
        result
    };
    d.set_item("energy_ev", final_scf.total_ev)?;
    d.set_item("heat_of_formation_kcal", final_scf.heat_of_formation_kcal)?;
    d.set_item("charges", final_scf.charges.clone())?;
    d.set_item("unrestricted", final_scf.unrestricted)?;
    if let (Some(s2), Some(exact)) = (final_scf.spin_squared, final_scf.spin_squared_exact) {
        d.set_item("spin_squared", s2)?;
        d.set_item("spin_squared_exact", exact)?;
        d.set_item("spin_contamination", s2 - exact)?;
    }
    Ok(d.into())
}

/// L-BFGS geometry optimization. Returns optimized positions in Ångström.
///
/// `max_iter`, `gtol` (max gradient component, eV/Bohr) and `history` (L-BFGS memory depth)
/// used to be hardcoded to their defaults here, so a caller who needed a tighter convergence
/// had no way to ask for one — unlike `optimize_transition_state`, which has always exposed
/// its own. The asymmetry had no reason behind it.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", max_iter=200, gtol=1.0e-3, history=8, electric_field=None, dc=None, scf=None, stability_every=0))]
#[allow(clippy::too_many_arguments)]
fn optimize(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    max_iter: usize,
    gtol: f64,
    history: usize,
    electric_field: Option<Vec<f64>>,
    dc: Option<&Bound<'_, PyDict>>,
    scf: Option<&Bound<'_, PyDict>>,
    stability_every: usize,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let dc_opts = crate::python_pbc::parse_dc(dc)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let settings = OptOptions {
        max_iter,
        gtol,
        history,
        stability_every,
        ..OptOptions::default()
    };
    let res = run(py, || {
        crate::optimizer::optimize_with_dc(&mol, &params, &opts, &settings, dc_opts.as_ref())
    })?;
    let coords: Vec<[f64; 3]> = res
        .molecule
        .atoms
        .iter()
        .map(|a| {
            let p = a.position * BOHR_TO_ANGSTROM;
            [p.x, p.y, p.z]
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("positions_angstrom", coords)?;
    d.set_item("energy_hartree", res.energy_ev * EV_TO_HARTREE)?;
    // `energy_ev` was missing here and present on every neighbouring entry point, which is why
    // `pm6-rs optimize` died with `KeyError: 'energy_ev'` after writing its output geometry.
    d.set_item("energy_ev", res.energy_ev)?;
    d.set_item("heat_of_formation_kcal", res.heat_of_formation_kcal)?;
    d.set_item("max_gradient_ev_per_bohr", res.max_gradient())?;
    d.set_item("converged", res.converged)?;
    d.set_item("iterations", res.iterations)?;
    if let Some(s) = &res.stability {
        d.set_item("stability_curvature_ev", s.lowest_ev)?;
        d.set_item("stability_stable", s.stable)?;
        d.set_item("stability_converged", s.converged)?;
        d.set_item("stability_unstable_checks", res.stability_unstable_checks)?;
    }
    d.set_item(
        "engine",
        if dc_opts.is_some() {
            "divide-and-conquer"
        } else {
            "molecular"
        },
    )?;
    Ok(d.into())
}

/// Harmonic vibrational frequencies (cm⁻¹) at the given geometry.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn frequencies(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let vib = run(py, || {
        crate::hessian::vibrational_analysis(&mol, &params, &opts, 1.0e-3)
    })?;
    let d = PyDict::new(py);
    d.set_item(
        "vibrational_frequencies_cm",
        vib.vibrational_frequencies_cm(),
    )?;
    d.set_item("n_imaginary", vib.n_imaginary)?;
    d.set_item("n_zero_modes", vib.n_zero_modes)?;
    d.set_item("is_transition_state", vib.is_transition_state())?;
    // Which entries of the full `3N` list are vibrations, as recorded when the spectrum was
    // built. A caller who wants to line the vibrations up with `mode_vectors` no longer has
    // to reconstruct that from "the entries that happen to be zero".
    d.set_item("vibrational_indices", vib.vibrational_indices.clone())?;
    d.set_item("frequencies_cm", vib.frequencies_cm)?;
    d.set_item("eigenvalues", vib.eigenvalues)?;
    Ok(d.into())
}

/// Analytic Cartesian Hessian (Hartree/Bohr²), row-major `3N × 3N`.
///
/// `projected = False` (default) returns the **raw** Cartesian Hessian — translations and
/// rotations are *not* removed, which is what external optimizers expect. `projected = True`
/// applies the Eckart projection so those six (five, if linear) modes are exactly zero.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", projected=false, electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn hessian(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    projected: bool,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let h = run(py, || {
        if projected {
            crate::hessian::projected_hessian(&mol, &params, &opts, 1.0e-3)
        } else {
            crate::hessian::analytic_hessian(&mol, &params, &opts, 1.0e-3)
        }
    })?;
    let n = h.rows;
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(n);
        for j in 0..n {
            // eV/Bohr² → Hartree/Bohr².
            row.push(h[(i, j)] * EV_TO_HARTREE);
        }
        rows.push(row);
    }
    let d = PyDict::new(py);
    d.set_item("hessian_hartree_per_bohr2", rows)?;
    d.set_item("ndof", n)?;
    d.set_item("projected", projected)?;
    Ok(d.into())
}

/// Transition-state (first-order saddle point) search by P-RFO on the analytic Hessian.
///
/// The input geometry must already be a reasonable transition-state guess. Returns the located
/// structure plus `n_negative` (should be `1` for a genuine transition state).
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", max_iter=100, gtol=1.0e-3, follow_mode=0, electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn optimize_transition_state(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    max_iter: usize,
    gtol: f64,
    follow_mode: usize,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let sopt = crate::saddle::SaddleOptions {
        max_iter,
        gtol,
        follow_mode,
        ..crate::saddle::SaddleOptions::default()
    };
    let res = run(py, || {
        crate::saddle::optimize_saddle(&mol, &params, &opts, &sopt)
    })?;
    let coords: Vec<[f64; 3]> = res
        .molecule
        .atoms
        .iter()
        .map(|a| {
            let p = a.position * BOHR_TO_ANGSTROM;
            [p.x, p.y, p.z]
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("positions_angstrom", coords)?;
    d.set_item("energy_hartree", res.scf.total_ev * EV_TO_HARTREE)?;
    d.set_item("energy_ev", res.scf.total_ev)?;
    d.set_item("heat_of_formation_kcal", res.scf.heat_of_formation_kcal)?;
    d.set_item("converged", res.converged)?;
    d.set_item("iterations", res.iterations)?;
    d.set_item("n_negative", res.n_negative)?;
    Ok(d.into())
}

/// Energy, forces and (for periodic cells) stress, through whichever engine the
/// arguments select.
///
/// This is the one entry point that covers every combination — molecule or cell,
/// zone-sampled or divide-and-conquer — and it is what the ASE calculator calls.
/// The older `single_point` / `gradient` / `forces` remain the molecular-only
/// shorthand they always were, so existing code keeps working unchanged.
///
/// `cell` is a 3×3 array of lattice vectors in Ångström; `pbc` says which
/// directions are periodic; `kpts` is a Monkhorst–Pack grid (`[1, 1, 1]` is Γ);
/// `dc` is a dict of divide-and-conquer settings, or `None` for the dense path.
#[pyfunction]
#[pyo3(signature = (
    numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6",
    cell=None, pbc=(true, true, true), kpts=None, smearing=None,
    smearing_width_ev=0.01, charged_cell="background", allow_undersampled_cell=false, dc=None, forces=true,
    electric_field=None, scf=None, strict=false
))]
#[allow(clippy::too_many_arguments)]
fn calculate(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    cell: Option<Vec<Vec<f64>>>,
    pbc: (bool, bool, bool),
    kpts: Option<Vec<usize>>,
    smearing: Option<&str>,
    smearing_width_ev: f64,
    charged_cell: &str,
    allow_undersampled_cell: bool,
    dc: Option<&Bound<'_, PyDict>>,
    forces: bool,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
    strict: bool,
) -> PyResult<Py<PyAny>> {
    use crate::python_pbc as pbc_py;

    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let scf = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    // A cell and its zone sampling travel together; see `pbc_py::Periodic`.
    let periodic = match pbc_py::parse_cell(cell, pbc)? {
        Some(cell) => {
            let automatic = kpts.is_none();
            let kopts = pbc_py::kpoint_options(
                &mol,
                &cell,
                scf.clone(),
                kpts,
                smearing,
                smearing_width_ev,
                charged_cell,
                allow_undersampled_cell,
            )?;
            Some((cell, kopts, automatic))
        }
        None => None,
    };
    let mut out = pbc_py::compute(
        py,
        &mol,
        &params,
        scf,
        periodic,
        pbc_py::parse_dc(dc)?,
        forces,
    )?;

    let d = PyDict::new(py);
    // Before anything else is reported: a broken identity means the numbers below describe
    // nothing, so `attach_sanity` raises rather than filling a dict the caller would read.
    let report = std::mem::take(&mut out.sanity);
    attach_sanity(py, &d, report, strict)?;
    pbc_py::fill_common(&d, &out)?;
    if forces {
        let neg: Vec<crate::math::Vec3> = out.gradient.iter().map(|v| *v * -1.0).collect();
        d.set_item(
            "gradient_ev_per_angstrom",
            pbc_py::gradient_ev_per_angstrom(&out.gradient),
        )?;
        d.set_item(
            "forces_ev_per_angstrom",
            pbc_py::gradient_ev_per_angstrom(&neg),
        )?;
    }
    if let Some(s) = out.stress {
        d.set_item(
            "stress_voigt_ev_per_angstrom3",
            pbc_py::stress_voigt_ev_per_angstrom3(&s),
        )?;
    }
    Ok(d.into())
}

/// Converged molecular orbitals: energies, coefficients and occupations.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn orbitals(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let r = run(py, || run_pm6(&mol, &params, &opts))?;

    let d = PyDict::new(py);
    fill_spin(&d, "", &r.mo_energies, &r.mo_coeff, r.n_occ)?;
    if let Some(b) = &r.beta {
        fill_spin(&d, "beta_", &b.mo_energies, &b.mo_coeff, b.n_occ)?;
    }
    d.set_item("homo_ev", r.homo_ev)?;
    d.set_item("lumo_ev", r.lumo_ev)?;
    d.set_item(
        "homo_lumo_gap_ev",
        match (r.homo_ev, r.lumo_ev) {
            (Some(h), Some(l)) => Some(l - h),
            _ => None,
        },
    )?;
    // Per-spin frontier orbitals. `homo_ev`/`lumo_ev` above are over **both** spins, which is
    // the right answer to "what is the gap" and the wrong one to "where is the beta HOMO".
    d.set_item("homo_alpha_ev", r.homo_alpha_ev)?;
    d.set_item("lumo_alpha_ev", r.lumo_alpha_ev)?;
    d.set_item("homo_beta_ev", r.homo_beta_ev)?;
    d.set_item("lumo_beta_ev", r.lumo_beta_ev)?;
    // What each row of `mo_coefficients` is. A comment in this file has referred to "the order
    // `ao_labels` reports" since the function was written, and no such thing existed.
    d.set_item("ao_labels", ao_labels(&mol, &params)?)?;
    d.set_item("unrestricted", r.unrestricted)?;
    d.set_item("converged", r.converged)?;
    Ok(d.into())
}

/// A name per atomic orbital, in the order the coefficient rows are: `"1 O 2px"`.
///
/// The principal quantum number comes from the parameter set rather than from the shell
/// index, so a `3d` shell is labelled `3d` and not `1d`.
fn ao_labels(mol: &crate::system::Molecule, params: &Pm6Parameters) -> PyResult<Vec<String>> {
    let basis = crate::basis::Basis::build(mol, params).map_err(to_py_err)?;
    let names = ["s", "px", "py", "pz", "dx2-y2", "dxz", "dz2", "dyz", "dxy"];
    basis
        .aos
        .iter()
        .map(|ao| {
            let e = params.element(ao.z).map_err(to_py_err)?;
            let n = match ao.orb {
                0 => e.n_s,
                1..=3 => e.n_p,
                _ => e.n_d,
            };
            Ok(format!(
                "{} {} {}{}",
                ao.atom + 1,
                crate::system::z_to_symbol(ao.z).unwrap_or("X"),
                n,
                names.get(ao.orb as usize).copied().unwrap_or("?")
            ))
        })
        .collect()
}

/// One spin channel's orbital data, under an optional key prefix.
fn fill_spin(
    d: &Bound<'_, PyDict>,
    prefix: &str,
    eps: &[f64],
    c: &crate::linalg::Matrix,
    n_occ: usize,
) -> PyResult<()> {
    d.set_item(format!("{prefix}mo_energies_ev"), eps.to_vec())?;
    d.set_item(
        format!("{prefix}mo_energies_hartree"),
        eps.iter().map(|e| e * EV_TO_HARTREE).collect::<Vec<_>>(),
    )?;
    // Column `k` is orbital `k`, so the outer index is the AO — the order `ao_labels` reports.
    let coeff: Vec<Vec<f64>> = (0..c.rows)
        .map(|mu| (0..c.cols).map(|k| c[(mu, k)]).collect())
        .collect();
    d.set_item(format!("{prefix}mo_coefficients"), coeff)?;
    d.set_item(format!("{prefix}n_occupied"), n_occ)?;
    Ok(())
}

/// The wavefunction as a molden-format string.
///
/// `basis` is `"gto"` (default) or `"sto"`; `primitives` is the STO-nG order for the former.
/// `raw_coefficients=True` writes NDDO's own coefficients instead of `S^{-1/2} C`, which is
/// what 0.2.5 did and is wrong for the basis the file declares.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None, vibrations=false, step=1.0e-3, basis="gto", primitives=6, raw_coefficients=false))]
#[allow(clippy::too_many_arguments)]
fn molden(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
    vibrations: bool,
    step: f64,
    basis: &str,
    primitives: usize,
    raw_coefficients: bool,
) -> PyResult<String> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let r = run(py, || run_pm6(&mol, &params, &opts))?;
    // `vibrations` costs an analytic Hessian, so it is opt-in rather than always-on.
    let modes = if vibrations {
        Some(run(py, || {
            crate::vibrational_analysis(&mol, &params, &opts, step)
        })?)
    } else {
        None
    };
    let molden_basis = match basis.to_ascii_lowercase().as_str() {
        "gto" | "gaussian" => {
            if !(1..=12).contains(&primitives) {
                return Err(PyValueError::new_err(format!(
                    "primitives must be between 1 and 12, got {primitives}"
                )));
            }
            crate::molden::MoldenBasis::Gto { primitives }
        }
        "sto" | "slater" => crate::molden::MoldenBasis::Sto,
        other => {
            return Err(PyValueError::new_err(format!(
                "basis must be 'gto' or 'sto', got {other:?}"
            )))
        }
    };
    let settings = crate::molden::MoldenOptions {
        basis: molden_basis,
        raw_coefficients,
    };
    run(py, || {
        crate::molden::to_molden_with(&mol, &params, &r, modes.as_ref(), &settings)
    })
}

/// Dipole derivatives: the dense `3N x 3` atomic polar tensor.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn dipole_derivatives(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let dd = run(py, || {
        crate::response::dipole_derivatives(&mol, &params, &opts)
    })?;
    let d = PyDict::new(py);
    d.set_item(
        "dipole_derivatives_e",
        dd.apt.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
    )?;
    d.set_item("charges", dd.charges.clone())?;
    d.set_item(
        "charge_sum_rule_residual_e",
        dd.charge_sum_rule_residual(charge),
    )?;
    Ok(d.into())
}

/// Infrared spectrum: per-mode intensities and the raw dipole-derivative tensor.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None, step=1.0e-3))]
#[allow(clippy::too_many_arguments)]
fn ir_spectrum(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
    step: f64,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let ir = run(py, || {
        crate::response::ir_spectrum(&mol, &params, &opts, step)
    })?;
    let bands = ir.vibrational_bands();
    let d = PyDict::new(py);
    d.set_item("frequencies_cm", ir.frequencies_cm.clone())?;
    d.set_item("intensities_km_per_mol", ir.intensities_km_per_mol.clone())?;
    d.set_item(
        "transition_dipoles",
        ir.transition_dipoles
            .iter()
            .map(|t| t.to_vec())
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "dipole_derivatives_e",
        ir.derivatives
            .apt
            .iter()
            .map(|r| r.to_vec())
            .collect::<Vec<_>>(),
    )?;
    d.set_item("mode_vectors", ir.mode_vectors.clone())?;
    d.set_item("n_zero_modes", ir.n_zero_modes)?;
    d.set_item("vibrational_indices", ir.vibrational_indices.clone())?;
    d.set_item(
        "vibrational_frequencies_cm",
        bands.iter().map(|b| b.0).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "vibrational_intensities_km_per_mol",
        bands.iter().map(|b| b.1).collect::<Vec<_>>(),
    )?;
    // The three that make this a superset of `frequencies`, so the ASE layer can serve one
    // from the other instead of building a second analytic Hessian.
    d.set_item("eigenvalues", ir.eigenvalues.clone())?;
    d.set_item("n_imaginary", ir.n_imaginary)?;
    d.set_item("is_transition_state", ir.is_transition_state)?;
    Ok(d.into())
}

/// First-order orbital response coefficients, one per nuclear degree of freedom.
#[pyfunction]
#[pyo3(signature = (numbers, positions, charge=0.0, multiplicity=1, reference="auto", method="pm6", electric_field=None, scf=None))]
#[allow(clippy::too_many_arguments)]
fn orbital_response(
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<Vec<f64>>,
    charge: f64,
    multiplicity: usize,
    reference: &str,
    method: &str,
    electric_field: Option<Vec<f64>>,
    scf: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mol = build_molecule(&numbers, &positions, charge, multiplicity)?;
    let params = Pm6Parameters::standard().map_err(to_py_err)?;
    let opts = apply_scf_options(
        options(
            charge,
            multiplicity,
            parse_reference(reference)?,
            parse_variant(method)?,
            parse_field(electric_field)?,
        ),
        scf,
    )?;
    let r = run(py, || {
        crate::response::nuclear_orbital_response(&mol, &params, &opts)
    })?;
    let d = PyDict::new(py);
    let u: Vec<Vec<Vec<f64>>> =
        r.u.iter()
            .map(|m| {
                (0..m.rows)
                    .map(|a| (0..m.cols).map(|i| m[(a, i)]).collect())
                    .collect()
            })
            .collect();
    d.set_item("u", u)?;
    d.set_item("n_occupied", r.n_occ)?;
    d.set_item("n_virtual", r.n_vir)?;
    d.set_item("mo_energies_ev", r.mo_energies.clone())?;
    let c = &r.mo_coeff;
    let rows: Vec<Vec<f64>> = (0..c.rows)
        .map(|mu| (0..c.cols).map(|i| c[(mu, i)]).collect())
        .collect();
    d.set_item("mo_coefficients", rows)?;
    Ok(d.into())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = HOME.set(std::process::id());
    m.add_function(wrap_pyfunction!(single_point, m)?)?;
    m.add_function(wrap_pyfunction!(orbitals, m)?)?;
    m.add_function(wrap_pyfunction!(molden, m)?)?;
    m.add_function(wrap_pyfunction!(dipole_derivatives, m)?)?;
    m.add_function(wrap_pyfunction!(ir_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(orbital_response, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::periodic_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(gradient, m)?)?;
    m.add_function(wrap_pyfunction!(forces, m)?)?;
    m.add_function(wrap_pyfunction!(stability, m)?)?;
    m.add_function(wrap_pyfunction!(optimize, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_transition_state, m)?)?;
    m.add_function(wrap_pyfunction!(frequencies, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)?;
    m.add_function(wrap_pyfunction!(calculate, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::stress, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::relax_cell, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::phonons, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::band_structure, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::phonons_dfpt, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_pbc::response_properties, m)?)?;
    Ok(())
}
