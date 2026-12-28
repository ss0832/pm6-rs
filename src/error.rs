// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

pub type Result<T> = std::result::Result<T, Pm6Error>;

/// Errors raised across the PM6 pipeline.
///
/// Scoped to the molecular NDDO method: there is no periodic cell, and SCF
/// non-convergence is reported on the density residual.
#[derive(Debug)]
pub enum Pm6Error {
    /// Stopped from outside through [`crate::interrupt::Token`].
    Interrupted,
    Io(std::io::Error),
    Parse {
        line: usize,
        message: String,
    },
    InvalidInput(String),
    /// No PM6 parameter block exists for this atomic number.
    MissingElement(u8),
    /// A code path was asked to handle a valence d shell that it does not support.
    /// The main PM6 pipeline supports d orbitals; this remains for deliberately
    /// s/p-only low-level helpers.
    UnsupportedDOrbitals(u8),
    /// A named per-element or derived parameter is absent.
    MissingParameter(String),
    LinearAlgebra(String),
    /// A requested calculation would exceed its configured soft workspace limit.
    ResourceLimit {
        operation: &'static str,
        required_mb: usize,
        limit_mb: usize,
    },
    /// The SCF loop hit `max_scf` without reaching the density/energy tolerance.
    ScfNotConverged {
        iterations: usize,
        /// How far the **worst** convergence criterion still was from its own tolerance, as a
        /// ratio: `1.0` is exactly at tolerance and `4.2e3` is three orders out.
        ///
        /// A ratio rather than a raw residual because the loops test two quantities in
        /// different units — an energy change against `e_tol` and a density change against
        /// `p_tol` — and no single raw number covers both.
        ///
        /// Through 0.2.3 this was a hardcoded `f64::NAN` at every one of the five places the
        /// error is raised, so the field that exists to say *by how much* never said anything;
        /// two call sites in the Python layer carry comments noting that the message was "true
        /// and useless". It is a real measurement now.
        error: f64,
    },
    /// A coupled-perturbed (CPHF/UCPHF) response solve hit its iteration limit. Returning the
    /// unconverged iterate would silently corrupt the analytic Hessian, so it is an error.
    CphfNotConverged {
        iterations: usize,
        residual: f64,
        /// What the solve was aiming for, so the message can say how close it got.
        ///
        /// Without it the reader sees `residual=5.9e-10` and has no way to tell whether that
        /// is a solve that nearly made it — raise the iteration cap — or one that stalled
        /// orders away, which is a different problem with a different remedy. A dense 3-D cell
        /// lands in the first case routinely at the default cap.
        tolerance: f64,
    },
}

impl fmt::Display for Pm6Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interrupted => write!(f, "the calculation was interrupted"),
            Self::Io(err) => write!(f, "{err}"),
            Self::Parse { line, message } => write!(f, "parse error at line {line}: {message}"),
            Self::InvalidInput(msg) => write!(f, "{msg}"),
            Self::MissingElement(z) => write!(f, "missing PM6 parameter block for Z={z}"),
            Self::UnsupportedDOrbitals(z) => {
                write!(f, "this calculation path does not support PM6 d orbitals for Z={z}")
            }
            Self::MissingParameter(key) => write!(f, "missing PM6 parameter `{key}`"),
            Self::LinearAlgebra(msg) => write!(f, "linear algebra error: {msg}"),
            Self::ResourceLimit {
                operation,
                required_mb,
                limit_mb,
            } => write!(
                f,
                "{operation} requires approximately {required_mb} MiB, exceeding the configured {limit_mb} MiB Hessian workspace limit"
            ),
            Self::ScfNotConverged { iterations, error } => write!(
                f,
                "PM6 SCF did not converge after {iterations} iterations \
                 (worst criterion {error:.3e}x its tolerance)"
            ),
            Self::CphfNotConverged {
                iterations,
                residual,
                tolerance,
            } => {
                // Two different failures wear the same words otherwise. A solve that stopped
                // within an order or two of its target ran out of iterations; one that stalled
                // decades away has a conditioning problem, and more iterations will not help.
                let advice = if *iterations < 50 {
                    "allow more of them (`cphf_max_iterations`, or `max_iterations` of the \
                     perturbation theory)"
                } else if *tolerance > 0.0 && *residual < 100.0 * *tolerance {
                    "it was close — allow more of them, `cphf_max_iterations` (a dense 3-D cell routinely needs \
                     more than the default)"
                } else {
                    "it stalled rather than ran out — tighten the SCF it is built on, or use \
                     the numerical Hessian"
                };
                write!(
                    f,
                    "CPHF response did not converge after {iterations} iterations \
                     (residual={residual:.3e}, tolerance={tolerance:.3e}); {advice}"
                )
            }
        }
    }
}

impl std::error::Error for Pm6Error {}

impl From<std::io::Error> for Pm6Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
