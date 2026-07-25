// SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

pub type Result<T> = std::result::Result<T, Pm6Error>;

/// Errors raised across the PM6 pipeline.
///
/// Scoped to the molecular NDDO method: there is no periodic cell, and SCF
/// non-convergence is reported on the density residual.
#[derive(Debug)]
pub enum Pm6Error {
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
        error: f64,
    },
    /// A coupled-perturbed (CPHF/UCPHF) response solve hit its iteration limit. Returning the
    /// unconverged iterate would silently corrupt the analytic Hessian, so it is an error.
    CphfNotConverged {
        iterations: usize,
        residual: f64,
    },
}

impl fmt::Display for Pm6Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
                "PM6 SCF did not converge after {iterations} iterations (error={error:.3e})"
            ),
            Self::CphfNotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "CPHF response did not converge after {iterations} iterations (residual={residual:.3e}); \
                 the analytic Hessian would be unreliable — try a tighter SCF or the numerical Hessian"
            ),
        }
    }
}

impl std::error::Error for Pm6Error {}

impl From<std::io::Error> for Pm6Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
