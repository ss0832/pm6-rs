// SPDX-License-Identifier: GPL-3.0-or-later

//! Phonons: real-space force constants and the dynamical matrix at arbitrary
//! wavevector.
//!
//! # How arbitrary `q` is reached
//!
//! The dynamical matrix is the Fourier transform of the real-space force
//! constants,
//!
//! ```text
//! D_{aα,bβ}(q) = (1/√(m_a m_b)) Σ_T e^{iq·T} Φ_{aα,bβ}(T),
//! Φ_{aα,bβ}(T) = ∂²E / ∂u_{aα}(0) ∂u_{bβ}(T)
//! ```
//!
//! so **one** set of force constants gives every `q`. That is why this is built
//! around `Φ(T)` rather than around a response calculation repeated per `q`: a
//! perturbation `e^{iq·r}` breaks the periodicity of the primitive cell unless
//! `q` is commensurate with it, so any route to general `q` either works in a
//! supercell or carries the `k`/`k+q` coupling explicitly.
//!
//! `Φ(T)` is obtained by central differences of the **analytic** forces in a
//! supercell. The differentiated quantity is analytic; only the outer derivative
//! is numerical, which is the same construction the molecular open-shell path
//! already uses for its Hessian.
//!
//! # What this is exact for
//!
//! Exact at every `q` commensurate with the supercell, and an interpolation
//! between them. The interpolation is good precisely when `Φ(T)` has decayed
//! within the supercell, which is checkable — [`ForceConstants::decay_ratio`]
//! reports it — and is the same condition every supercell phonon calculation
//! rests on.

use crate::error::Result;
use crate::math::Mat3;
use crate::params::Pm6Parameters;
use crate::pbc::gradient::periodic_gradient;
use crate::pbc::scf::PeriodicOptions;
use crate::pbc::Cell;
use crate::system::{Atom, Molecule};

/// Mass of element `z` in amu, from the parameter set in use.
///
/// Phonon frequencies scale as `1/√m`, so this is a physical input, not a convention —
/// which is why it now comes from one place. Until 0.2.6 the periodic code carried its own
/// hard-coded `[f64; 87]` table of standard atomic weights while the molecular vibrational
/// analysis read `Pm6Element::mass` (MOPAC's `ams`), and the two disagreed: Ti 47.90 vs
/// 47.867, H 1.00790 vs 1.008, Cl 35.453 vs 35.45. Small, but it meant the molecular limit
/// of a phonon calculation could not agree with the molecular calculation to better than
/// those ratios, and no test could have told you why.
///
/// The old table also ran out at `Z = 87` and returned a **1e-6 amu** floor past it, which
/// would have produced frequencies larger by a factor of ~7000 with nothing to say so.
/// An element the parameter set does not cover is now an error, as it is everywhere else.
pub fn atomic_mass(params: &Pm6Parameters, z: u8) -> Result<f64> {
    Ok(params.element(z)?.mass)
}

/// Masses (amu) for a list of atomic numbers, in order.
pub fn atomic_masses(params: &Pm6Parameters, numbers: &[u8]) -> Result<Vec<f64>> {
    numbers.iter().map(|z| atomic_mass(params, *z)).collect()
}

/// Real-space force constants `Φ(T)` for a periodic system.
#[derive(Clone, Debug)]
pub struct ForceConstants {
    /// Primitive-cell atomic numbers.
    pub numbers: Vec<u8>,
    /// Masses (amu) of those atoms, from the parameter set the constants were built with.
    /// Carried rather than looked up, so a `ForceConstants` cannot be mass-weighted with a
    /// different table from the one that produced it.
    pub masses: Vec<f64>,
    /// Primitive cell.
    pub cell: Cell,
    /// The supercell the constants were extracted from.
    pub supercell: [usize; 3],
    /// `(T, Φ(T))` with `Φ` stored as a `3N × 3N` block over primitive atoms,
    /// in eV/Bohr².
    pub blocks: Vec<([i32; 3], crate::linalg::Matrix)>,
    /// Whether [`enforce_acoustic_sum_rule`](Self::enforce_acoustic_sum_rule) has been applied.
    ///
    /// This is what licenses removing the acoustic branches at Γ: once the sum rule is
    /// imposed, a uniform translation is a null vector of `D(0)` **by construction**, and the
    /// nonzero value an eigensolver returns for it is roundoff. Without it — an Einstein
    /// solid, or any hand-built `Φ` — the translations are ordinary modes with real
    /// frequencies, and removing them would delete physics rather than noise.
    ///
    /// A flag rather than a tolerance on the measured residual: "is this zero by
    /// construction" is a fact about how the object was built, not about how small a number
    /// came out.
    pub acoustic_sum_rule_imposed: bool,
}

impl ForceConstants {
    fn natoms(&self) -> usize {
        self.numbers.len()
    }

    /// Largest force-constant magnitude at the supercell boundary, relative to
    /// the largest anywhere.
    ///
    /// The supercell interpolation is trustworthy when this is small: it says
    /// the force constants have decayed before the supercell wraps onto itself.
    /// A value near 1 means the supercell is too small and the phonon branches
    /// between commensurate `q` are not to be believed.
    ///
    /// `None` when nothing is repeated: a single cell has no boundary to have decayed at.
    pub fn decay_ratio(&self) -> Option<f64> {
        if self.supercell.iter().all(|&n| n <= 1) {
            return None;
        }
        let mut peak = 0.0_f64;
        let mut edge = 0.0_f64;
        for (t, m) in &self.blocks {
            let mag = m.as_slice().iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            peak = peak.max(mag);
            let at_edge = (0..3).any(|i| {
                // The outermost translation of an odd repeat is `(n − 1)/2`, of an even one `n/2`.
                self.supercell[i] > 1 && t[i].unsigned_abs() as usize * 2 + 1 >= self.supercell[i]
            });
            if at_edge {
                edge = edge.max(mag);
            }
        }
        Some(if peak > 0.0 { edge / peak } else { 0.0 })
    }

    /// Impose the acoustic sum rule: `Σ_{b,T} Φ_{aα,bβ}(T) = 0`, which is what
    /// makes a rigid translation cost no energy and the acoustic branches go to
    /// zero at Γ. Finite differences violate it slightly; the residual is
    /// absorbed into the on-site block.
    pub fn enforce_acoustic_sum_rule(&mut self) {
        let n = self.natoms();
        let home = match self.blocks.iter().position(|(t, _)| *t == [0, 0, 0]) {
            Some(i) => i,
            None => return,
        };
        for a in 0..n {
            for al in 0..3 {
                for be in 0..3 {
                    let mut sum = 0.0;
                    for (_, m) in &self.blocks {
                        for b in 0..n {
                            sum += m[(3 * a + al, 3 * b + be)];
                        }
                    }
                    self.blocks[home].1[(3 * a + al, 3 * a + be)] -= sum;
                }
            }
        }
        self.acoustic_sum_rule_imposed = true;
    }

    /// Dynamical matrix at `q` (fractional reciprocal coordinates), returned as
    /// `(Re D, Im D)` in eV/(Bohr²·amu).
    pub fn dynamical_matrix(
        &self,
        q_frac: [f64; 3],
    ) -> (crate::linalg::Matrix, crate::linalg::Matrix) {
        use crate::linalg::Matrix;
        let n = self.natoms();
        let ndof = 3 * n;
        let mut re = Matrix::zeros(ndof, ndof);
        let mut im = Matrix::zeros(ndof, ndof);
        let inv_sqrt_m: Vec<f64> = self.masses.iter().map(|m| 1.0 / m.sqrt()).collect();
        for (t, m) in &self.blocks {
            let phase = std::f64::consts::TAU
                * (q_frac[0] * t[0] as f64 + q_frac[1] * t[1] as f64 + q_frac[2] * t[2] as f64);
            let (c, s) = (phase.cos(), phase.sin());
            for a in 0..n {
                for b in 0..n {
                    let w = inv_sqrt_m[a] * inv_sqrt_m[b];
                    for al in 0..3 {
                        for be in 0..3 {
                            let v = m[(3 * a + al, 3 * b + be)] * w;
                            re[(3 * a + al, 3 * b + be)] += c * v;
                            im[(3 * a + al, 3 * b + be)] += s * v;
                        }
                    }
                }
            }
        }
        // Hermitise: finite-difference noise can leave a tiny non-Hermitian part,
        // which would otherwise produce complex frequencies.
        for i in 0..ndof {
            for j in 0..i {
                let r = 0.5 * (re[(i, j)] + re[(j, i)]);
                re[(i, j)] = r;
                re[(j, i)] = r;
                let a = 0.5 * (im[(i, j)] - im[(j, i)]);
                im[(i, j)] = a;
                im[(j, i)] = -a;
            }
            im[(i, i)] = 0.0;
        }
        (re, im)
    }

    /// The three mass-weighted uniform translations, orthonormalized.
    ///
    /// After [`enforce_acoustic_sum_rule`](Self::enforce_acoustic_sum_rule) these are exact
    /// null vectors of `D(0)`: `Σ_{b,T} Φ_{aα,bβ}(T) = 0` is precisely the statement that
    /// moving every atom by the same vector costs nothing. All three, in every
    /// dimensionality — a uniform translation changes no interatomic distance, to an image
    /// or otherwise, so a wire and a slab have three acoustic branches just as a crystal does.
    fn translation_null_space(&self) -> Vec<Vec<f64>> {
        let n = self.natoms();
        let ndof = 3 * n;
        let mut basis = Vec::with_capacity(3);
        for alpha in 0..3 {
            let mut v = vec![0.0; ndof];
            for (a, m) in self.masses.iter().enumerate() {
                v[3 * a + alpha] = m.sqrt();
            }
            let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 {
                for x in v.iter_mut() {
                    *x /= norm;
                }
                basis.push(v);
            }
        }
        basis
    }

    /// Phonon frequencies at `q`, in cm⁻¹ (negative = imaginary).
    ///
    /// **At the zone centre the acoustic branches come back as exactly `0.0`.** They are
    /// analytically zero there — the acoustic sum rule makes a uniform translation a null
    /// vector of `D(0)` — but a Hermitian eigensolver working on a matrix whose null space is
    /// zero to ~1e-12 returns them at ~1e-6 eV/(Bohr²·amu), which the square root turns into a
    /// few thousandths of a cm⁻¹ carrying whatever sign the roundoff had. Reporting
    /// `-0.002128 cm⁻¹` for a mode that is zero by construction is noise presented as an
    /// imaginary frequency.
    ///
    /// So at `q = 0` the matrix is diagonalized **in the complement** of the translation
    /// subspace and the three zeros are re-inserted, the same construction the molecular
    /// vibrational analysis uses. Nothing is selected by size: the null vectors are known in
    /// closed form, so this removes the modes that are zero rather than the modes that are
    /// small. How well the sum rule actually held is still reported, by
    /// [`acoustic_residual_cm`], which measures it before the projection.
    ///
    /// Away from `q = 0` there is no null space to remove and nothing is projected.
    pub fn frequencies_cm(&self, q_frac: [f64; 3]) -> Result<Vec<f64>> {
        Ok(self.modes(q_frac)?.frequencies_cm)
    }

    /// Frequencies **and** mass-weighted polarization vectors at `q`.
    ///
    /// One **column** per mode, split into real and imaginary parts: `D(q)` is Hermitian away
    /// from Γ because a travelling wave carries a phase between atoms, and the real part alone
    /// is a standing wave.
    ///
    /// The supercell route returned frequencies only until 0.2.6, so anything that needed to
    /// know *what moves* — an animation, a mode assignment, an irreducible-representation
    /// label — had to go through `phonons_dfpt` or rebuild the dynamical matrix by hand.
    /// [`Self::frequencies_cm`] is now this with the vectors dropped, so the two cannot
    /// disagree about ordering or about the zone-centre projection.
    pub fn modes(&self, q_frac: [f64; 3]) -> Result<SampledModes> {
        let (re, im) = self.dynamical_matrix(q_frac);
        let zone_centre = q_frac.iter().all(|c| (c - c.round()).abs() < 1.0e-12);
        if !(zone_centre && self.acoustic_sum_rule_imposed) {
            let (vals, vr, vi) = crate::linalg::hermitian_eigen(&re, &im)?;
            // `hermitian_eigen` returns ascending eigenvalues and `eigenvalue_to_cm` is
            // monotonic (a sign-preserving square root), so the frequencies come out sorted
            // and the columns already match them.
            return Ok(SampledModes {
                frequencies_cm: vals.into_iter().map(eigenvalue_to_cm).collect(),
                vectors: (vr, vi),
            });
        }
        // At the zone centre `D` is real symmetric; the imaginary part is zero by construction
        // and has already been antisymmetrised to exactly zero on the diagonal.
        let null = self.translation_null_space();
        let ndof = 3 * self.natoms();
        let q = crate::hessian::complement_basis(&null, ndof);
        let m = q.len();
        let mut reduced = crate::linalg::Matrix::zeros(m, m);
        for (r, qr) in q.iter().enumerate() {
            for (c, qc) in q.iter().enumerate() {
                let mut s = 0.0;
                for (i, qri) in qr.iter().enumerate() {
                    for (j, qcj) in qc.iter().enumerate() {
                        s += qri * re[(i, j)] * qcj;
                    }
                }
                reduced[(r, c)] = s;
            }
        }
        for i in 0..m {
            for j in 0..i {
                let v = 0.5 * (reduced[(i, j)] + reduced[(j, i)]);
                reduced[(i, j)] = v;
                reduced[(j, i)] = v;
            }
        }
        let (vals, vecs) = crate::linalg::symmetric_eigen(&reduced)?;

        // Frequencies and vectors together, so the sort below cannot separate them. The
        // rigid-body null vectors are the zero modes and are already orthonormal; the rest come
        // back from the complement as `Q v`.
        let mut modes: Vec<(f64, Vec<f64>)> = Vec::with_capacity(ndof);
        for n in &null {
            modes.push((0.0, n.clone()));
        }
        for (k, lambda) in vals.iter().enumerate() {
            let mut v = vec![0.0; ndof];
            for (r, qr) in q.iter().enumerate() {
                let c = vecs[(r, k)];
                for (i, qri) in qr.iter().enumerate() {
                    v[i] += c * qri;
                }
            }
            modes.push((eigenvalue_to_cm(*lambda), v));
        }
        modes.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut vr = crate::linalg::Matrix::zeros(ndof, ndof);
        let vi = crate::linalg::Matrix::zeros(ndof, ndof);
        let mut out = Vec::with_capacity(ndof);
        for (col, (f, v)) in modes.into_iter().enumerate() {
            out.push(f);
            for (i, x) in v.into_iter().enumerate() {
                vr[(i, col)] = x;
            }
        }
        // Real at the zone centre: `D(0)` is real symmetric, which is why the projection above
        // is done on the real part alone.
        Ok(SampledModes {
            frequencies_cm: out,
            vectors: (vr, vi),
        })
    }

    /// Frequencies along a path of `q` points.
    pub fn band_structure(&self, path: &[[f64; 3]]) -> Result<Vec<Vec<f64>>> {
        path.iter().map(|q| self.frequencies_cm(*q)).collect()
    }
}

/// What [`ForceConstants::modes`] returns: a spectrum and the motions that go with it.
#[derive(Clone, Debug)]
pub struct SampledModes {
    /// Ascending, in cm⁻¹, with imaginary modes carried as negative numbers.
    pub frequencies_cm: Vec<f64>,
    /// Mass-weighted polarization vectors, one **column** per mode, as `(Re, Im)`.
    pub vectors: (crate::linalg::Matrix, crate::linalg::Matrix),
}

/// Convert a mass-weighted eigenvalue (eV/(Bohr²·amu)) to cm⁻¹, keeping the sign
/// so an unstable mode reads as negative.
pub fn eigenvalue_to_cm(lambda: f64) -> f64 {
    // Same constant as the molecular path, adjusted from Ångström to Bohr.
    let ang2 = lambda / (crate::constants::PM6_A0 * crate::constants::PM6_A0);
    let s = if ang2 < 0.0 { -1.0 } else { 1.0 };
    s * ang2.abs().sqrt() * crate::hessian::SQRT_EV_PER_ANG2_AMU_TO_CM
}

/// A translation of the primitive cell, taken modulo a supercell of `n` cells into `[-n/2, n/2]`.
pub(crate) fn fold_translation(v: i32, n: usize) -> i32 {
    if n <= 1 {
        return 0;
    }
    let n = n as i32;
    let mut x = v % n;
    if x > n / 2 {
        x -= n;
    }
    if x < -(n / 2) {
        x += n;
    }
    x
}

/// Build a supercell molecule and cell from a primitive one.
pub fn build_supercell(
    molecule: &Molecule,
    cell: &Cell,
    n: [usize; 3],
) -> (Molecule, Cell, Vec<[i32; 3]>) {
    let mut atoms = Vec::new();
    let mut origin_cell = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let t = [i as i32, j as i32, k as i32];
                let shift = cell.translation(t);
                for a in &molecule.atoms {
                    atoms.push(Atom {
                        z: a.z,
                        position: a.position + shift,
                    });
                    origin_cell.push(t);
                }
            }
        }
    }
    let super_cell = Cell {
        vectors: Mat3::from_columns(
            cell.vector(0) * n[0] as f64,
            cell.vector(1) * n[1] as f64,
            cell.vector(2) * n[2] as f64,
        ),
        pbc: cell.pbc,
    };
    (Molecule::new(atoms), super_cell, origin_cell)
}

/// How the supercell's electronic structure is sampled while the force
/// constants are being built.
///
/// The supercell fixes the *range* of `Φ(T)`; the Brillouin-zone sampling fixes
/// the accuracy of the electronic structure at each displacement. They are
/// separate choices, and conflating them forces a user with a small primitive
/// cell into a needlessly large supercell just to make Γ legitimate.
#[derive(Debug, Clone)]
pub enum PhononSampling {
    /// Γ only. Valid when the supercell is larger than the integral cutoff —
    /// which `run_pm6_periodic` checks rather than assumes.
    Gamma(Box<PeriodicOptions>),
    /// A Monkhorst–Pack mesh over the supercell's own zone. Use
    /// [`PhononSampling::from_primitive_mesh`] to fold a mesh chosen for the
    /// primitive cell.
    Kpoints(Box<crate::pbc::kscf::KpointOptions>),
}

impl PhononSampling {
    /// Fold a k-mesh chosen for the *primitive* cell onto a supercell.
    ///
    /// A supercell repeated `n` times along an axis folds that axis of the zone
    /// by `n`, so `n_k` primitive points are already covered by `ceil(n_k / n)`
    /// supercell points. Rounding up rather than down keeps the sampling at
    /// least as fine as the caller asked for.
    pub fn from_primitive_mesh(
        base: &crate::pbc::kscf::KpointOptions,
        supercell_cell: &Cell,
        grid: [usize; 3],
        n_rep: [usize; 3],
        gamma_centred: bool,
    ) -> Self {
        let folded = [
            grid[0].div_ceil(n_rep[0].max(1)).max(1),
            grid[1].div_ceil(n_rep[1].max(1)).max(1),
            grid[2].div_ceil(n_rep[2].max(1)).max(1),
        ];
        let mut opts = base.clone();
        opts.mesh = crate::pbc::KMesh::monkhorst_pack(supercell_cell, folded, gamma_centred);
        Self::Kpoints(Box::new(opts))
    }

    /// The same settings for `cells` copies of the cell: each copy brings its charge and its
    /// unpaired electrons, all parallel, as they are in the periodic solution of the one cell.
    /// The image pairs in range are those of the undisplaced `supercell` in every displacement.
    fn for_supercell(
        &self,
        molecule: &Molecule,
        supercell: &Molecule,
        supercell_cell: &Cell,
        cells: usize,
    ) -> Result<Self> {
        let mut out = self.clone();
        let (scf, pairs_as_at) = match &mut out {
            Self::Gamma(o) => (&mut o.scf, &mut o.pairs_as_at),
            Self::Kpoints(o) => (&mut o.scf, &mut o.pairs_as_at),
        };
        *pairs_as_at = Some(std::sync::Arc::new(crate::neighbors::PairsOf {
            positions: supercell.atoms.iter().map(|a| a.position).collect(),
            cell: *supercell_cell,
        }));
        let (charge, multiplicity) = crate::scf::charge_and_multiplicity(molecule, scf)?;
        scf.charge = charge * cells as f64;
        scf.multiplicity = (multiplicity - 1) * cells + 1;
        Ok(out)
    }

    fn gradient(&self, molecule: &Molecule, params: &Pm6Parameters, cell: &Cell) -> Result<Vec3s> {
        match self {
            Self::Gamma(o) => Ok(periodic_gradient(molecule, params, cell, o)?.gradient),
            Self::Kpoints(o) => {
                Ok(crate::pbc::kgradient::kpoint_gradient(molecule, params, cell, o)?.gradient)
            }
        }
    }
}

type Vec3s = Vec<crate::math::Vec3>;

/// Compute real-space force constants by central differences of the analytic
/// periodic forces in a supercell.
///
/// `supercell` is the repetition along each lattice direction; a non-periodic
/// axis is forced to 1. The charge and multiplicity in `options` are those of one cell.
pub fn force_constants(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
    supercell: [usize; 3],
    step: f64,
) -> Result<ForceConstants> {
    force_constants_sampled(
        molecule,
        params,
        cell,
        &PhononSampling::Gamma(Box::new(options.clone())),
        supercell,
        step,
    )
}

/// [`force_constants`], with the Brillouin-zone sampling of the displaced
/// supercells left to the caller.
pub fn force_constants_sampled(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    sampling: &PhononSampling,
    supercell: [usize; 3],
    step: f64,
) -> Result<ForceConstants> {
    use crate::linalg::Matrix;
    let n_rep = [
        if cell.pbc[0] { supercell[0].max(1) } else { 1 },
        if cell.pbc[1] { supercell[1].max(1) } else { 1 },
        if cell.pbc[2] { supercell[2].max(1) } else { 1 },
    ];
    let nprim = molecule.atoms.len();
    let (sc_mol, sc_cell, origin) = build_supercell(molecule, cell, n_rep);
    if let PhononSampling::Gamma(o) = sampling {
        // The displaced supercells do not check it.
        let mut at_rest = PeriodicOptions::clone(o);
        let (charge, multiplicity) = crate::scf::charge_and_multiplicity(molecule, &o.scf)?;
        let cells: usize = n_rep.iter().product();
        at_rest.scf.charge = charge * cells as f64;
        at_rest.scf.multiplicity = (multiplicity - 1) * cells + 1;
        if !o.allow_undersampled_cell {
            crate::pbc::scf::run_pm6_periodic(&sc_mol, params, &sc_cell, &at_rest)?;
        }
    }
    let sampling = sampling.for_supercell(molecule, &sc_mol, &sc_cell, n_rep.iter().product())?;

    // Distinct translations, folded into the supercell's periodic range so that
    // e.g. T = 2 in a 3-cell supercell is recorded as -1.
    let mut translations: Vec<[i32; 3]> = Vec::new();
    for t in &origin {
        let f = [
            fold_translation(t[0], n_rep[0]),
            fold_translation(t[1], n_rep[1]),
            fold_translation(t[2], n_rep[2]),
        ];
        if !translations.contains(&f) {
            translations.push(f);
        }
    }
    let mut blocks: Vec<([i32; 3], Matrix)> = translations
        .iter()
        .map(|t| (*t, Matrix::zeros(3 * nprim, 3 * nprim)))
        .collect();

    for a in 0..nprim {
        for al in 0..3 {
            let mut plus = sc_mol.clone();
            let mut minus = sc_mol.clone();
            let bump = |m: &mut Molecule, s: f64| match al {
                0 => m.atoms[a].position.x += s,
                1 => m.atoms[a].position.y += s,
                _ => m.atoms[a].position.z += s,
            };
            bump(&mut plus, step);
            bump(&mut minus, -step);
            let gp = sampling.gradient(&plus, params, &sc_cell)?;
            let gm = sampling.gradient(&minus, params, &sc_cell)?;
            // Phi = d2E/du_a du_b = d(dE/du_b)/du_a.
            for (idx, t) in origin.iter().enumerate() {
                let b = idx % nprim;
                let f = [
                    fold_translation(t[0], n_rep[0]),
                    fold_translation(t[1], n_rep[1]),
                    fold_translation(t[2], n_rep[2]),
                ];
                let slot = blocks.iter().position(|(tt, _)| *tt == f).expect("slot");
                for be in 0..3 {
                    let d = (gp[idx].get(be) - gm[idx].get(be)) / (2.0 * step);
                    blocks[slot].1[(3 * a + al, 3 * b + be)] += d;
                }
            }
        }
    }

    let numbers: Vec<u8> = molecule.atoms.iter().map(|at| at.z).collect();
    let mut fc = ForceConstants {
        masses: atomic_masses(params, &numbers)?,
        numbers,
        cell: *cell,
        supercell: n_rep,
        blocks,
        acoustic_sum_rule_imposed: false,
    };
    fc.enforce_acoustic_sum_rule();
    Ok(fc)
}

/// How many imaginary branches the thermodynamic sums had to skip, and the worst of them.
///
/// The harmonic partition function is undefined for an imaginary mode — `ln(1 − e^{−ħω/kT})`
/// has no real value — so every code drops them, and this one did too, silently. That turns
/// "this structure is not a minimum" into a plausible-looking zero-point energy. The count
/// travels with the number now, and
/// reaches the API and both CLIs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkippedModes {
    /// Branches with `ω < 0`, summed with their `q`-point weights as a fraction of all
    /// branches; `0.0` for a stable structure.
    pub fraction: f64,
    /// The most negative frequency encountered, in cm⁻¹ (`0.0` when there are none).
    pub worst_cm: f64,
    /// Plain count over the sampled `q` points, unweighted.
    pub count: usize,
}

impl SkippedModes {
    fn see(&mut self, f: f64, weight: f64, per_q: f64) {
        if f < -NO_VIBRATION_CM {
            self.fraction += weight * per_q;
            self.worst_cm = self.worst_cm.min(f);
            self.count += 1;
        }
    }
}

/// Zero-point energy (eV per cell) from frequencies on a `q` mesh, and what it skipped.
pub fn zero_point_energy_reported(
    fc: &ForceConstants,
    mesh: &crate::pbc::KMesh,
) -> Result<(f64, SkippedModes)> {
    let mut zpe = 0.0;
    let mut skipped = SkippedModes::default();
    let per_q = 1.0 / (3.0 * fc.natoms() as f64).max(1.0);
    for k in &mesh.points {
        for f in fc.frequencies_cm(k.frac)? {
            skipped.see(f, k.weight, per_q);
            if f > NO_VIBRATION_CM {
                zpe += 0.5 * k.weight * f * CM_TO_EV;
            }
        }
    }
    Ok((zpe, skipped))
}

/// Zero-point energy (eV per cell) from frequencies on a `q` mesh.
pub fn zero_point_energy(fc: &ForceConstants, mesh: &crate::pbc::KMesh) -> Result<f64> {
    Ok(zero_point_energy_reported(fc, mesh)?.0)
}

/// Harmonic vibrational free energy (eV per cell) at `t_kelvin`, and what it skipped.
pub fn vibrational_free_energy_reported(
    fc: &ForceConstants,
    mesh: &crate::pbc::KMesh,
    t_kelvin: f64,
) -> Result<(f64, SkippedModes)> {
    const KB_EV: f64 = 8.617_333_262e-5;
    let mut f_total = 0.0;
    let mut skipped = SkippedModes::default();
    let per_q = 1.0 / (3.0 * fc.natoms() as f64).max(1.0);
    for k in &mesh.points {
        for f in fc.frequencies_cm(k.frac)? {
            skipped.see(f, k.weight, per_q);
            if f <= NO_VIBRATION_CM {
                continue;
            }
            let e = f * CM_TO_EV;
            f_total += k.weight * 0.5 * e;
            if t_kelvin > 0.0 {
                let x = e / (KB_EV * t_kelvin);
                // `ħω/kT > 60` makes `e^{−x}` underflow the log; the term is then zero to
                // machine precision. An overflow guard, not a mode filter.
                if x < 60.0 {
                    f_total += k.weight * KB_EV * t_kelvin * (1.0 - (-x).exp()).ln();
                }
            }
        }
    }
    Ok((f_total, skipped))
}

/// Harmonic vibrational free energy (eV per cell) at temperature `t_kelvin`.
pub fn vibrational_free_energy(
    fc: &ForceConstants,
    mesh: &crate::pbc::KMesh,
    t_kelvin: f64,
) -> Result<f64> {
    Ok(vibrational_free_energy_reported(fc, mesh, t_kelvin)?.0)
}

/// Below this (cm⁻¹) a mode is a translation of the crystal and its frequency rounding error. Along an
/// axis that the supercell does not repeat, the force constants say so at every `q`, not only at Γ.
const NO_VIBRATION_CM: f64 = 0.01;

/// One wavenumber in eV.
const CM_TO_EV: f64 = 1.239_841_984e-4;

/// How far the acoustic modes at Γ are from zero, **before** they are projected out.
///
/// `frequencies_cm` reports them as exactly `0.0`, because they are zero analytically and
/// what an eigensolver returns for them is roundoff. This is the diagnostic that says whether
/// they deserved to be: it is the Rayleigh quotient `tᵀ D(0) t` on each of the three
/// normalized mass-weighted translations, converted to cm⁻¹ — the acoustic frequency an
/// unprojected diagonalization would have found, and a direct measure of how well
/// `Σ_{b,T} Φ(T) = 0` actually holds.
///
/// It used to be "the largest of the `dimensionality()` frequencies smallest in magnitude",
/// which identified the acoustic branches by size. That is the same guess this release
/// removes elsewhere, and it also under-counted: a wire and a slab have three acoustic
/// branches, not one and two — a uniform translation changes no distance whichever way it
/// points.
pub fn acoustic_residual_cm(fc: &ForceConstants) -> Result<f64> {
    let (re, _im) = fc.dynamical_matrix([0.0; 3]);
    let mut worst = 0.0_f64;
    for t in fc.translation_null_space() {
        let mut rayleigh = 0.0;
        for (i, ti) in t.iter().enumerate() {
            for (j, tj) in t.iter().enumerate() {
                rayleigh += ti * re[(i, j)] * tj;
            }
        }
        worst = worst.max(eigenvalue_to_cm(rayleigh).abs());
    }
    Ok(worst)
}

/// The ingredients of the non-analytic LO–TO term: Born effective charges and `ε∞`.
///
/// Build it from [`crate::pbc::born_charges`] and [`crate::pbc::dielectric_tensor`], which is
/// the point — the splitting is exactly as good as those two, and both are validated against
/// independent routes.
#[derive(Clone, Debug)]
pub struct LoToTerm {
    /// One `3 × 3` per primitive-cell atom, in electrons, ordered as the force constants are.
    pub born: Vec<crate::pbc::hessian::Tensor3>,
    /// The high-frequency (clamped-ion) dielectric tensor.
    pub eps_inf: crate::pbc::hessian::Tensor3,
}

impl LoToTerm {
    /// `max |Σ_a Z*_a|`, the Born-charge sum rule residual, in electrons.
    ///
    /// A non-zero value goes straight into a spurious splitting of the *acoustic* branches,
    /// because the non-analytic term is built from `Σ_a (q̂·Z*_a)` and a rigid translation
    /// should produce nothing. [`ForceConstants::dynamical_matrix_at_gamma_along`] refuses a
    /// term whose residual is large for that reason.
    pub fn sum_rule_residual(&self) -> f64 {
        crate::pbc::response::born_charge_sum_rule(&self.born, 0.0)
    }
}

impl ForceConstants {
    /// The dynamical matrix at Γ **approached along `direction`**, including the non-analytic
    /// LO–TO term.
    ///
    /// # Why this needs a direction at all
    ///
    /// In a polar crystal a longitudinal optical phonon carries a macroscopic electric field,
    /// and the energy that field costs does not vanish as `q → 0` — it depends on the direction
    /// of approach and not on `|q|`. So `D(q)` has no limit at Γ: it has one limit per
    /// direction, which is what "non-analytic" names. The term added here is
    ///
    /// ```text
    /// D^NA_{aα,bβ} = (4π/Ω) (q̂·Z*_a)_α (q̂·Z*_b)_β / (q̂·ε∞·q̂) / √(M_a M_b)
    /// ```
    ///
    /// It is a rank-one outer product, so it lifts exactly one branch — the longitudinal one —
    /// and leaves the transverse branches where they were. That is the LO–TO splitting.
    ///
    /// # Do not use this with DFPT
    ///
    /// [`crate::pbc::dfpt`]'s `D(q)` **already carries the long-range term**; it is computed at
    /// a finite `q` through the Ewald kernel rather than taken at Γ, so the splitting is
    /// already in the answer and adding this on top would count it twice. That is why this
    /// method lives on [`ForceConstants`] — the supercell object, whose finite differences
    /// cannot see a field that a finite supercell does not support — and why there is no
    /// equivalent on `DfptResult`. `the_dfpt_route_already_carries_the_long_range_term` pins
    /// that the DFPT path really does contain it, so the separation is a tested fact rather
    /// than a comment.
    pub fn dynamical_matrix_at_gamma_along(
        &self,
        direction: crate::math::Vec3,
        lo_to: &LoToTerm,
    ) -> Result<(crate::linalg::Matrix, crate::linalg::Matrix)> {
        use crate::error::Pm6Error;

        let n = self.natoms();
        if lo_to.born.len() != n {
            return Err(Pm6Error::InvalidInput(format!(
                "the LO–TO term has {} Born charge tensors for {n} atoms",
                lo_to.born.len()
            )));
        }
        if self.cell.dimensionality() != 3 {
            return Err(Pm6Error::InvalidInput(
                "the non-analytic term uses the 3-D depolarizing field 4π/Ω; for a slab or a \
                 chain the macroscopic field of a longitudinal mode is not that, and no \
                 direction-independent `ε∞` describes it"
                    .to_string(),
            ));
        }
        let norm = direction.norm();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(Pm6Error::InvalidInput(
                "the LO–TO term needs a direction of approach to Γ, and this one has no length"
                    .to_string(),
            ));
        }
        // A sum rule violation would split the acoustic branches, which is unphysical and is
        // the usual sign that the response was under-converged rather than that the crystal is
        // interesting.
        let residual = lo_to.sum_rule_residual();
        if residual > 1.0e-2 {
            return Err(Pm6Error::InvalidInput(format!(
                "the Born charges sum to {residual:.3e} e rather than zero, which would split \
                 the acoustic branches; converge the response further before applying LO–TO"
            )));
        }

        let q = direction * (1.0 / norm);
        let qv = [q.x, q.y, q.z];
        // `q̂·ε∞·q̂`, the screening the macroscopic field feels along this direction.
        let mut screen = 0.0;
        for (a, row) in lo_to.eps_inf.iter().enumerate() {
            for (b, v) in row.iter().enumerate() {
                screen += qv[a] * v * qv[b];
            }
        }
        if !screen.is_finite() || screen <= 0.0 {
            return Err(Pm6Error::InvalidInput(format!(
                "q̂·ε∞·q̂ = {screen:.3e} along this direction, so the macroscopic field is not \
                 screened by a positive dielectric constant"
            )));
        }

        // `(q̂·Z*_a)_α = Σ_γ q̂_γ Z*_{a,γα}`, one vector per atom.
        let qz: Vec<[f64; 3]> = lo_to
            .born
            .iter()
            .map(|z| {
                let mut v = [0.0_f64; 3];
                for (gamma, row) in z.iter().enumerate() {
                    for (alpha, zab) in row.iter().enumerate() {
                        v[alpha] += qv[gamma] * zab;
                    }
                }
                v
            })
            .collect();

        let (mut re, im) = self.dynamical_matrix([0.0; 3]);
        let inv_sqrt_m: Vec<f64> = self.masses.iter().map(|m| 1.0 / m.sqrt()).collect();
        // `e²/Bohr` is one Hartree, so `4π/Ω` in Bohr⁻³ against `e²` lands in Hartree/Bohr²;
        // `PM6_EV` takes it to the eV/Bohr² the force constants are in.
        let prefactor =
            4.0 * std::f64::consts::PI / self.cell.volume() * crate::constants::PM6_EV / screen;
        for a in 0..n {
            for b in 0..n {
                let w = prefactor * inv_sqrt_m[a] * inv_sqrt_m[b];
                for al in 0..3 {
                    for be in 0..3 {
                        re[(3 * a + al, 3 * b + be)] += w * qz[a][al] * qz[b][be];
                    }
                }
            }
        }
        Ok((re, im))
    }

    /// Frequencies at Γ approached along `direction`, in cm⁻¹, with the LO–TO splitting.
    ///
    /// See [`ForceConstants::dynamical_matrix_at_gamma_along`] — in particular its warning
    /// about not stacking this on top of the DFPT route.
    pub fn frequencies_at_gamma_along(
        &self,
        direction: crate::math::Vec3,
        lo_to: &LoToTerm,
    ) -> Result<Vec<f64>> {
        let (re, im) = self.dynamical_matrix_at_gamma_along(direction, lo_to)?;
        let (vals, _, _) = crate::linalg::hermitian_eigen(&re, &im)?;
        Ok(vals.into_iter().map(eigenvalue_to_cm).collect())
    }
}

#[cfg(test)]
mod lo_to_tests {
    use super::*;
    use crate::linalg::Matrix;
    use crate::math::Vec3;
    use crate::pbc::kpoints::KMesh;
    use crate::pbc::kscf::KpointOptions;

    /// One HF unit in a cubic cell: polar, three-dimensional, and two atoms, which is the
    /// smallest thing that can have an LO–TO splitting at all.
    fn polar_cell() -> (Molecule, Cell) {
        let mol = Molecule::from_xyz_str("2\nhf\nH 0.0 0.0 0.0\nF 0.95 0.0 0.0\n", 0.0).unwrap();
        (mol, Cell::cubic(9.0))
    }

    /// A diagonal force-constant set: two independent Einstein oscillators.
    ///
    /// Constructed rather than computed on purpose. The point of this test is the *term*, and
    /// a diagonal `Φ` makes every unperturbed frequency known in closed form, so a shift can be
    /// attributed to the non-analytic piece and to nothing else.
    fn einstein(numbers: Vec<u8>, cell: Cell, k: f64) -> ForceConstants {
        let n = numbers.len();
        let mut phi = Matrix::zeros(3 * n, 3 * n);
        for i in 0..3 * n {
            phi[(i, i)] = k;
        }
        ForceConstants {
            masses: test_masses(&numbers),
            numbers,
            cell,
            supercell: [1, 1, 1],
            blocks: vec![([0, 0, 0], phi)],
            // Hand-built, so the sum rule holds (`bound_pair`) or does not (`einstein`) as an
            // analytic fact about the fixture; either way nothing is projected out.
            acoustic_sum_rule_imposed: false,
        }
    }

    /// Masses from the standard parameter set, for the hand-built fixtures above.
    fn test_masses(numbers: &[u8]) -> Vec<f64> {
        let params = Pm6Parameters::standard().unwrap();
        atomic_masses(&params, numbers).unwrap()
    }

    /// A force-constant set that obeys the acoustic sum rule: `Φ = k(2δ_ab − 1)δ_αβ`.
    ///
    /// Two atoms bound to each other and to nothing else, so the row sums vanish and the
    /// spectrum is three zeros and three degenerate optical modes. That degeneracy is what
    /// makes the LO–TO splitting visible as a splitting rather than as a shift.
    fn bound_pair(numbers: Vec<u8>, cell: Cell, k: f64) -> ForceConstants {
        let n = numbers.len();
        let mut phi = Matrix::zeros(3 * n, 3 * n);
        for a in 0..n {
            for b in 0..n {
                let s = if a == b { k } else { -k / (n - 1) as f64 };
                for al in 0..3 {
                    phi[(3 * a + al, 3 * b + al)] = s;
                }
            }
        }
        ForceConstants {
            masses: test_masses(&numbers),
            numbers,
            cell,
            supercell: [1, 1, 1],
            blocks: vec![([0, 0, 0], phi)],
            // Hand-built, so the sum rule holds (`bound_pair`) or does not (`einstein`) as an
            // analytic fact about the fixture; either way nothing is projected out.
            acoustic_sum_rule_imposed: false,
        }
    }

    /// The term splits the degenerate optical triplet into one LO and two TO, and leaves the
    /// three acoustic modes at zero.
    ///
    /// This is the whole physical content of LO–TO, and both halves are structural rather than
    /// numerical. The term is an outer product `(q̂·Z*)⊗(q̂·Z*)`, so it touches one direction
    /// and the transverse pair cannot move; and its null space contains the acoustic
    /// eigenvector `(√m_a)` precisely because `Σ_a Z*_a = 0`, so a broken sum rule would show
    /// up here as acoustic modes lifting off zero. A term that was isotropic, or that got the
    /// mass weighting wrong, would fail one or the other.
    #[test]
    fn the_term_splits_the_optical_triplet_and_spares_the_acoustic_modes() {
        let (_, cell) = polar_cell();
        let fc = bound_pair(vec![1, 9], cell, 2.0);
        let z = 0.4_f64;
        let diag = |v: f64| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
        let lo_to = LoToTerm {
            born: vec![diag(z), diag(-z)],
            eps_inf: diag(2.0),
        };

        let plain = fc.frequencies_cm([0.0; 3]).unwrap();
        let split = fc
            .frequencies_at_gamma_along(Vec3::new(1.0, 0.0, 0.0), &lo_to)
            .unwrap();
        eprintln!("  Γ   : {plain:?}");
        eprintln!("  Γ+NA: {split:?}");

        // Three acoustic zeros, untouched by the term: `Σ_a Z*_a = 0` puts the acoustic
        // eigenvector `(√m_a)` in the null space of `(q̂·Z*)⊗(q̂·Z*)`.
        //
        // The bar is the *unperturbed* residual rather than zero. A frequency is the square
        // root of an eigenvalue, so the eigensolver's floor at 1e-30 eV/(Bohr²·amu) is already
        // a few times 1e-5 cm⁻¹ here; asserting against zero would be asserting against that
        // floor rather than against the physics.
        let before = plain.iter().take(3).fold(0.0_f64, |m, f| m.max(f.abs()));
        let after_acoustic = split.iter().take(3).fold(0.0_f64, |m, f| m.max(f.abs()));
        eprintln!("  acoustic residual: {before:.2e} → {after_acoustic:.2e} cm⁻¹");
        assert!(
            after_acoustic < before.max(1.0e-4) * 10.0,
            "the acoustic modes went from {before:.3e} to {after_acoustic:.3e} cm⁻¹; the Born \
             sum rule should have kept the term out of that subspace entirely"
        );
        // Of the three optical modes, two stay put (transverse) and one rises (longitudinal).
        let optical: Vec<f64> = plain.iter().skip(3).cloned().collect();
        let after: Vec<f64> = split.iter().skip(3).cloned().collect();
        assert!(
            (optical[0] - optical[2]).abs() < 1.0e-6,
            "the unperturbed optical modes are not degenerate: {optical:?}"
        );
        assert!(
            (after[0] - optical[0]).abs() < 1.0e-6 && (after[1] - optical[0]).abs() < 1.0e-6,
            "the transverse modes moved: {after:?} against {optical:?}"
        );
        let splitting = after[2] - after[0];
        eprintln!("  LO–TO splitting: {splitting:.2} cm⁻¹");
        assert!(
            splitting > 1.0,
            "the longitudinal mode was not lifted: LO {} vs TO {}",
            after[2],
            after[0]
        );
    }

    /// The size of the splitting matches the closed form, evaluated independently here.
    ///
    /// With a diagonal `Φ = k·I` the mass-weighted matrix is diagonal too, so the LO
    /// eigenvalue is `k/m + (4π/Ω)·Σ_a (q̂·Z*_a)²/m_a / (q̂·ε∞·q̂)` — arithmetic this test does
    /// itself, from the same inputs but not through the same code.
    #[test]
    fn the_splitting_matches_the_closed_form() {
        let (_, cell) = polar_cell();
        let k = 2.0_f64;
        let fc = einstein(vec![1, 9], cell, k);
        let z = 0.4_f64;
        let eps = 2.0_f64;
        let diag = |v: f64| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
        let lo_to = LoToTerm {
            born: vec![diag(z), diag(-z)],
            eps_inf: diag(eps),
        };

        let m = test_masses(&[1, 9]);
        let (m_h, m_f) = (m[0], m[1]);
        // The 2×2 block along the field direction, built here from scratch.
        let pre = 4.0 * std::f64::consts::PI / cell.volume() * crate::constants::PM6_EV / eps;
        let d00 = k / m_h + pre * z * z / m_h;
        let d11 = k / m_f + pre * z * z / m_f;
        let d01 = pre * (z) * (-z) / (m_h * m_f).sqrt();
        // Larger root of the 2×2 symmetric block.
        let tr = d00 + d11;
        let det = d00 * d11 - d01 * d01;
        let expected = eigenvalue_to_cm(0.5 * (tr + (tr * tr - 4.0 * det).sqrt()));

        let split = fc
            .frequencies_at_gamma_along(Vec3::new(1.0, 0.0, 0.0), &lo_to)
            .unwrap();
        let lifted = split.iter().cloned().fold(f64::MIN, f64::max);
        eprintln!("  LO {lifted:.6} cm⁻¹, closed form {expected:.6} cm⁻¹");
        assert!(
            (lifted - expected).abs() < 1.0e-6,
            "LO came out at {lifted} cm⁻¹ against the closed form's {expected}"
        );
    }

    /// Zero Born charges mean no macroscopic field and no splitting, in any direction.
    #[test]
    fn a_non_polar_cell_has_no_splitting() {
        let (_, cell) = polar_cell();
        let fc = einstein(vec![1, 9], cell, 2.0);
        let zero = [[0.0; 3]; 3];
        let lo_to = LoToTerm {
            born: vec![zero, zero],
            eps_inf: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let plain = fc.frequencies_cm([0.0; 3]).unwrap();
        for dir in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        ] {
            let split = fc.frequencies_at_gamma_along(dir, &lo_to).unwrap();
            for (p, s) in plain.iter().zip(&split) {
                assert!((p - s).abs() < 1.0e-9, "{p} vs {s}");
            }
        }
    }

    /// Born charges that do not sum to zero would split the *acoustic* branches, so the term
    /// refuses them rather than producing a plausible-looking spectrum.
    #[test]
    fn a_broken_sum_rule_is_refused() {
        let (_, cell) = polar_cell();
        let fc = einstein(vec![1, 9], cell, 2.0);
        let diag = |v: f64| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
        let lo_to = LoToTerm {
            born: vec![diag(0.4), diag(-0.2)],
            eps_inf: diag(2.0),
        };
        let err = fc
            .frequencies_at_gamma_along(Vec3::new(1.0, 0.0, 0.0), &lo_to)
            .unwrap_err()
            .to_string();
        eprintln!("  refusal: {err}");
        assert!(err.contains("acoustic"), "{err}");
    }

    /// A slab or a chain is refused: `4π/Ω` is the depolarizing field of a three-dimensional
    /// array, and there is no direction-independent `ε∞` in lower dimensionality.
    #[test]
    fn lower_dimensionality_is_refused() {
        let (_, cube) = polar_cell();
        let slab = cube.with_pbc([true, true, false]);
        let fc = einstein(vec![1, 9], slab, 2.0);
        let diag = |v: f64| [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]];
        let lo_to = LoToTerm {
            born: vec![diag(0.4), diag(-0.4)],
            eps_inf: diag(2.0),
        };
        let err = fc
            .frequencies_at_gamma_along(Vec3::new(1.0, 0.0, 0.0), &lo_to)
            .unwrap_err()
            .to_string();
        eprintln!("  refusal: {err}");
        assert!(err.contains("slab") || err.contains("chain"), "{err}");
    }

    /// **The separation between the two routes, as a test rather than a comment.**
    ///
    /// The DFPT `D(q)` already contains the long-range electrostatics, which is why LO–TO must
    /// never be added on top of it. Asserting that in prose is worth nothing; this switches
    /// [`crate::pbc::dfpt::LongRange`] off and shows the zone-centre spectrum moves. If it ever
    /// stopped moving, the term would have gone missing from the DFPT path and the advice in
    /// `dynamical_matrix_at_gamma_along` would have quietly become wrong in the other direction.
    #[test]
    fn the_dfpt_route_already_carries_the_long_range_term() {
        use crate::pbc::dfpt::{frequencies_dfpt, DfptOptions, LongRange};

        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = polar_cell();
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
        opts.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());
        // The question here is whether `D(q)` contains the long-range term at all, which is a
        // difference between two runs on the *same* mesh. Zone convergence would cancel out of
        // it even if the mesh were dense, so a coarse one is the right choice and says so.
        opts.allow_undersampled_cell = true;

        let with = DfptOptions {
            long_range: LongRange::Auto,
            ..DfptOptions::default()
        };
        let without = DfptOptions {
            long_range: LongRange::Off,
            ..DfptOptions::default()
        };
        let q = [0.5, 0.0, 0.0];
        let a = frequencies_dfpt(&mol, &params, &cell, &opts, q, &with).unwrap();
        let b = frequencies_dfpt(&mol, &params, &cell, &opts, q, &without).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        eprintln!("  long-range term moves the DFPT spectrum by {worst:.3} cm⁻¹");
        assert!(
            worst > 1.0,
            "switching the long-range term off changed the DFPT spectrum by only \
             {worst:.3e} cm⁻¹, so `D(q)` may no longer contain it"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(n: usize, spacing: f64) -> Molecule {
        let mut s = format!("{}\nchain\n", 2 * n);
        for k in 0..n {
            let x = k as f64 * spacing;
            s.push_str(&format!("H {:.6} 0.0 0.0\nF {:.6} 0.0 0.0\n", x, x + 0.95));
        }
        Molecule::from_xyz_str(&s, 0.0).unwrap()
    }

    fn setup() -> (Molecule, Pm6Parameters, Cell, PeriodicOptions) {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        // A 1D HF chain, one unit per cell, with a large enough repeat that
        // Gamma-only sampling of the supercell is valid.
        let mol = chain(1, 20.0);
        let cell = Cell::orthorhombic(20.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);
        (mol, params, cell, PeriodicOptions::default())
    }

    /// Sampling a supercell with `n` k-points is the same physics as sampling a
    /// supercell `n` times larger at Γ, and the test of that is the dynamical
    /// matrix at the `q` both routes represent exactly.
    ///
    /// This is the identity the whole [`PhononSampling::Kpoints`] path rests on:
    /// it is what lets a small primitive cell get converged force constants
    /// without a supercell large enough to make Γ legitimate. A fold done the
    /// wrong way round — dividing where it should multiply — still produces
    /// plausible frequencies, so only a comparison catches it.
    ///
    /// The comparison is on `D(q)`, not on `Φ(T)` block by block. A supercell
    /// aliases force constants longer-ranged than itself onto the translations
    /// it does carry, so the two routes hold genuinely different `Φ(T)` — here
    /// they differ by 2e-4 eV/Bohr². What survives the aliasing is
    /// `Σ_T e^{iq·T} Φ(T)` at every `q` commensurate with the smaller supercell,
    /// because there the phase factor is itself periodic over the fold. That is
    /// the property supercell phonons rest on, so it is the one to assert.
    #[test]
    fn kpoint_sampling_matches_a_larger_supercell_at_gamma() {
        let (mol, params, cell, opts) = setup();
        let step = 1.0e-3;

        // Two cells of the chain, sampled with 2 k-points: four cells' worth of
        // electronic structure, with Φ recorded over two translations.
        let sc_cell =
            Cell::new(cell.vector(0) * 2.0, cell.vector(1), cell.vector(2)).with_pbc(cell.pbc);
        let mut base = crate::pbc::kscf::KpointOptions::new(crate::pbc::KMesh::gamma());
        base.scf = opts.scf.clone();
        let sampled =
            PhononSampling::from_primitive_mesh(&base, &sc_cell, [4, 1, 1], [2, 1, 1], true);
        let with_k = force_constants_sampled(&mol, &params, &cell, &sampled, [2, 1, 1], step)
            .expect("k-sampled force constants");

        assert!(
            matches!(sampled, PhononSampling::Kpoints(_)),
            "a mesh coarser than the supercell must still sample, not fall back to Γ"
        );

        // Four cells at Γ: the same electronic structure, reached the expensive
        // way.
        let at_gamma = force_constants(&mol, &params, &cell, &opts, [4, 1, 1], step)
            .expect("Γ force constants");

        // q = 0 and q = 1/2 are commensurate with the two-cell supercell, so
        // both routes are exact there and must agree.
        let mut worst = 0.0_f64;
        for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
            let a = with_k.frequencies_cm(q).expect("k-sampled frequencies");
            let b = at_gamma.frequencies_cm(q).expect("Γ frequencies");
            assert_eq!(a.len(), b.len());
            let d = a
                .iter()
                .zip(&b)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            eprintln!("q = {q:?}: worst |Δν| {d:.4} cm^-1");
            worst = worst.max(d);
        }
        assert!(
            worst < 1.0,
            "k-sampled and Γ frequencies disagree by {worst:.4} cm^-1 at a \
             commensurate q, which means the mesh fold is wrong"
        );
    }

    /// The acoustic sum rule must hold after enforcement: a rigid translation
    /// costs nothing, so the acoustic branches vanish at Γ.
    #[test]
    fn acoustic_modes_vanish_at_gamma() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let residual = acoustic_residual_cm(&fc).expect("gamma");
        eprintln!("acoustic residual at Γ: {residual:.4} cm^-1");
        assert!(
            residual < 5.0,
            "acoustic mode at Γ should vanish, residual {residual:.3} cm^-1"
        );
    }

    /// The sum rule itself, checked directly on the force constants.
    #[test]
    fn force_constants_satisfy_the_sum_rule() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let n = fc.numbers.len();
        let mut worst = 0.0_f64;
        for a in 0..n {
            for al in 0..3 {
                for be in 0..3 {
                    let mut sum = 0.0;
                    for (_, m) in &fc.blocks {
                        for b in 0..n {
                            sum += m[(3 * a + al, 3 * b + be)];
                        }
                    }
                    worst = worst.max(sum.abs());
                }
            }
        }
        assert!(worst < 1.0e-10, "acoustic sum rule violated by {worst:.3e}");
    }

    /// The dynamical matrix must be Hermitian at every `q`, which is what makes
    /// the frequencies real.
    #[test]
    fn dynamical_matrix_is_hermitian() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        for q in [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [-0.13, 0.0, 0.0],
        ] {
            let (re, im) = fc.dynamical_matrix(q);
            let n = re.rows;
            for i in 0..n {
                for j in 0..n {
                    assert!((re[(i, j)] - re[(j, i)]).abs() < 1.0e-12, "q {q:?}");
                    assert!((im[(i, j)] + im[(j, i)]).abs() < 1.0e-12, "q {q:?}");
                }
            }
        }
    }

    /// `D(q)` and `D(−q)` are complex conjugates, so the frequencies must match.
    #[test]
    fn frequencies_are_symmetric_in_q() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        for q in [0.13_f64, 0.25, 0.4] {
            let a = fc.frequencies_cm([q, 0.0, 0.0]).unwrap();
            let b = fc.frequencies_cm([-q, 0.0, 0.0]).unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1.0e-6, "w(q) != w(-q) at {q}: {x} vs {y}");
            }
        }
    }

    /// A band structure evaluates at arbitrary `q`, which is the whole point.
    #[test]
    fn band_structure_runs_along_a_path() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let path: Vec<[f64; 3]> = (0..=10)
            .map(|i| [0.5 * i as f64 / 10.0, 0.0, 0.0])
            .collect();
        let bands = fc.band_structure(&path).expect("bands");
        assert_eq!(bands.len(), path.len());
        assert!(bands.iter().all(|b| b.len() == 3 * fc.numbers.len()));
        assert!(bands.iter().flatten().all(|f| f.is_finite()));
        // The optical branch of an H-F chain is a real stretch: high frequency.
        let top = bands
            .iter()
            .flatten()
            .fold(f64::NEG_INFINITY, |m, f| m.max(*f));
        assert!(
            top > 1000.0,
            "an H-F stretch should be well above 1000 cm^-1, got {top:.1}"
        );
    }

    /// Zero-point energy must be positive and finite.
    #[test]
    fn thermodynamics_are_sane() {
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let mesh = crate::pbc::KMesh::monkhorst_pack(&cell, [4, 1, 1], true);
        let zpe = zero_point_energy(&fc, &mesh).expect("zpe");
        assert!(zpe > 0.0 && zpe.is_finite(), "ZPE {zpe}");
        // Free energy must fall with temperature.
        let f0 = vibrational_free_energy(&fc, &mesh, 0.0).unwrap();
        let f300 = vibrational_free_energy(&fc, &mesh, 300.0).unwrap();
        let f1000 = vibrational_free_energy(&fc, &mesh, 1000.0).unwrap();
        assert!(
            f1000 < f300 && f300 <= f0 + 1.0e-12,
            "vibrational free energy should decrease with T: {f0} {f300} {f1000}"
        );
        assert!((f0 - zpe).abs() < 1.0e-9, "F(0 K) must equal the ZPE");
    }

    /// An **independent** check that the whole chain is right: a chain of
    /// widely separated HF units is physically a set of isolated molecules, so
    /// its Γ optical mode must equal the isolated molecule's stretch computed by
    /// the (separately validated) molecular Hessian.
    ///
    /// Nothing about this comparison reuses the periodic machinery, so it tests
    /// the force constants, the mass weighting, the dynamical matrix and the
    /// eigenvalue-to-wavenumber conversion all at once.
    #[test]
    fn isolated_chain_reproduces_the_molecular_frequency() {
        use crate::hessian::vibrational_analysis;
        use crate::scf::Pm6Options;
        let (mol, params, cell, opts) = setup();
        let fc = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let periodic = fc.frequencies_cm([0.0; 3]).expect("gamma");
        let optical = periodic.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        // The same HF unit as an isolated molecule.
        let hf = Molecule::from_xyz_str("2\nhf\nH 0.0 0.0 0.0\nF 0.95 0.0 0.0\n", 0.0).unwrap();
        let vib = vibrational_analysis(&hf, &params, &Pm6Options::default(), 1.0e-3)
            .expect("molecular frequencies");
        let molecular = vib
            .vibrational_frequencies_cm()
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);

        eprintln!(
            "H-F stretch: periodic Γ optical {optical:.2} cm^-1, isolated molecule \
             {molecular:.2} cm^-1, difference {:.2}",
            optical - molecular
        );
        let rel = (optical - molecular).abs() / molecular.abs().max(1.0);
        assert!(
            rel < 0.02,
            "a 20 A chain should reproduce the isolated H-F stretch: {optical:.2} vs \
             {molecular:.2} cm^-1 ({:.1}% apart)",
            100.0 * rel
        );
    }

    #[test]
    fn decay_ratio_reports_supercell_adequacy() {
        let (mol, params, cell, opts) = setup();
        let small = force_constants(&mol, &params, &cell, &opts, [2, 1, 1], 1.0e-3).expect("fc");
        let ratio = small.decay_ratio().expect("the cell is repeated");
        eprintln!("force-constant decay ratio at the supercell edge: {ratio:.3e}");
        assert!((0.0..=1.0).contains(&ratio));
        // Widely separated HF units: the force constants must have decayed.
        assert!(
            ratio < 0.1,
            "a 20 A repeat should give well-decayed force constants, ratio {ratio:.3e}"
        );
        // The outermost translation of an odd repeat is an edge too, and a cell that is not
        // repeated has none.
        let mut odd = small.clone();
        odd.supercell = [3, 1, 1];
        assert_eq!(odd.decay_ratio(), Some(ratio));
        odd.supercell = [1; 3];
        assert_eq!(odd.decay_ratio(), None);
    }
}
