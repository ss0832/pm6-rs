// SPDX-License-Identifier: GPL-3.0-or-later

//! Rigid rotations of a molecule and what they do to its Hessian, for the tests.

use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::system::Molecule;

/// `Rz(g)·Ry(b)·Rx(a)` rotation matrix (rows = output axes).
pub(crate) fn euler_rotation(a: f64, b: f64, g: f64) -> [[f64; 3]; 3] {
    let (ca, sa) = (a.cos(), a.sin());
    let (cb, sb) = (b.cos(), b.sin());
    let (cg, sg) = (g.cos(), g.sin());
    [
        [cg * cb, cg * sb * sa - sg * ca, cg * sb * ca + sg * sa],
        [sg * cb, sg * sb * sa + cg * ca, sg * sb * ca - cg * sa],
        [-sb, cb * sa, cb * ca],
    ]
}

/// Apply a 3×3 rotation to a vector.
pub(crate) fn rot_apply(r0: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r0[0][0] * v.x + r0[0][1] * v.y + r0[0][2] * v.z,
        r0[1][0] * v.x + r0[1][1] * v.y + r0[1][2] * v.z,
        r0[2][0] * v.x + r0[2][1] * v.y + r0[2][2] * v.z,
    )
}

/// A copy of `molecule` with every atomic position rotated by `r0`.
pub(crate) fn rotate_molecule(molecule: &Molecule, r0: &[[f64; 3]; 3]) -> Molecule {
    let mut m = molecule.clone();
    for atom in &mut m.atoms {
        atom.position = rot_apply(r0, atom.position);
    }
    m
}

/// Map a Hessian computed in a rotated frame back to the original Cartesian frame:
/// `H[iα,jβ] = Σ_{γδ} R0[γ,α] H_rot[iγ,jδ] R0[δ,β]` (rigid-rotation covariance of the energy).
pub(crate) fn back_rotate_hessian(h_rot: &Matrix, r0: &[[f64; 3]; 3]) -> Matrix {
    let n = h_rot.rows;
    let nat = n / 3;
    let mut h = Matrix::zeros(n, n);
    for ia in 0..nat {
        for ja in 0..nat {
            let mut blk = [[0.0f64; 3]; 3];
            for (g, brow) in blk.iter_mut().enumerate() {
                for (d, bv) in brow.iter_mut().enumerate() {
                    *bv = h_rot[(3 * ia + g, 3 * ja + d)];
                }
            }
            for al in 0..3 {
                for be in 0..3 {
                    let mut acc = 0.0;
                    for g in 0..3 {
                        for d in 0..3 {
                            acc += r0[g][al] * blk[g][d] * r0[d][be];
                        }
                    }
                    h[(3 * ia + al, 3 * ja + be)] = acc;
                }
            }
        }
    }
    h
}
