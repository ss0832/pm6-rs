// SPDX-License-Identifier: GPL-3.0-or-later

//! Statements about the integer bookkeeping that are proven, not sampled.
//!
//! [Kani](https://model-checking.github.io/kani/) translates each harness and the code it calls into
//! a formula over every value of its inputs and shows that no assertion in it, no index, no overflow
//! check and no `unwrap` can fail. Run `cargo kani`; nothing here is part of a normal build.
//!
//! What is proven holds for the range written in the harness (`kani::assume`), which is also given in
//! `docs/scope.md`. Nothing is proven about the chemistry or about rounding: those are what the
//! tests are for.

use crate::dc::periodic::canonical_slot;
use crate::hessian::{checked_workspace_bytes, cphf_chunk_size};
use crate::integrals::pack;
use crate::integrals_d::{indexd, indx};
use crate::linalg::Matrix;
use crate::neighbors::is_lexicographically_positive;
use crate::pbc::kpoints::mp_coordinate;
use crate::pbc::phonon::fold_translation;
use crate::scf::Pm6Options;
use crate::scf_engine::Tri;

/// Two pairs of orbitals share a place exactly if they are the same pair, and the pairs below `n`
/// fill the places below `n (n + 1) / 2`. For indices below 4096.
#[kani::proof]
fn packed_pairs_do_not_collide() {
    let [a, b, c, d]: [u16; 4] = kani::any();
    let [a, b, c, d] = [a, b, c, d].map(usize::from);
    let n: usize = usize::from(kani::any::<u16>());
    kani::assume(n <= 4096 && a < n && b < n && c < n && d < n);
    let same = (a == c && b == d) || (a == d && b == c);
    assert_eq!(pack(a, b) == pack(c, d), same);
    assert!(pack(a, b) < n * (n + 1) / 2);
}

/// Both numberings of the 45 pairs of the nine spd orbitals, which count from 1, use each number
/// once. The one that runs along rows is that of the s and p orbitals, shifted.
#[kani::proof]
fn the_two_pair_numberings_of_a_d_shell_do_not_collide() {
    let [a, b, c, d]: [usize; 4] = kani::any();
    kani::assume([a, b, c, d].iter().all(|x| (1..=9).contains(x)));
    let same = (a == c && b == d) || (a == d && b == c);
    for number in [indx, indexd] {
        assert_eq!(number(a, b) == number(c, d), same);
        assert!((1..=45).contains(&number(a, b)));
    }
    assert_eq!(indx(a, b), pack(a - 1, b - 1) + 1);
}

fn translation() -> [i32; 3] {
    let t: [i32; 3] = kani::any();
    kani::assume(t.iter().all(|&x| x != i32::MIN));
    t
}

/// Of a translation and its negative the neighbour list keeps exactly one, and neither only for the
/// home cell. For all translations whose negative exists.
#[kani::proof]
fn one_of_two_opposite_images_is_kept() {
    let t = translation();
    let negated = t.map(|x| -x);
    let kept = (
        is_lexicographically_positive(t),
        is_lexicographically_positive(negated),
    );
    if t == [0, 0, 0] {
        assert_eq!(kept, (false, false));
    } else {
        assert!(kept.0 != kept.1);
    }
}

/// `(a, b, T)` and `(b, a, −T)` are one block of a crystal and get one slot, and nothing else shares
/// it. For all atoms and all translations whose negative exists.
#[kani::proof]
fn a_block_and_its_mirror_share_one_slot() {
    let (a, b): (usize, usize) = kani::any();
    let t = translation();
    let slot = canonical_slot(a, b, t);
    if t != [0, 0, 0] {
        assert_eq!(slot, canonical_slot(b, a, t.map(|x| -x)));
    }
    let (c, d): (usize, usize) = kani::any();
    let u = translation();
    if canonical_slot(c, d, u) == slot {
        assert!((c, d, u) == (a, b, t) || (c, d, u) == (b, a, t.map(|x| -x)));
    }
}

/// The coordinates of a mesh of up to 24 points lie in `[−1/2, 1/2)`, no two are alike, and with
/// each its negative belongs to the mesh, which is what folding by time reversal rests on.
#[kani::proof]
fn a_mesh_is_its_own_time_reversal() {
    let (r, s, n): (u8, u8, u8) = kani::any();
    let gamma_centred: bool = kani::any();
    kani::assume(0 < n && n <= 24 && r < n && s < n);
    let at = |r: u8| mp_coordinate(usize::from(r), usize::from(n), gamma_centred);
    let x = at(r);
    assert!((-0.5..0.5).contains(&x));
    if r != s {
        assert!((x - at(s)).abs() > 0.04);
    }
    let mirror = if gamma_centred {
        (n - r) % n
    } else {
        n - 1 - r
    };
    let sum = x + at(mirror);
    assert!(sum.abs() < 1.0e-9 || (sum + 1.0).abs() < 1.0e-9);
}

/// The cells of a supercell of up to 1024 cells along an axis stay apart when their translations are
/// folded, each onto a translation that differs from it by whole supercells.
#[kani::proof]
fn folded_translations_do_not_collide() {
    let (v, w, n): (u16, u16, u16) = kani::any();
    kani::assume(0 < n && n <= 1024 && v < n && w < n);
    let (v, w, m) = (i32::from(v), i32::from(w), i32::from(n));
    let x = fold_translation(v, usize::from(n));
    assert!(x == v || x == v - m);
    assert!(2 * x.abs() <= m);
    assert_eq!(x == fold_translation(w, usize::from(n)), v == w);
}

/// A workspace is counted exactly, or as larger than any budget if the count does not fit. For three
/// extents below 2¹⁶ exactly, and never a panic for any.
#[kani::proof]
#[kani::unwind(5)]
fn a_workspace_is_counted_or_too_large() {
    let n: [usize; 3] = kani::any();
    let bytes = checked_workspace_bytes(&n);
    if n.iter().all(|&x| x < 1 << 16) {
        assert_eq!(bytes, n[0] * n[1] * n[2]);
    }
}

/// What a DIIS history keeps of a symmetric or antisymmetric matrix is all of it, bit by bit. For the
/// 2 × 2 and 3 × 3 matrices of any numbers.
fn a_packed_matrix_comes_back(n: usize, symmetric: bool) {
    let kind = if symmetric {
        Tri::Symmetric
    } else {
        Tri::Antisymmetric
    };
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v: f64 = kani::any();
            kani::assume(!v.is_nan());
            if i != j {
                m[(i, j)] = v;
                m[(j, i)] = if symmetric { v } else { -v };
            } else if symmetric {
                m[(i, i)] = v;
            }
        }
    }
    let packed = kind.pack(&m);
    assert_eq!(packed.len(), kind.len(n));
    let back = kind.unpack(&packed, n);
    for i in 0..n {
        for j in 0..n {
            assert!(back[(i, j)] == m[(i, j)]);
        }
    }
}

#[kani::proof]
#[kani::unwind(10)]
fn a_packed_symmetric_matrix_comes_back() {
    a_packed_matrix_comes_back(2, true);
    a_packed_matrix_comes_back(3, true);
}

#[kani::proof]
#[kani::unwind(10)]
fn a_packed_antisymmetric_matrix_comes_back() {
    a_packed_matrix_comes_back(2, false);
    a_packed_matrix_comes_back(3, false);
}

/// The responses that a Hessian solves at a time fit into the memory that is left, there is at least
/// one of them, and no more than there are coordinates. For budgets up to 3 MB, and responses of a
/// whole number of 16 kB blocks.
#[kani::proof]
#[kani::unwind(4)]
fn a_chunk_of_responses_fits_the_budget() {
    let (megabytes, blocks, ndof): (u8, u8, u8) = kani::any();
    kani::assume(0 < megabytes && megabytes <= 3 && 0 < ndof && 0 < blocks);
    let resident = usize::from(kani::any::<u8>()) << 14;
    let options = Pm6Options {
        hessian_memory_mb: usize::from(megabytes),
        ..Pm6Options::default()
    };
    let each = usize::from(blocks) << 14;
    let budget = usize::from(megabytes) << 20;
    match cphf_chunk_size(&options, "", usize::from(ndof), resident, each) {
        Ok(chunk) => {
            assert!(1 <= chunk && chunk <= usize::from(ndof) && chunk <= 96);
            assert!(resident + chunk * each <= budget);
        }
        Err(e) => {
            assert!(resident + each > budget);
            std::mem::forget(e);
        }
    }
}
