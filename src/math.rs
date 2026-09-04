// SPDX-License-Identifier: GPL-3.0-or-later

//! Small 3-vector / 3×3-matrix algebra.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
    #[inline]
    pub fn norm2(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n <= f64::EPSILON {
            Self::zero()
        } else {
            self / n
        }
    }
    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub fn get(self, i: usize) -> f64 {
        match i {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}
impl Add for Mat3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::from_columns(
            self.col[0] + rhs.col[0],
            self.col[1] + rhs.col[1],
            self.col[2] + rhs.col[2],
        )
    }
}
impl Sub for Mat3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::from_columns(
            self.col[0] - rhs.col[0],
            self.col[1] - rhs.col[1],
            self.col[2] - rhs.col[2],
        )
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}
impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl Mul<Vec3> for f64 {
    type Output = Vec3;
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs * self
    }
}
impl Div<f64> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

/// Column-major 3×3 matrix (three column vectors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub col: [Vec3; 3],
}

impl Mat3 {
    #[inline]
    pub const fn from_columns(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self { col: [a, b, c] }
    }
    #[inline]
    pub fn zero() -> Self {
        Self::from_columns(Vec3::zero(), Vec3::zero(), Vec3::zero())
    }
    #[inline]
    pub fn identity() -> Self {
        Self::from_columns(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        )
    }
    #[inline]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        self.col[0] * v.x + self.col[1] * v.y + self.col[2] * v.z
    }
    /// Row `i` (the matrix is stored by columns).
    #[inline]
    pub fn row(self, i: usize) -> Vec3 {
        Vec3::new(self.col[0].get(i), self.col[1].get(i), self.col[2].get(i))
    }
    #[inline]
    pub fn transpose(self) -> Self {
        Self::from_columns(self.row(0), self.row(1), self.row(2))
    }
    /// Matrix product `self · rhs`.
    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        Self::from_columns(
            self.mul_vec(rhs.col[0]),
            self.mul_vec(rhs.col[1]),
            self.mul_vec(rhs.col[2]),
        )
    }
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::from_columns(self.col[0] * s, self.col[1] * s, self.col[2] * s)
    }
    /// Signed determinant; for a lattice matrix this is the (signed) cell volume.
    #[inline]
    pub fn det(self) -> f64 {
        self.col[0].dot(self.col[1].cross(self.col[2]))
    }
    /// Matrix inverse, or `None` when the determinant is negligible.
    #[allow(clippy::wrong_self_convention)] // `Mat3` is `Copy`; taking self by value is cheapest
    pub fn inverse(self) -> Option<Self> {
        let d = self.det();
        if d.abs() <= 1.0e-14 {
            return None;
        }
        let inv = 1.0 / d;
        // Rows of the inverse are the scaled cross products of the columns.
        let r0 = self.col[1].cross(self.col[2]) * inv;
        let r1 = self.col[2].cross(self.col[0]) * inv;
        let r2 = self.col[0].cross(self.col[1]) * inv;
        // `r0..r2` are rows; store them as columns of the transpose.
        Some(Self::from_columns(r0, r1, r2).transpose())
    }
}
