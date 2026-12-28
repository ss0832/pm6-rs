// SPDX-License-Identifier: GPL-3.0-or-later

//! Molecular geometry and XYZ I/O — PM6 here is a molecular (non-periodic) method.
//!
//! Positions are stored in **Bohr** internally. `from_xyz_*` reads Ångström by
//! default (the XYZ convention) and converts on input.

use crate::constants::ANGSTROM_TO_BOHR;
use crate::error::{Pm6Error, Result};
use crate::math::Vec3;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Atom {
    pub z: u8,
    /// Position in Bohr.
    pub position: Vec3,
}

#[derive(Clone, Debug)]
pub struct Molecule {
    pub atoms: Vec<Atom>,
    /// Total molecular charge (electrons removed = positive).
    pub charge: f64,
    /// Spin multiplicity (2S+1). 1 = closed-shell singlet.
    pub multiplicity: usize,
}

impl Molecule {
    pub fn new(atoms: Vec<Atom>) -> Self {
        Self {
            atoms,
            charge: 0.0,
            multiplicity: 1,
        }
    }

    pub fn with_charge(mut self, charge: f64) -> Self {
        self.charge = charge;
        self
    }

    pub fn with_multiplicity(mut self, multiplicity: usize) -> Self {
        self.multiplicity = multiplicity.max(1);
        self
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Sum of atomic numbers (used to derive the electron count).
    pub fn total_nuclear_charge(&self) -> u32 {
        self.atoms.iter().map(|a| a.z as u32).sum()
    }

    pub fn from_xyz_file(path: impl AsRef<Path>, charge: f64) -> Result<Self> {
        Self::from_xyz_str(&fs::read_to_string(path)?, charge)
    }

    /// Parse a standard XYZ block. Coordinates are Ångström and converted to Bohr.
    pub fn from_xyz_str(text: &str, charge: f64) -> Result<Self> {
        // Strip a UTF-8 BOM. Windows editors and PowerShell write one by
        // default, and it lands on the atom count, where it would be reported
        // as an invalid atom count rather than as an encoding artefact.
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        let natoms_line = lines
            .next()
            .ok_or_else(|| Pm6Error::InvalidInput("empty XYZ".to_string()))?;
        let natoms = natoms_line
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .parse::<usize>()
            .map_err(|_| {
                Pm6Error::InvalidInput(format!("invalid XYZ atom count: {natoms_line}"))
            })?;
        if natoms == 0 {
            return Err(Pm6Error::InvalidInput(
                "the XYZ file has no atoms".to_string(),
            ));
        }
        let (element, xyz) = columns(lines.next().unwrap_or_default())?;
        // The count is only a claim until the lines are there.
        let mut atoms = Vec::new();
        for idx in 0..natoms {
            let line_no = idx + 3;
            let line = lines
                .next()
                .ok_or_else(|| Pm6Error::InvalidInput(format!("XYZ ended before atom {idx}")))?;
            let parts = line.split_whitespace().collect::<Vec<_>>();
            let needed = (element + 1).max(xyz + 3);
            if parts.len() < needed {
                return Err(Pm6Error::InvalidInput(format!(
                    "XYZ line {line_no} has fewer than {needed} fields"
                )));
            }
            let z = symbol_to_z(parts[element]).ok_or_else(|| {
                Pm6Error::InvalidInput(format!(
                    "unknown element on line {line_no}: {}",
                    parts[element]
                ))
            })?;
            let position = Vec3::new(
                parse_f64(parts[xyz], line_no)?,
                parse_f64(parts[xyz + 1], line_no)?,
                parse_f64(parts[xyz + 2], line_no)?,
            ) * ANGSTROM_TO_BOHR;
            atoms.push(Atom { z, position });
        }
        Ok(Self {
            atoms,
            charge,
            multiplicity: 1,
        })
    }
}

/// `key="value"` or `key=value` in the comment line of an extended-XYZ file, whatever the case of
/// the key; `None` if it is not there.
pub fn comment_value<'a>(comment: &'a str, key: &str) -> Result<Option<&'a str>> {
    let lower = comment.to_ascii_lowercase();
    let wanted = key.to_ascii_lowercase();
    let mut from = 0;
    while let Some(found) = lower[from..].find(&wanted) {
        let start = from + found;
        from = start + wanted.len();
        if start > 0 && !lower.as_bytes()[start - 1].is_ascii_whitespace() {
            continue;
        }
        // Blanks may stand on either side of the sign.
        let Some(rest) = comment[from..].trim_start().strip_prefix('=') else {
            continue;
        };
        let rest = rest.trim_start();
        let value = match rest.strip_prefix('"') {
            Some(quoted) => quoted.split_once('"').map(|(v, _)| v),
            None => rest.split_whitespace().next(),
        };
        return value.map(Some).ok_or_else(|| {
            Pm6Error::InvalidInput(format!("cannot read {key}= in the XYZ comment line"))
        });
    }
    Ok(None)
}

/// The columns of the element and of the first coordinate: 0 and 1, unless the comment line has a
/// `Properties=species:S:1:pos:R:3` that says otherwise.
fn columns(comment: &str) -> Result<(usize, usize)> {
    let Some(properties) = comment_value(comment, "Properties")? else {
        return Ok((0, 1));
    };
    let (mut element, mut position, mut column) = (None, None, 0usize);
    let fields: Vec<&str> = properties.split(':').collect();
    for field in fields.chunks(3) {
        match field[0].to_ascii_lowercase().as_str() {
            "species" => element = Some(column),
            "z" if element.is_none() => element = Some(column),
            "pos" => position = Some(column),
            _ => {}
        }
        column += field
            .get(2)
            .and_then(|w| w.parse::<u16>().ok())
            .ok_or_else(|| bad_properties(properties))? as usize;
    }
    element
        .zip(position)
        .ok_or_else(|| bad_properties(properties))
}

fn bad_properties(properties: &str) -> Pm6Error {
    Pm6Error::InvalidInput(format!(
        "cannot read Properties={properties} in the XYZ comment"
    ))
}

fn parse_f64(token: &str, line: usize) -> Result<f64> {
    token.parse::<f64>().map_err(|_| Pm6Error::Parse {
        line,
        message: format!("invalid floating point value: {token}"),
    })
}

pub fn symbol_to_z(sym: &str) -> Option<u8> {
    if let Ok(z) = sym.parse::<u8>() {
        if (1..=86).contains(&z) {
            return Some(z);
        }
    }
    let s = normalize_symbol(sym);
    ELEMENTS
        .iter()
        .position(|&x| x == s.as_str())
        .filter(|&i| i > 0)
        .map(|i| i as u8)
}

pub fn z_to_symbol(z: u8) -> Option<&'static str> {
    ELEMENTS.get(z as usize).copied().filter(|s| !s.is_empty())
}

fn normalize_symbol(sym: &str) -> String {
    let mut chars = sym.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::new();
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c.to_ascii_lowercase());
            }
            out
        }
        None => String::new(),
    }
}

pub const ELEMENTS: [&str; 87] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
];

#[cfg(test)]
mod tests {
    use super::*;

    const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

    #[test]
    fn a_utf8_bom_does_not_break_the_atom_count() {
        // Every Windows tool that writes UTF-8 writes this BOM, so a file that
        // round-trips through Notepad or PowerShell arrives with one.
        let with_bom = format!("\u{feff}{WATER}");
        let plain = Molecule::from_xyz_str(WATER, 0.0).expect("plain XYZ parses");
        let bom = Molecule::from_xyz_str(&with_bom, 0.0).expect("BOM-prefixed XYZ parses");
        assert_eq!(bom.atoms.len(), plain.atoms.len());
        for (b, p) in bom.atoms.iter().zip(&plain.atoms) {
            assert_eq!(b.z, p.z);
            assert_eq!(b.position, p.position);
        }
    }

    #[test]
    fn the_comment_line_says_which_column_is_which() {
        let text = "1\nLattice=\"4 0 0 0 4 0 0 0 4\" Properties=id:I:1:pos:R:3:species:S:1 pbc=\"T T F\"\n\
                    7 1.0 2.0 3.0 He\n";
        let m = Molecule::from_xyz_str(text, 0.0).unwrap();
        assert_eq!(m.atoms[0].z, 2);
        assert!((m.atoms[0].position.z / ANGSTROM_TO_BOHR - 3.0).abs() < 1.0e-12);
        let comment = text.lines().nth(1).unwrap();
        assert_eq!(comment_value(comment, "PBC").unwrap(), Some("T T F"));
        assert_eq!(comment_value(comment, "attice").unwrap(), None);
        let spaced = "Lattice = \"20 0 0 0 20 0 0 0 20\" pbc =T";
        assert_eq!(
            comment_value(spaced, "Lattice").unwrap(),
            Some("20 0 0 0 20 0 0 0 20")
        );
        assert_eq!(comment_value(spaced, "pbc").unwrap(), Some("T"));
        assert!(comment_value("Lattice=\"4 0 0", "Lattice").is_err());
    }

    #[test]
    fn a_truncated_file_is_an_error_whatever_count_it_claims() {
        assert!(Molecule::from_xyz_str("4\n\nO 0 0 0\n", 0.0).is_err());
        assert!(Molecule::from_xyz_str("18446744073709551615\n\nO 0 0 0\n", 0.0).is_err());
    }
}
