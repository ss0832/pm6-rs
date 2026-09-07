// SPDX-License-Identifier: GPL-3.0-or-later
//! Attribution and licensing, asserted rather than remembered.
//!
//! Every claim here is an obligation someone else's licence places on this project, and every
//! one of them was at some point *not* met — the MOPAC copyright line was absent from the
//! repository entirely, the third-party licence texts reached the source distribution but not
//! the wheel, and one extraction tool had no SPDX header. None of those is visible from
//! running the code, which is exactly why they need a test rather than a habit.
//!
//! Deliberately filesystem tests rather than unit tests: what is being checked is what the
//! repository *contains*, not what any function computes.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("{} is missing or unreadable: {e}", rel))
}

/// Every scientific upstream directory, its licence text, and its notice.
///
/// `rust-crates` is deliberately not here: it is a linking obligation rather than a scientific
/// one, it is generated rather than written, and it has its own tests below.
const UPSTREAMS: [&str; 4] = ["mopac", "pyseqm", "dftd3", "h_bonds4"];

#[test]
fn this_project_carries_its_own_licence() {
    let text = read("LICENSE");
    assert!(
        text.contains("GNU GENERAL PUBLIC LICENSE") && text.contains("Version 3"),
        "LICENSE is not the GPL-3.0 text the package metadata claims"
    );
}

/// Each upstream has a notice, and the two that are directly licensed here have a licence text.
///
/// `dftd3` and `h_bonds4` reach this project *through* MOPAC and carry no separate text of their
/// own — their notices record that chain, which is the honest statement and is what is asserted.
#[test]
fn every_upstream_has_a_notice_and_the_licensed_ones_have_a_text() {
    for name in UPSTREAMS {
        let notice = read(&format!("third_party/{name}/NOTICE"));
        assert!(
            notice.len() > 200,
            "third_party/{name}/NOTICE is too short to say anything specific"
        );
    }
    for name in ["mopac", "pyseqm"] {
        let text = read(&format!("third_party/{name}/LICENSE"));
        assert!(
            text.len() > 1000,
            "third_party/{name}/LICENSE is too short to be a licence"
        );
    }
    assert!(
        read("third_party/mopac/LICENSE").contains("Apache License"),
        "third_party/mopac/LICENSE is not the Apache-2.0 text the notice names"
    );
    assert!(
        read("third_party/pyseqm/LICENSE").contains("BSD 3-Clause"),
        "third_party/pyseqm/LICENSE is not the BSD-3-Clause text the notice names"
    );
}

/// Apache-2.0 §4(c): the copyright notice from the source form has to survive into the
/// derivative work.
///
/// The holder is Virginia Tech, not Stewart or Moussa — a citation is not a copyright notice,
/// and until 0.2.6 this repository had the citation and not the notice.
#[test]
fn the_mopac_copyright_holder_is_named() {
    let notice = read("third_party/mopac/NOTICE");
    assert!(
        notice.contains("Copyright 2021 Virginia Polytechnic Institute and State University"),
        "third_party/mopac/NOTICE does not carry MOPAC's own copyright line, which \
         Apache-2.0 section 4(c) requires a derivative work to retain"
    );
    assert!(
        notice.contains("Apache License, Version 2.0"),
        "third_party/mopac/NOTICE does not carry the licence grant that accompanies that \
         copyright line in MOPAC's sources"
    );
    assert!(
        read("THIRD_PARTY_NOTICES.md")
            .contains("Copyright 2021 Virginia\n  Polytechnic Institute and State University"),
        "THIRD_PARTY_NOTICES.md — the file the crate docs and README point readers at — does \
         not name MOPAC's copyright holder"
    );
}

/// The MOPAC citation, which was wrong in two places at once.
///
/// It read "J. J. P. Moussa" — Stewart's initials on Moussa's name. Cited work is credited to
/// whoever wrote it or to nobody.
#[test]
fn the_mopac_citation_names_its_authors_correctly() {
    for file in [
        "third_party/mopac/NOTICE",
        "README.md",
        "THIRD_PARTY_NOTICES.md",
    ] {
        let text = read(file);
        assert!(
            !text.contains("J. J. P. Moussa"),
            "{file} credits MOPAC to \"J. J. P. Moussa\"; the author is J. E. Moussa"
        );
    }
    let notice = read("third_party/mopac/NOTICE");
    assert!(
        notice.contains("J. E. Moussa") && notice.contains("J. J. P. Stewart"),
        "third_party/mopac/NOTICE does not name both MOPAC authors"
    );
    assert!(
        notice.contains("10.21105/joss.08025"),
        "third_party/mopac/NOTICE does not carry the DOI of the citation MOPAC asks for"
    );
}

/// The licence texts have to reach the **wheel**, not only the source distribution.
///
/// `pip install` fetches a wheel, and that wheel contains the compiled parameter tables — so it
/// is a redistribution of Apache-2.0 material in object form and Apache-2.0 section 4(a)
/// applies to it. Listing the notices only under `[tool.maturin] include` with
/// `format = "sdist"` put them everywhere except where nearly every user would look.
#[test]
fn the_wheel_carries_every_licence_text() {
    let toml = read("pyproject.toml");
    let start = toml
        .find("license-files")
        .expect("pyproject.toml declares no license-files, so the wheel carries only metadata");
    let block = &toml[start
        ..toml[start..]
            .find(']')
            .map(|i| start + i)
            .unwrap_or(toml.len())];
    for needed in [
        "\"LICENSE\"",
        "THIRD_PARTY_NOTICES.md",
        "third_party/**/LICENSE",
        "third_party/**/NOTICE",
    ] {
        assert!(
            block.contains(needed),
            "pyproject.toml's license-files does not cover {needed}, so it would not reach \
             the wheel's dist-info/licenses/"
        );
    }
}

/// Every crate `Cargo.lock` resolves is named in the Rust dependency notice.
///
/// The dependencies are linked **statically** into `pm6_rs_cli` and into the `_native` extension
/// module, so MIT's "include the copyright notice and this permission notice in all copies or
/// substantial portions" attaches to the shipped binary. Before 0.2.6 not one of the ~120 crates
/// was named anywhere in this repository.
///
/// Reads `Cargo.lock` rather than shelling out to `cargo metadata`: the lock file is the
/// authoritative list of what a build resolves to, it is committed, and parsing it keeps this
/// test fast and offline. Anything cargo adds to the lock file and not to the notice fails here.
#[test]
fn every_locked_crate_is_named_in_the_rust_notice() {
    let notice = read("third_party/rust-crates/NOTICE");
    let lock = read("Cargo.lock");

    let mut names: BTreeSet<String> = BTreeSet::new();
    let mut in_package = false;
    for line in lock.lines() {
        let line = line.trim();
        if line == "[[package]]" {
            in_package = true;
            continue;
        }
        if in_package {
            if let Some(rest) = line.strip_prefix("name = \"") {
                if let Some(name) = rest.strip_suffix('"') {
                    names.insert(name.to_string());
                }
                in_package = false;
            }
        }
    }
    assert!(
        names.len() > 50,
        "parsed only {} package names out of Cargo.lock, which cannot be right",
        names.len()
    );

    let missing: Vec<&String> = names
        .iter()
        .filter(|n| n.as_str() != "pm6-rs")
        // The index is a fixed-width table, so a crate name is followed by padding then its
        // version. Matching on the name at a line start is what distinguishes "rayon" the row
        // from "rayon" mentioned in the prose above it.
        .filter(|n| !notice.lines().any(|l| l.starts_with(&format!("{n} "))))
        .collect();
    assert!(
        missing.is_empty(),
        "these crates are in Cargo.lock but not in third_party/rust-crates/NOTICE — run \
         `python tools/collect_rust_notices.py`:\n  {}",
        missing
            .into_iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n  ")
    );
}

/// The licence *texts* are there, not just the index, and the wheel carries them.
#[test]
fn the_rust_crate_licence_texts_ship() {
    let texts = read("third_party/rust-crates/LICENSES.txt");
    assert!(
        texts.len() > 50_000,
        "third_party/rust-crates/LICENSES.txt is only {} bytes, far too small to hold the \
         texts of a hundred crates",
        texts.len()
    );
    assert!(
        texts.contains("Permission is hereby granted, free of charge"),
        "the MIT permission notice — the sentence MIT requires to travel with the binary — is \
         not in third_party/rust-crates/LICENSES.txt"
    );
    assert!(
        texts.contains("Apache License"),
        "no Apache-2.0 text in third_party/rust-crates/LICENSES.txt, though the index lists \
         crates under it"
    );
    assert!(
        read("pyproject.toml").contains("third_party/rust-crates/LICENSES.txt"),
        "pyproject.toml's license-files does not cover the Rust crate texts, so they would not \
         reach the wheel that statically links those crates"
    );
}

/// Every source file this project wrote says what it is licensed under.
///
/// Walked rather than listed: a new file with no header is the failure mode, and a list would
/// not contain it.
#[test]
fn every_source_file_declares_its_licence() {
    const TAG: &str = "SPDX-License-Identifier";
    let mut missing: BTreeSet<String> = BTreeSet::new();
    let root = root();

    fn walk(dir: &Path, root: &Path, missing: &mut BTreeSet<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                // Build output and virtualenvs are not ours to annotate.
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if matches!(name, "target" | "__pycache__" | ".venv" | "node_modules") {
                    continue;
                }
                walk(&path, root, missing);
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !matches!(ext, "rs" | "py") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            // The header, not the whole file: a mention buried in a doc comment is not a
            // declaration.
            let head: String = text.lines().take(8).collect::<Vec<_>>().join("\n");
            if !head.contains(TAG) {
                let rel = path.strip_prefix(root).unwrap_or(&path);
                missing.insert(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }

    for dir in ["src", "tests", "tools", "python", "benches", "examples"] {
        walk(&root.join(dir), &root, &mut missing);
    }

    assert!(
        missing.is_empty(),
        "these source files carry no SPDX-License-Identifier header:\n  {}",
        missing.into_iter().collect::<Vec<_>>().join("\n  ")
    );
}

/// The index and the notices point at each other; neither may point at nothing.
#[test]
fn the_attribution_cross_references_resolve() {
    let index = read("third_party/README.md");
    for name in UPSTREAMS {
        assert!(
            index.contains(&format!("{name}/NOTICE")),
            "third_party/README.md does not list {name}"
        );
    }
    assert!(
        index.contains("THIRD_PARTY_NOTICES.md"),
        "third_party/README.md does not point at the narrative notices file it names"
    );
    let narrative = read("THIRD_PARTY_NOTICES.md");
    for name in UPSTREAMS {
        assert!(
            narrative.contains(&format!("third_party/{name}/NOTICE")),
            "THIRD_PARTY_NOTICES.md does not point at third_party/{name}/NOTICE"
        );
    }
}
