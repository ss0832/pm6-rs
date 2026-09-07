// SPDX-License-Identifier: GPL-3.0-or-later

//! Small dependency-free command-line frontend for the native PM6 API.
//!
//! Coordinates in XYZ input and output are Angstrom; energies and gradients printed by
//! this program use the native PM6 units (eV and eV/Bohr).  Keeping this parser in-tree
//! avoids a CLI dependency for the core library while providing the validation entry point
//! specified by the project plan.

use pm6_rs::constants::ANGSTROM_TO_BOHR;
use pm6_rs::{
    analytic_hessian, closed_form_gradient, run_pm6, vibrational_analysis, Molecule, OptOptions,
    Pm6Options, Pm6Parameters,
};
use std::env;
use std::path::Path;
use std::process::ExitCode;

fn cli_usage() -> &'static str {
    r#"Usage: pm6_rs_cli <command> file.xyz [options]

Commands
  energy       total and heat-of-formation energies
  gradient     energy and Cartesian gradient (eV/Bohr)
  charges      Mulliken charges and dipole
  optimize     optimize geometry and write <input>.pm6opt.xyz
  saddle       locate a transition state (P-RFO); writes <input>.pm6ts.xyz
  frequencies  harmonic frequencies (cm^-1)
  hessian      the Cartesian Hessian (eV/Bohr^2)
  stress       stress tensor of a periodic cell (eV/Bohr^3 and eV/A^3)
  phonons      phonon frequencies at one or more q points (cm^-1)
  bands        electronic bands along a path of k points (eV)

Molecular options
  --charge <q>              net charge; per cell for a periodic system
  --multiplicity <m>        spin multiplicity (2S+1)
  --reference <r>           auto | rhf | uhf (auto picks UHF for an open shell)
  --field <Fx,Fy,Fz>        uniform external electric field in V/Angstrom.
                            Molecular only. NOTE: MOPAC's FIELD= keyword is the
                            NEGATIVE of this vector -- negate a triple taken
                            from a MOPAC input.
  --no-diis                 disable SCF acceleration
  --method <M>              PM6 | PM6-D3 | PM6-D3H4 | PM6-D3H4X
  --h4-smoothing <mopac|c2> how the H4 covalent gate is applied

Periodic options
  --cell "a b c"            orthorhombic cell edges in Angstrom, or nine numbers
                            for the full 3x3 lattice (rows = lattice vectors).
                            Read from an extended-XYZ Lattice="..." if present.
  --pbc <TTT>               which axes are periodic, e.g. TFF for a wire
  --kpts <n,n,n>            Monkhorst-Pack mesh. Omitted, a mesh is chosen from
                            the cell so the sampled supercell exceeds the
                            integral cutoff -- Gamma is not a safe default.
  --smearing <s>            none | fermi-dirac | gaussian
  --smearing-width <eV>     smearing width (default 0.01)
  --charged-cell <c>        background | makov-payne | none
  --supercell <n,n,n>       supercell for the phonon force constants (default 2,2,2)
  --qpoints "x y z; ..."    fractional q points for `phonons` (default Gamma)
  --path "x y z; ..."       fractional k points for `bands`

Divide and conquer
  --dc                      enable, with default settings
  --dc-core-size <n>        atoms per subsystem core
  --dc-buffer <Bohr>        buffer radius around each core

--h4-smoothing selects how the H4 covalent gate at rDH = 1.15 A is applied:
  mopac  (default) bit-exact with MOPAC, but the PM6-D3H4 energy jumps by a few
         kcal/mol across the gate, so the gradient and Hessian do not exist there
  c2     taper the gate smoothly over the last 0.05 A, giving a differentiable
         surface for optimization, MD, Hessians and phonons
"#
}

#[derive(Debug)]
struct Cli {
    command: String,
    path: String,
    charge: f64,
    multiplicity: usize,
    reference: pm6_rs::Reference,
    /// Uniform external field in V/Å, molecular only.
    field: Option<pm6_rs::Vec3>,
    use_diis: bool,
    variant: pm6_rs::Variant,
    h4_smoothing: pm6_rs::H4Smoothing,
    cell: Option<[[f64; 3]; 3]>,
    pbc: [bool; 3],
    kpts: Option<[usize; 3]>,
    smearing: Option<String>,
    smearing_width: f64,
    charged_cell: String,
    supercell: [usize; 3],
    qpoints: Vec<[f64; 3]>,
    path_points: Vec<[f64; 3]>,
    dc: bool,
    dc_core_size: usize,
    dc_buffer: f64,
}

/// Parse a whitespace- or comma-separated list of floats.
fn parse_floats(s: &str) -> Result<Vec<f64>, String> {
    s.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<f64>()
                .map_err(|_| format!("expected a number, got {t:?}"))
        })
        .collect()
}

/// Parse `"x y z; x y z; ..."` into fractional coordinate triples.
fn parse_points(s: &str) -> Result<Vec<[f64; 3]>, String> {
    let mut out = Vec::new();
    for chunk in s.split(';') {
        let v = parse_floats(chunk)?;
        if v.is_empty() {
            continue;
        }
        if v.len() != 3 {
            return Err(format!(
                "each point needs three fractional components, got {}",
                v.len()
            ));
        }
        out.push([v[0], v[1], v[2]]);
    }
    Ok(out)
}

/// Turn three or nine numbers into lattice vectors (rows), in Angstrom.
fn parse_cell(s: &str) -> Result<[[f64; 3]; 3], String> {
    let v = parse_floats(s)?;
    match v.len() {
        3 => Ok([[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]),
        9 => Ok([[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]),
        n => Err(format!(
            "--cell takes three edge lengths or nine lattice components, got {n}"
        )),
    }
}

/// Read `Lattice="..."` from an extended-XYZ comment line, if there is one.
///
/// Extended XYZ carries the cell in the file, which is how ASE and most
/// trajectory tools write it — so a periodic calculation should not need the
/// cell repeated on the command line.
fn lattice_from_extended_xyz(path: &str) -> Option<[[f64; 3]; 3]> {
    let text = std::fs::read_to_string(path).ok()?;
    let comment = text.lines().nth(1)?;
    let start = comment.find("Lattice=\"")? + "Lattice=\"".len();
    let rest = &comment[start..];
    let end = rest.find('"')?;
    parse_cell(&rest[..end]).ok()
}

fn parse_args() -> Result<Cli, String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(|| cli_usage().to_owned())?;
    if command == "--help" || command == "-h" {
        return Err(String::new());
    }
    let path = args
        .next()
        .ok_or_else(|| format!("missing XYZ file\n\n{}", cli_usage()))?;
    let mut charge = 0.0;
    let mut multiplicity = 1;
    let mut reference = pm6_rs::Reference::Auto;
    let mut field: Option<pm6_rs::Vec3> = None;
    let mut use_diis = true;
    let mut variant = pm6_rs::Variant::Pm6;
    let mut h4_smoothing = pm6_rs::H4Smoothing::Mopac;
    let mut cell: Option<[[f64; 3]; 3]> = None;
    let mut pbc = [true, true, true];
    let mut kpts: Option<[usize; 3]> = None;
    let mut smearing: Option<String> = None;
    let mut smearing_width = 0.01;
    let mut charged_cell = "background".to_string();
    let mut supercell = [2usize, 2, 2];
    let mut qpoints: Vec<[f64; 3]> = Vec::new();
    let mut path_points: Vec<[f64; 3]> = Vec::new();
    let mut dc = false;
    let mut dc_core_size = 8usize;
    let mut dc_buffer = 10.0_f64;
    while let Some(flag) = args.next() {
        if flag == "--no-diis" {
            use_diis = false;
            continue;
        }
        if flag == "--dc" {
            dc = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--charge" => {
                charge = value
                    .parse()
                    .map_err(|_| format!("invalid charge: {value}"))?
            }
            "--multiplicity" => {
                multiplicity = value
                    .parse()
                    .map_err(|_| format!("invalid multiplicity: {value}"))?;
                if multiplicity == 0 {
                    return Err("multiplicity must be >= 1".to_owned());
                }
            }
            "--method" => {
                variant = pm6_rs::Variant::parse(&value).ok_or_else(|| {
                    format!("unknown method: {value} (PM6, PM6-D3, PM6-D3H4, PM6-D3H4X)")
                })?;
            }
            "--reference" => {
                reference = match value.to_ascii_lowercase().as_str() {
                    "auto" => pm6_rs::Reference::Auto,
                    "rhf" => pm6_rs::Reference::Rhf,
                    "uhf" => pm6_rs::Reference::Uhf,
                    other => return Err(format!("unknown --reference: {other} (auto, rhf, uhf)")),
                };
            }
            "--field" => {
                let v = parse_floats(&value)?;
                if v.len() != 3 {
                    return Err(format!(
                        "--field takes three components in V/Angstrom, got {} in {value:?}",
                        v.len()
                    ));
                }
                // Stored in V/Å here and converted with the rest of the geometry below, so the
                // flag speaks the same length unit as the XYZ file.
                field = Some(pm6_rs::Vec3::new(v[0], v[1], v[2]));
            }
            "--h4-smoothing" => {
                h4_smoothing = match value.to_ascii_lowercase().as_str() {
                    "mopac" => pm6_rs::H4Smoothing::Mopac,
                    "c2" => pm6_rs::H4Smoothing::C2 {
                        width: pm6_rs::DEFAULT_H4_TAPER,
                    },
                    other => {
                        return Err(format!("unknown --h4-smoothing: {other} (mopac, c2)"));
                    }
                };
            }
            "--cell" => cell = Some(parse_cell(&value)?),
            "--pbc" => {
                let t: Vec<char> = value.to_ascii_uppercase().chars().collect();
                if t.len() != 3 {
                    return Err(format!("--pbc takes three flags, e.g. TFF (got {value:?})"));
                }
                for (i, c) in t.iter().enumerate() {
                    pbc[i] = matches!(c, 'T' | '1' | 'Y');
                }
            }
            "--kpts" => {
                let v = parse_floats(&value)?;
                if v.len() != 3 {
                    return Err("--kpts takes three integers, e.g. 4,4,4".to_owned());
                }
                kpts = Some([
                    v[0].max(1.0) as usize,
                    v[1].max(1.0) as usize,
                    v[2].max(1.0) as usize,
                ]);
            }
            "--smearing" => smearing = Some(value),
            "--smearing-width" => {
                smearing_width = value
                    .parse()
                    .map_err(|_| format!("invalid smearing width: {value}"))?
            }
            "--charged-cell" => charged_cell = value,
            "--supercell" => {
                let v = parse_floats(&value)?;
                if v.len() != 3 {
                    return Err("--supercell takes three integers, e.g. 2,2,2".to_owned());
                }
                supercell = [
                    v[0].max(1.0) as usize,
                    v[1].max(1.0) as usize,
                    v[2].max(1.0) as usize,
                ];
            }
            "--qpoints" => qpoints = parse_points(&value)?,
            "--path" => path_points = parse_points(&value)?,
            "--dc-core-size" => {
                dc = true;
                dc_core_size = value
                    .parse()
                    .map_err(|_| format!("invalid --dc-core-size: {value}"))?
            }
            "--dc-buffer" => {
                dc = true;
                dc_buffer = value
                    .parse()
                    .map_err(|_| format!("invalid --dc-buffer: {value}"))?
            }
            _ => return Err(format!("unknown option: {flag}\n\n{}", cli_usage())),
        }
    }
    match command.as_str() {
        "energy" | "gradient" | "charges" | "optimize" | "saddle" | "frequencies" | "hessian"
        | "stress" | "phonons" | "bands" => {}
        _ => return Err(format!("unknown command: {command}\n\n{}", cli_usage())),
    }
    // An extended-XYZ file carries its own cell; an explicit --cell wins.
    if cell.is_none() {
        cell = lattice_from_extended_xyz(&path);
    }
    if matches!(command.as_str(), "stress" | "phonons" | "bands") && cell.is_none() {
        return Err(format!(
            "`{command}` needs a periodic cell: pass --cell, or use an extended-XYZ \
             file with a Lattice=\"...\" comment line"
        ));
    }
    Ok(Cli {
        command,
        path,
        charge,
        multiplicity,
        reference,
        field,
        use_diis,
        variant,
        h4_smoothing,
        cell,
        pbc,
        kpts,
        smearing,
        smearing_width,
        charged_cell,
        supercell,
        qpoints,
        path_points,
        dc,
        dc_core_size,
        dc_buffer,
    })
}

fn write_xyz(path: &Path, molecule: &Molecule) -> std::io::Result<()> {
    let mut out = format!(
        "{}\npm6-rs optimized geometry; coordinates in Angstrom\n",
        molecule.len()
    );
    for atom in &molecule.atoms {
        let symbol = pm6_rs::z_to_symbol(atom.z).unwrap_or("X");
        let pos = atom.position / ANGSTROM_TO_BOHR;
        out.push_str(&format!(
            "{symbol:2} {:+.10} {:+.10} {:+.10}\n",
            pos.x, pos.y, pos.z
        ));
    }
    std::fs::write(path, out)
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let molecule =
        Molecule::from_xyz_file(&cli.path, cli.charge)?.with_multiplicity(cli.multiplicity);
    let params = Pm6Parameters::standard()?;
    if cli.field.is_some() && cli.cell.is_some() {
        return Err(
            "an external electric field is molecular-only: a uniform potential is not \
             lattice-periodic, so it has no meaning for a periodic cell"
                .into(),
        );
    }
    let options = Pm6Options {
        charge: cli.charge,
        multiplicity: cli.multiplicity,
        reference: cli.reference,
        // The flag is V/Å; internally the field is V/Bohr, the same conversion the geometry gets.
        electric_field: cli.field.map(|f| f * pm6_rs::constants::BOHR_TO_ANGSTROM),
        use_diis: cli.use_diis,
        variant: cli.variant,
        h4_smoothing: cli.h4_smoothing,
        ..Pm6Options::default()
    };
    // Derivatives do not exist on the H4 covalent-gate discontinuity, and AD
    // reports a plausible number there anyway, so say so rather than let it pass.
    if matches!(
        cli.command.as_str(),
        "gradient" | "optimize" | "saddle" | "frequencies" | "hessian"
    ) {
        if let Some(w) = pm6_rs::h4_discontinuity_warning(&molecule, options.correction_options()) {
            eprintln!("warning: {w}");
        }
    }
    // Everything periodic goes through one place: the molecular commands below
    // are then unambiguously the molecular ones, and there is no per-command
    // "is there a cell?" branch to forget.
    if let Some(rows) = cli.cell {
        return run_periodic(&cli, &molecule, &params, &options, rows);
    }

    match cli.command.as_str() {
        "energy" => {
            let result = run_pm6(&molecule, &params, &options)?;
            println!("Total energy:          {:.12} eV", result.total_ev);
            println!("Electronic energy:     {:.12} eV", result.electronic_ev);
            println!("Core-core energy:      {:.12} eV", result.core_ev);
            println!(
                "Heat of formation:     {:.8} kcal/mol",
                result.heat_of_formation_kcal
            );
            println!("SCF iterations:        {}", result.iterations);
            println!("MO energies (eV):       {:?}", result.mo_energies);
        }
        "gradient" => {
            let result = closed_form_gradient(&molecule, &params, &options)?;
            println!("Energy: {:.12} eV", result.energy_ev);
            println!("# atom       dE/dx              dE/dy              dE/dz       (eV/Bohr)");
            for (i, g) in result.gradient.iter().enumerate() {
                println!(
                    "{:>5} {:>18.10e} {:>18.10e} {:>18.10e}",
                    i + 1,
                    g.x,
                    g.y,
                    g.z
                );
            }
        }
        "charges" => {
            let result = run_pm6(&molecule, &params, &options)?;
            println!("# atom  element    Mulliken charge (e)");
            for (i, (atom, charge)) in molecule.atoms.iter().zip(&result.charges).enumerate() {
                println!(
                    "{:>5} {:>4} {:>20.10}",
                    i + 1,
                    pm6_rs::z_to_symbol(atom.z).unwrap_or("X"),
                    charge
                );
            }
            println!(
                "Dipole: {:.8} {:.8} {:.8} D; |mu| = {:.8} D",
                result.dipole_debye.x,
                result.dipole_debye.y,
                result.dipole_debye.z,
                result.dipole_magnitude
            );
        }
        "optimize" => {
            // `--dc` reaches the optimizer too as of 0.2.6: it used to be accepted here and
            // silently ignored, so a caller who asked for divide-and-conquer got the dense
            // relaxation and no indication of it.
            let dc_opts = cli.dc.then(|| pm6_rs::dc::DcOptions {
                core_size: cli.dc_core_size,
                buffer_radius: cli.dc_buffer,
                ..pm6_rs::dc::DcOptions::default()
            });
            if dc_opts.is_some() {
                println!("Engine: divide-and-conquer");
            }
            let result = pm6_rs::optimizer::optimize_with_dc(
                &molecule,
                &params,
                &options,
                &OptOptions::default(),
                dc_opts.as_ref(),
            )?;
            let input = Path::new(&cli.path);
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("optimized");
            let output = input.with_file_name(format!("{stem}.pm6opt.xyz"));
            write_xyz(&output, &result.molecule)?;
            println!(
                "Converged: {} after {} optimization steps",
                result.converged, result.iterations
            );
            println!("Final energy: {:.12} eV", result.energy_ev);
            println!(
                "Heat of formation: {:.8} kcal/mol",
                result.heat_of_formation_kcal
            );
            println!("Max gradient: {:.8e} eV/Bohr", result.max_gradient());
            println!("Optimized geometry: {}", output.display());
        }
        "saddle" => {
            let result = pm6_rs::optimize_saddle(
                &molecule,
                &params,
                &options,
                &pm6_rs::SaddleOptions::default(),
            )?;
            let input = Path::new(&cli.path);
            let stem = input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("saddle");
            let output = input.with_file_name(format!("{stem}.pm6ts.xyz"));
            write_xyz(&output, &result.molecule)?;
            println!(
                "Converged: {} after {} P-RFO steps",
                result.converged, result.iterations
            );
            println!("Final energy: {:.12} eV", result.scf.total_ev);
            println!(
                "Heat of formation: {:.8} kcal/mol",
                result.scf.heat_of_formation_kcal
            );
            println!(
                "Negative Hessian eigenvalues: {} ({})",
                result.n_negative,
                match result.n_negative {
                    1 => "transition state",
                    0 => "minimum — not a saddle point",
                    _ => "higher-order saddle",
                }
            );
            println!("Transition-state geometry: {}", output.display());
        }
        "frequencies" => {
            let result = vibrational_analysis(&molecule, &params, &options, 1.0e-3)?;
            println!("# mode  frequency (cm^-1)");
            for (i, freq) in result.frequencies_cm.iter().enumerate() {
                println!("{:>5} {:>20.8}", i + 1, freq);
            }
            // Translations/rotations are projected out, so the imaginary count is the
            // saddle order: 0 = minimum, 1 = transition state.
            println!(
                "# projected translation/rotation modes: {}",
                result.n_zero_modes
            );
            println!("# imaginary vibrational modes: {}", result.n_imaginary);
            println!(
                "# character: {}",
                match result.n_imaginary {
                    0 => "minimum".to_owned(),
                    1 => "transition state (first-order saddle)".to_owned(),
                    n => format!("saddle point of order {n}"),
                }
            );
        }
        "hessian" => {
            let result = analytic_hessian(&molecule, &params, &options, 1.0e-3)?;
            println!("# Cartesian Hessian (eV/Bohr^2)");
            for i in 0..result.rows {
                for j in 0..result.cols {
                    if j > 0 {
                        print!(" ");
                    }
                    print!("{:.10e}", result[(i, j)]);
                }
                println!();
            }
        }
        _ => unreachable!("command was validated during parsing"),
    }
    Ok(())
}

/// Every periodic command.
fn run_periodic(
    cli: &Cli,
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    rows: [[f64; 3]; 3],
) -> Result<(), Box<dyn std::error::Error>> {
    use pm6_rs::dc::periodic::{dc_periodic_gradient, run_pm6_dc_periodic};
    use pm6_rs::dc::DcOptions;
    use pm6_rs::math::Vec3;
    use pm6_rs::pbc::ewald::ChargedCellCorrection;
    use pm6_rs::pbc::hessian::periodic_hessian;
    use pm6_rs::pbc::kgradient::kpoint_gradient;
    use pm6_rs::pbc::kscf::{bands_along_path, run_pm6_kpoints, KpointOptions, Smearing};
    use pm6_rs::pbc::scf::PeriodicOptions;
    use pm6_rs::pbc::{Cell, KMesh};

    let v = |i: usize| Vec3::new(rows[i][0], rows[i][1], rows[i][2]) * ANGSTROM_TO_BOHR;
    let cell = Cell::new(v(0), v(1), v(2)).with_pbc(cli.pbc);
    if cell.dimensionality() == 0 {
        return Err("--pbc is false in every direction; drop --cell for a molecule".into());
    }

    let smearing = match cli.smearing.as_deref().unwrap_or("") {
        "" => Smearing::default(),
        "none" | "sharp" => Smearing::None,
        "fermi-dirac" | "fermi" | "fd" => Smearing::FermiDirac {
            width_ev: cli.smearing_width,
        },
        "gaussian" | "gauss" => Smearing::Gaussian {
            width_ev: cli.smearing_width,
        },
        other => return Err(format!("unknown --smearing: {other}").into()),
    };
    let charged = match cli.charged_cell.replace('_', "-").as_str() {
        "background" => ChargedCellCorrection::Background,
        "makov-payne" | "makovpayne" => ChargedCellCorrection::MakovPayne,
        "none" | "forbid" => ChargedCellCorrection::Forbid,
        other => return Err(format!("unknown --charged-cell: {other}").into()),
    };

    // No `--kpts` does not mean Gamma: at one k-point the real-space density
    // matrix cannot decay, so a cell smaller than the integral cutoff gets an
    // answer that is wrong by electron volts. Pick a mesh from the cell instead.
    let grid = cli.kpts.unwrap_or_else(|| {
        let cutoff = pm6_rs::pbc::DEFAULT_INTEGRAL_CUTOFF;
        let mut g = [1usize; 3];
        for (i, gi) in g.iter_mut().enumerate() {
            if cell.pbc[i] {
                let w = cell.perpendicular_width(i);
                if w > 0.0 {
                    *gi = (cutoff / w).ceil().max(1.0) as usize;
                }
            }
        }
        g
    });
    let mut kopts = KpointOptions::new(KMesh::monkhorst_pack(&cell, grid, true));
    kopts.scf = options.clone();
    kopts.smearing = smearing;
    kopts.electrostatics.charged = charged;

    let dc = cli.dc.then(|| DcOptions {
        core_size: cli.dc_core_size,
        buffer_radius: cli.dc_buffer,
        ..DcOptions::default()
    });

    let report = |label: &str, e: f64, per_atom: f64, iters: usize, charges: &[f64]| {
        println!("Engine:                {label}");
        println!(
            "k-mesh:                {} x {} x {}",
            grid[0], grid[1], grid[2]
        );
        println!("Total energy per cell: {e:.12} eV");
        println!("Energy per atom:       {per_atom:.12} eV");
        println!("SCF iterations:        {iters}");
        // A heat of formation is referenced to isolated atoms and has no
        // per-cell meaning, so it is absent rather than misleading.
        println!("# atom  element    net charge (e)");
        for (i, (atom, q)) in molecule.atoms.iter().zip(charges).enumerate() {
            println!(
                "{:>5} {:>4} {:>20.10}",
                i + 1,
                pm6_rs::z_to_symbol(atom.z).unwrap_or("X"),
                q
            );
        }
    };

    match cli.command.as_str() {
        "energy" | "charges" => {
            if let Some(d) = dc {
                let r = run_pm6_dc_periodic(molecule, params, &cell, &kopts, &d)?;
                report(
                    "divide-and-conquer (real space)",
                    r.scf.total_ev,
                    r.scf.energy_per_atom_ev,
                    r.scf.iterations,
                    &r.scf.charges,
                );
                println!(
                    "Subsystems:            {} (largest {} entries)",
                    r.subsystems, r.largest_region
                );
            } else {
                let r = run_pm6_kpoints(molecule, params, &cell, &kopts)?;
                report(
                    "k-point sampled",
                    r.total_ev,
                    r.energy_per_atom_ev,
                    r.iterations,
                    &r.charges,
                );
                if let Some(gap) = r.band_gap_ev {
                    println!("Band gap:              {gap:.8} eV");
                }
            }
        }
        "gradient" | "stress" => {
            let g = match dc {
                Some(d) => dc_periodic_gradient(molecule, params, &cell, &kopts, &d)?,
                None => kpoint_gradient(molecule, params, &cell, &kopts)?,
            };
            println!("Total energy per cell: {:.12} eV", g.scf.total_ev);
            println!("# atom       dE/dx              dE/dy              dE/dz       (eV/Bohr)");
            for (i, v) in g.gradient.iter().enumerate() {
                println!(
                    "{:>5} {:>18.10e} {:>18.10e} {:>18.10e}",
                    i + 1,
                    v.x,
                    v.y,
                    v.z
                );
            }
            println!("# stress, Voigt order xx yy zz yz xz xy");
            let ang3 = ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR;
            for (name, v) in ["xx", "yy", "zz", "yz", "xz", "xy"]
                .iter()
                .zip(g.stress_voigt)
            {
                println!(
                    "{name:>5} {v:>18.10e} eV/Bohr^3   {:>18.10e} eV/A^3",
                    v * ang3
                );
            }
        }
        "hessian" | "frequencies" => {
            let h = periodic_hessian(
                molecule,
                params,
                &cell,
                &PeriodicOptions {
                    scf: options.clone(),
                    electrostatics: kopts.electrostatics,
                    ..PeriodicOptions::default()
                },
            )?;
            if cli.command == "hessian" {
                println!("# Cartesian Hessian per cell (eV/Bohr^2)");
                for i in 0..h.hessian.rows {
                    for j in 0..h.hessian.cols {
                        if j > 0 {
                            print!(" ");
                        }
                        print!("{:.10e}", h.hessian[(i, j)]);
                    }
                    println!();
                }
            } else {
                println!(
                    "# a periodic cell has phonon branches, not molecular frequencies;\n\
                     # use `phonons` for frequencies at a chosen q. Printing the Gamma\n\
                     # block's eigenvalues for reference."
                );
                let (vals, _) = pm6_rs::linalg::symmetric_eigen(&h.hessian)?;
                for (i, e) in vals.iter().enumerate() {
                    println!("{:>5} {:>20.8} eV/Bohr^2", i + 1, e);
                }
            }
        }
        "phonons" => {
            let popts = PeriodicOptions {
                scf: options.clone(),
                electrostatics: kopts.electrostatics,
                ..PeriodicOptions::default()
            };
            let fc =
                pm6_rs::pbc::force_constants(molecule, params, &cell, &popts, cli.supercell, 0.01)?;
            println!("Supercell:             {:?}", cli.supercell);
            println!(
                "Force-constant decay:  {:.3e} at the supercell boundary",
                fc.decay_ratio()
            );
            println!(
                "Acoustic residual:     {:.6} cm^-1 at Gamma",
                pm6_rs::pbc::phonon::acoustic_residual_cm(&fc)?
            );
            let qs = if cli.qpoints.is_empty() {
                vec![[0.0, 0.0, 0.0]]
            } else {
                cli.qpoints.clone()
            };
            for q in qs {
                println!("# q = {:?}", q);
                for (i, f) in fc.frequencies_cm(q)?.iter().enumerate() {
                    println!("{:>5} {:>20.6} cm^-1", i + 1, f);
                }
            }
        }
        "bands" => {
            if cli.path_points.is_empty() {
                return Err("`bands` needs --path \"x y z; x y z; ...\"".into());
            }
            let b = bands_along_path(molecule, params, &cell, &kopts, &cli.path_points)?;
            println!("Fermi level:           {:.8} eV", b.fermi_ev);
            if let Some(gap) = b.band_gap_ev {
                println!("Band gap along path:   {gap:.8} eV");
            }
            for (q, bands) in cli.path_points.iter().zip(&b.bands) {
                println!("# k = {q:?}");
                for (i, e) in bands.iter().enumerate() {
                    println!("{:>5} {:>20.8} eV", i + 1, e);
                }
            }
        }
        "optimize" | "saddle" => {
            return Err(format!(
                "`{}` is molecular only. Relax a cell through ASE's FrechetCellFilter, \
                 which drives the analytic stress this program prints with `stress`.",
                cli.command
            )
            .into());
        }
        _ => unreachable!("command was validated during parsing"),
    }
    Ok(())
}

fn main() -> ExitCode {
    if matches!(
        env::args().nth(1).as_deref(),
        Some("--version") | Some("-V")
    ) {
        println!("pm6-rs {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    match parse_args() {
        Ok(cli) => match run(cli) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("pm6-rs: {err}");
                ExitCode::FAILURE
            }
        },
        Err(message) if message.is_empty() => {
            print!("{}", cli_usage());
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("pm6-rs: {message}");
            ExitCode::FAILURE
        }
    }
}
