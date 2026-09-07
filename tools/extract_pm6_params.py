#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract PM6 parameters from MOPAC v23.2.5 Fortran sources into CSVs.

The MOPAC sources this reads are Apache-2.0, Copyright 2021 Virginia Polytechnic
Institute and State University; see ../third_party/mopac/NOTICE. This script and
the CSV layout it writes are original work, GPL-3.0-or-later.

Usage:
    python extract_pm6_params.py <mopac-source-root>

Reads (relative to the MOPAC source root):
    src/models/parameters_for_PM6_C.F90          (per-element PM6 params, v_par6, alpb/xfac pairs)
    src/models/parameters_for_PM6_Sparkles_C.F90 (lanthanide sparkle params)
    src/models/parameters_C.F90                  (ios/iop/iod, npq, main_group, ndelec, eheat, ams)

Writes (relative to this script's parent project):
    src/data/pm6_parameters.csv
    src/data/pm6_pair_parameters.csv
    src/data/pm6_global.csv
    src/data/pm6_sparkles.csv
    src/data/element_data.csv
    tools/extract_report.md

Design notes:
  * Every parsed value is captured through TWO independent regex paths and the
    results are compared value-for-value (self-check).  Any known-array line
    that fails to parse raises RuntimeError (fail loudly).
  * Fortran D exponents are converted to 'e'; full textual precision is kept
    (values are re-emitted from the source mantissa, not via float round-trip).
"""

import os
import re
import sys
from collections import OrderedDict

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

REPO_URL = "https://github.com/openmopac/mopac"
TAG = "v23.2.5"
LICENSE = "Apache-2.0"
SCRIPT = "tools/extract_pm6_params.py"
NOTE = "values are published scientific constants; see THIRD_PARTY_NOTICES.md"

# Standard periodic-table symbols for Z=1..96; Z=97..107 use the labels from
# MOPAC's own element table (src/elemts_C.F90, array `elemnt`):
#   97 Bk, 98 Mi (Mithril), 99 XX (dummy), 100 +3 (3+ sparkle),
#   101 -3 (3- sparkle), 102 Cb (capped bond), 103 ++, 104 +, 105 --, 106 -,
#   107 Tv (translation vector).
SYMBOLS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Mi", "XX", "+3", "-3", "Cb", "++", "+", "--", "-", "Tv",
]
assert len(SYMBOLS) == 107


def sym(z):
    return SYMBOLS[z - 1]


# Fortran floating literal (also matches plain integers)
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[DdEe][-+]?\d+)?"

PM6_ARRAYS = [
    "uss6", "upp6", "udd6", "zs6", "zp6", "zd6", "betas6", "betap6",
    "betad6", "gss6", "gsp6", "gpp6", "gp26", "hsp6", "polvo6", "poc_6",
    "zsn6", "zpn6", "zdn6", "f0sd6", "g2sd6", "alp6",
    "cpe_zet6", "cpe_z06", "cpe_b6", "cpe_xlo6", "cpe_xhi6",
    "gues61", "gues62", "gues63", "v_par6",
]
SPARKLE_ARRAYS = ["gss6sp", "alp6sp", "gues6sp1", "gues6sp2", "gues6sp3"]


def norm_fortran(tok):
    """Convert a Fortran numeric literal to a plain decimal string with an
    'e' exponent, preserving the mantissa text exactly."""
    tok = tok.strip()
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+))(?:[DdEe]([-+]?\d+))?", tok)
    if m is None:
        raise RuntimeError("unparseable Fortran number: %r" % tok)
    mant, exp = m.group(1), m.group(2)
    if exp is None or int(exp) == 0:
        out = mant
    else:
        out = mant + "e" + str(int(exp))
    # sanity: round-trips as float
    float(out)
    return out


def fval(tok):
    return float(norm_fortran(tok))


def strip_comment(line):
    """Remove a trailing Fortran '!' comment (quote-aware)."""
    out = []
    q = None
    for ch in line:
        if q:
            if ch == q:
                q = None
            out.append(ch)
        elif ch in ("'", '"'):
            q = ch
            out.append(ch)
        elif ch == "!":
            break
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# scalar `data name( i [, j] )/ value /` parsing (two regex paths)
# ---------------------------------------------------------------------------

RE_DATA_A = re.compile(
    r"^\s*data\s+([A-Za-z_]\w*)\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*"
    r"/\s*(" + NUM + r")\s*/\s*(?:!.*)?$"
)
# path B: sub-pattern free-scan over whole text, different structure
RE_DATA_B = re.compile(
    r"data\s+(\w+)\s*\(([^)]*)\)\s*/([^/!]*)/", re.IGNORECASE
)


def parse_scalar_data_file(path, known, label):
    """Parse a file consisting of scalar-valued `data` statements.

    Returns (values, lines_by_key)
      values: {(name, i, j_or_None): normalized_string}
      lines_by_key: {(name, i, j): (lineno, rawline)}
    Raises on any `data` line that does not parse or names an unknown array.
    """
    values = OrderedDict()
    lines_by_key = {}
    text = open(path, "r", encoding="utf-8").read()
    for lineno, raw in enumerate(text.splitlines(), 1):
        if not re.match(r"^\s*data\b", raw, re.IGNORECASE):
            continue
        m = RE_DATA_A.match(raw)
        if m is None:
            raise RuntimeError(
                "%s:%d: data line failed to parse: %r" % (label, lineno, raw)
            )
        name = m.group(1).lower()
        if name not in known:
            raise RuntimeError(
                "%s:%d: data for unexpected array %r" % (label, lineno, name)
            )
        i = int(m.group(2))
        j = int(m.group(3)) if m.group(3) else None
        key = (name, i, j)
        if key in values:
            raise RuntimeError("%s:%d: duplicate key %r" % (label, lineno, key))
        values[key] = norm_fortran(m.group(4))
        lines_by_key[key] = (lineno, raw.rstrip())

    # ---- self-check: independent path B over raw text ----
    check = {}
    for m in RE_DATA_B.finditer(text):
        name = m.group(1).lower()
        if name not in known:
            raise RuntimeError("%s: path-B unexpected array %r" % (label, name))
        idx = [int(x) for x in m.group(2).split(",")]
        i = idx[0]
        j = idx[1] if len(idx) > 1 else None
        check[(name, i, j)] = float(m.group(3).strip().lower()
                                    .replace("d", "e"))
    if set(check) != set(values):
        only_a = set(values) - set(check)
        only_b = set(check) - set(values)
        raise RuntimeError(
            "%s: self-check key mismatch; only-A=%r only-B=%r"
            % (label, sorted(only_a)[:5], sorted(only_b)[:5])
        )
    for k in values:
        if float(values[k]) != check[k]:
            raise RuntimeError(
                "%s: self-check value mismatch at %r: %s vs %s"
                % (label, k, values[k], check[k])
            )
    return values, lines_by_key


# ---------------------------------------------------------------------------
# alpb / xfac subroutine parsing (two regex paths)
# ---------------------------------------------------------------------------

RE_PAIR_A = re.compile(
    r"^\s*(alpb|xfac)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(" + NUM + r")"
    r"\s*(?:!.*)?$"
)
RE_PAIR_B = re.compile(
    r"\b(alpb|xfac)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*(" + NUM + r")"
)


def parse_alpb_xfac(path):
    text = open(path, "r", encoding="utf-8").read()
    lines = text.splitlines()
    start = end = None
    for n, l in enumerate(lines):
        if re.search(r"^\s*subroutine\s+alpb_and_xfac_pm6\b", l):
            start = n
        if re.search(r"^\s*end\s+subroutine\s+alpb_and_xfac_pm6\b", l):
            end = n
    if start is None or end is None:
        raise RuntimeError("alpb_and_xfac_pm6 subroutine not found")
    sub = lines[start:end + 1]

    pairs = {}          # {(zi,zj): {'alpb': str, 'xfac': str}}
    lines_by_key = {}
    for off, raw in enumerate(sub):
        lineno = start + off + 1
        s = strip_comment(raw).strip()
        if not s:
            continue
        if re.match(r"^(subroutine|end\s+subroutine|use\s)", s):
            continue
        if re.fullmatch(r"(alpb|xfac)\s*=\s*0\.d0", s):
            continue  # whole-array zero initialisation
        m = RE_PAIR_A.match(raw)
        if m is None:
            raise RuntimeError(
                "alpb_and_xfac_pm6:%d: unparsed line: %r" % (lineno, raw)
            )
        which, zi, zj = m.group(1), int(m.group(2)), int(m.group(3))
        if zi < zj:
            raise RuntimeError(
                "alpb_and_xfac_pm6:%d: zi < zj in %r" % (lineno, raw)
            )
        d = pairs.setdefault((zi, zj), {})
        if which in d:
            raise RuntimeError(
                "alpb_and_xfac_pm6:%d: duplicate %s(%d,%d)"
                % (lineno, which, zi, zj)
            )
        d[which] = norm_fortran(m.group(4))
        lines_by_key[(which, zi, zj)] = (lineno, raw.rstrip())

    # every pair must have both members
    for (zi, zj), d in pairs.items():
        if set(d) != {"alpb", "xfac"}:
            raise RuntimeError(
                "unmatched pair (%d,%d): only %r present" % (zi, zj, sorted(d))
            )

    # ---- self-check path B ----
    check = {}
    for m in RE_PAIR_B.finditer("\n".join(sub)):
        val = m.group(4)
        if float(val.lower().replace("d", "e")) == 0.0 and "(" not in m.group(0):
            continue
        check[(m.group(1), int(m.group(2)), int(m.group(3)))] = float(
            val.lower().replace("d", "e")
        )
    keys_a = {(w, zi, zj) for (zi, zj), d in pairs.items() for w in d}
    if keys_a != set(check):
        raise RuntimeError(
            "alpb/xfac self-check key mismatch: %d vs %d"
            % (len(keys_a), len(check))
        )
    for (w, zi, zj) in keys_a:
        if float(pairs[(zi, zj)][w]) != check[(w, zi, zj)]:
            raise RuntimeError(
                "alpb/xfac self-check value mismatch at %s(%d,%d)" % (w, zi, zj)
            )
    return pairs, lines_by_key


# ---------------------------------------------------------------------------
# parameters_C.F90 list parsing (repeat syntax, continuations)
# ---------------------------------------------------------------------------

def logical_lines(path):
    """Yield (first_lineno, joined_statement) with '&' continuations merged
    and comments stripped."""
    phys = open(path, "r", encoding="utf-8").read().splitlines()
    out = []
    cur = None
    cur_start = None
    for n, raw in enumerate(phys, 1):
        s = strip_comment(raw).rstrip()
        if cur is not None:
            if not s.strip():
                continue                     # blank/comment inside continuation
            body = s.strip()
            if body.startswith("&"):
                body = body[1:]
            if body.rstrip().endswith("&"):
                cur += body.rstrip()[:-1]
                continue
            cur += body
            out.append((cur_start, cur))
            cur = None
            continue
        if not s.strip():
            continue
        if s.rstrip().endswith("&"):
            cur = s.rstrip()[:-1]
            cur_start = n
        else:
            out.append((n, s))
    if cur is not None:
        raise RuntimeError("%s: dangling continuation at EOF" % path)
    return out


def expand_list_a(body):
    """Path A: split on commas, item regex `N * value` | value."""
    items = []
    for part in body.split(","):
        part = part.strip()
        if not part:
            raise RuntimeError("empty list item in %r" % body)
        m = re.fullmatch(r"(?:(\d+)\s*\*\s*)?(.+)", part)
        rep = int(m.group(1)) if m.group(1) else 1
        items.extend([m.group(2).strip()] * rep)
    return items


def expand_list_b(body):
    """Path B: single findall tokenisation (independent implementation)."""
    toks = re.findall(
        r"(?:(\d+)\s*\*\s*)?(\.true\.|\.false\.|" + NUM + r")\s*(?:,|$)",
        body.strip(), re.IGNORECASE,
    )
    items = []
    for rep, val in toks:
        items.extend([val.strip()] * (int(rep) if rep else 1))
    return items


def list_value(tok, kind):
    t = tok.strip().lower()
    if kind == "int":
        return int(t)
    if kind == "logical":
        if t == ".true.":
            return 1
        if t == ".false.":
            return 0
        raise RuntimeError("bad logical %r" % tok)
    if kind == "float":
        return norm_fortran(tok)
    raise RuntimeError(kind)


def parse_parameters_c(path):
    """Extract ios, iop, iod, npq(:,1..3), main_group, ndelec, ams (lists)
    and eheat (scalar statements) from parameters_C.F90."""
    targets_list = {
        "ios": ("int", 107), "iop": ("int", 107), "iod": ("int", 107),
        "ndelec": ("int", 107), "main_group": ("logical", 107),
        "ams": ("float", 107),
    }
    npq = {}           # {col: [107 ints]}
    arrays = {}        # {name: [values]}
    eheat = {}         # {z: normalized string}
    eheat_lines = {}
    list_lines = {}

    ll = logical_lines(path)
    for lineno, stmt in ll:
        m = re.match(r"^\s*data\s+([A-Za-z_]\w*)\s*", stmt, re.IGNORECASE)
        if m is None:
            continue
        name = m.group(1).lower()
        rest = stmt[m.end():]

        if name == "eheat":
            sm = re.match(
                r"^\(\s*(\d+)\s*\)\s*/\s*(" + NUM + r")\s*/\s*$", rest
            )
            if sm is None:
                # eheat_sparkles handled separately; plain eheat must parse
                raise RuntimeError(
                    "parameters_C:%d: eheat line failed: %r" % (lineno, stmt)
                )
            z = int(sm.group(1))
            if z in eheat:
                raise RuntimeError("duplicate eheat(%d)" % z)
            eheat[z] = norm_fortran(sm.group(2))
            eheat_lines[z] = (lineno, stmt.strip())
            continue

        if name == "npq":
            sm = re.match(
                r"^\(\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*\)\s*/(.*)/\s*$", rest
            )
            if sm is None:
                raise RuntimeError(
                    "parameters_C:%d: npq line failed: %r" % (lineno, stmt)
                )
            lo, hi, col = int(sm.group(1)), int(sm.group(2)), int(sm.group(3))
            body = sm.group(4)
            a = expand_list_a(body)
            b = expand_list_b(body)
            if a != b:
                raise RuntimeError(
                    "parameters_C:%d: npq col %d list self-check mismatch "
                    "(%d vs %d items)" % (lineno, col, len(a), len(b))
                )
            if len(a) != hi - lo + 1:
                raise RuntimeError(
                    "parameters_C:%d: npq col %d has %d items, expected %d"
                    % (lineno, col, len(a), hi - lo + 1)
                )
            npq[col] = [list_value(t, "int") for t in a]
            list_lines["npq_%d" % col] = (lineno, stmt.strip()[:100])
            continue

        if name in targets_list:
            kind, want = targets_list[name]
            sm = re.match(r"^/(.*)/\s*$", rest.strip())
            if sm is None:
                raise RuntimeError(
                    "parameters_C:%d: %s line failed: %r" % (lineno, name, stmt)
                )
            body = sm.group(1)
            a = expand_list_a(body)
            b = expand_list_b(body)
            if a != b:
                raise RuntimeError(
                    "parameters_C:%d: %s list self-check mismatch (%d vs %d)"
                    % (lineno, name, len(a), len(b))
                )
            if len(a) != want:
                raise RuntimeError(
                    "parameters_C:%d: %s has %d items, expected %d"
                    % (lineno, name, len(a), want)
                )
            if name in arrays:
                raise RuntimeError("duplicate data for %s" % name)
            arrays[name] = [list_value(t, kind) for t in a]
            list_lines[name] = (lineno, stmt.strip()[:100])
            continue

        # other arrays (eisol, eheat_sparkles, partyp, ...) are not extracted
        continue

    for name in targets_list:
        if name not in arrays:
            raise RuntimeError("array %s not found in parameters_C.F90" % name)
    for col in (1, 2, 3):
        if col not in npq:
            raise RuntimeError("npq column %d not found" % col)
    if len(eheat) == 0:
        raise RuntimeError("no eheat data found")
    return arrays, npq, eheat, eheat_lines, list_lines


# ---------------------------------------------------------------------------
# CSV output helpers
# ---------------------------------------------------------------------------

def provenance(src_files, extra=None):
    lines = [
        "# PROVENANCE: extracted from MOPAC (Molecular Orbital PACkage)",
        "# source repo: %s  tag: %s" % (REPO_URL, TAG),
    ]
    for f in src_files:
        lines.append("# source file: %s" % f)
    lines.append("# license: %s" % LICENSE)
    lines.append("# extraction script: %s" % SCRIPT)
    lines.append("# note: %s" % NOTE)
    if extra:
        for e in extra:
            lines.append("# " + e)
    return "\n".join(lines) + "\n"


def write_csv(path, header_comment, columns, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header_comment)
        fh.write(",".join(columns) + "\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    print("wrote %s  (%d rows)" % (path, len(rows)))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) != 2:
        sys.exit("usage: extract_pm6_params.py <mopac-source-root>")
    root = sys.argv[1]
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(proj, "src", "data")
    os.makedirs(data_dir, exist_ok=True)

    f_pm6 = os.path.join(root, "src", "models", "parameters_for_PM6_C.F90")
    f_spk = os.path.join(root, "src", "models",
                         "parameters_for_PM6_Sparkles_C.F90")
    f_par = os.path.join(root, "src", "models", "parameters_C.F90")
    for f in (f_pm6, f_spk, f_par):
        if not os.path.isfile(f):
            sys.exit("missing source file: %s" % f)

    # ---- parse ----
    pm6, pm6_lines = parse_scalar_data_file(f_pm6, set(PM6_ARRAYS),
                                            "parameters_for_PM6_C")
    spk, spk_lines = parse_scalar_data_file(f_spk, set(SPARKLE_ARRAYS),
                                            "parameters_for_PM6_Sparkles_C")
    pairs, pair_lines = parse_alpb_xfac(f_pm6)
    arrays, npq, eheat, eheat_lines, list_lines = parse_parameters_c(f_par)

    # ---- counts per array ----
    counts = OrderedDict()
    for name in PM6_ARRAYS:
        counts[name] = sum(1 for (n, _, _) in pm6 if n == name)
    for name in SPARKLE_ARRAYS:
        counts[name] = sum(1 for (n, _, _) in spk if n == name)
    counts["alpb"] = len(pairs)
    counts["xfac"] = len(pairs)
    for name in ("ios", "iop", "iod", "ndelec", "main_group", "ams"):
        counts[name] = len(arrays[name])
    for col, tag in ((1, "npq_s"), (2, "npq_p"), (3, "npq_d")):
        counts[tag] = len(npq[col])
    counts["eheat"] = len(eheat)

    print("\n--- parsed value counts per array ---")
    for k, v in counts.items():
        print("  %-12s %5d" % (k, v))

    # ---- helper accessors (normalized strings; '0' when absent) ----
    def g(name, i, j=None):
        return pm6.get((name, i, j), "0")

    def gs(name, i, j=None):
        return spk.get((name, i, j), "0")

    # ---- spot-check anchors ----
    anchors = [
        ("uss6", 1, None, -11.246958),
        ("betas6", 1, None, -8.352984),
        ("zs6", 1, None, 1.268641),
        ("gss6", 1, None, 14.448686),
        ("gues61", 1, 1, 0.024184),
        ("uss6", 6, None, -51.089653),
    ]
    for name, i, j, want in anchors:
        got = float(g(name, i, j))
        if got != want:
            raise RuntimeError(
                "spot-check FAILED: %s(%s,%s) = %r, want %r"
                % (name, i, j, got, want)
            )
    if float(pairs[(1, 1)]["alpb"]) != 3.540942:
        raise RuntimeError("spot-check FAILED: alpb(1,1)")
    if float(pairs[(1, 1)]["xfac"]) != 2.243587:
        raise RuntimeError("spot-check FAILED: xfac(1,1)")
    if float(pairs[(5, 1)]["alpb"]) != 2.615231:
        raise RuntimeError("spot-check FAILED: alpb(5,1)")
    if float(eheat[1]) != 52.102:
        raise RuntimeError("spot-check FAILED: eheat(1)")
    print("all spot-check anchors passed")

    # =======================================================================
    # 1. pm6_parameters.csv
    # =======================================================================
    core = ["uss6", "upp6", "udd6", "zs6", "zp6", "zd6", "betas6", "betap6",
            "betad6", "gss6", "gsp6", "gpp6", "gp26", "hsp6"]
    cols = ["z", "sym", "uss", "upp", "udd", "zs", "zp", "zd", "betas",
            "betap", "betad", "gss", "gsp", "gpp", "gp2", "hsp", "zsn",
            "zpn", "zdn", "f0sd", "g2sd", "alp", "poc",
            "g1_k", "g1_l", "g1_m", "g2_k", "g2_l", "g2_m",
            "g3_k", "g3_l", "g3_m", "g4_k", "g4_l", "g4_m"]
    rows = []
    pm6_elements = []
    for z in range(1, 108):
        if not any(float(g(n, z)) != 0.0 for n in core):
            continue
        pm6_elements.append(z)
        row = [z, sym(z)]
        for n in core:
            row.append(g(n, z))
        for n in ("zsn6", "zpn6", "zdn6", "f0sd6", "g2sd6", "alp6", "poc_6"):
            row.append(g(n, z))
        for k in (1, 2, 3, 4):
            row.append(g("gues61", z, k))
            row.append(g("gues62", z, k))
            row.append(g("gues63", z, k))
        rows.append(row)
    write_csv(
        os.path.join(data_dir, "pm6_parameters.csv"),
        provenance(
            ["src/models/parameters_for_PM6_C.F90"],
            ["rows: elements 1..107 with any nonzero uss..hsp; absent "
             "values emitted as 0",
             "sym: standard periodic symbols for Z=1..96; MOPAC labels "
             "(elemts_C.F90) for Z=97..107 (Bk,Mi,XX,+3,-3,Cb,++,+,--,-,Tv)",
             "gN_k/gN_l/gN_m = gues61/gues62/gues63(z,N) Gaussian core-core "
             "terms; poc = poc_6",
             "not emitted (parsed but outside schema): polvo6, CPE_Zet6, "
             "CPE_Z06, CPE_B6, CPE_Xlo6, CPE_Xhi6"],
        ),
        cols, rows,
    )

    # =======================================================================
    # 2. pm6_pair_parameters.csv
    # =======================================================================
    prow = [[zi, zj, d["alpb"], d["xfac"]]
            for (zi, zj), d in sorted(pairs.items())]
    write_csv(
        os.path.join(data_dir, "pm6_pair_parameters.csv"),
        provenance(
            ["src/models/parameters_for_PM6_C.F90 "
             "(subroutine alpb_and_xfac_pm6)"],
            ["pairs stored as in source with zi >= zj; MOPAC symmetrizes "
             "at runtime (switch.F90)"],
        ),
        ["zi", "zj", "alpb", "xfac"], prow,
    )

    # =======================================================================
    # 3. pm6_global.csv
    # =======================================================================
    grow = []
    for i in range(1, 61):
        grow.append([i, pm6.get(("v_par6", i, None), "0")])
    write_csv(
        os.path.join(data_dir, "pm6_global.csv"),
        provenance(
            ["src/models/parameters_for_PM6_C.F90 (v_par6)"],
            ["indices without a data statement in the source default to 0"],
        ),
        ["index", "value"], grow,
    )

    # =======================================================================
    # 4. pm6_sparkles.csv
    # =======================================================================
    srow = []
    spk_elements = sorted({i for (_, i, _) in spk})
    for z in spk_elements:
        srow.append([
            z, sym(z), gs("gss6sp", z), gs("alp6sp", z),
            gs("gues6sp1", z, 1), gs("gues6sp2", z, 1), gs("gues6sp3", z, 1),
            gs("gues6sp1", z, 2), gs("gues6sp2", z, 2), gs("gues6sp3", z, 2),
        ])
    write_csv(
        os.path.join(data_dir, "pm6_sparkles.csv"),
        provenance(
            ["src/models/parameters_for_PM6_Sparkles_C.F90"],
            ["lanthanide 3+ sparkle model: gss = gss6sp, alp = alp6sp, "
             "gN_k/gN_l/gN_m = gues6sp1/gues6sp2/gues6sp3(z,N), N=1..2"],
        ),
        ["z", "sym", "gss", "alp",
         "g1_k", "g1_l", "g1_m", "g2_k", "g2_l", "g2_m"],
        srow,
    )

    # =======================================================================
    # 5. element_data.csv
    # =======================================================================
    erow = []
    for z in range(1, 108):
        i = z - 1
        ios, iop, iod = arrays["ios"][i], arrays["iop"][i], arrays["iod"][i]
        erow.append([
            z, sym(z), ios, iop, iod,
            npq[1][i], npq[2][i], npq[3][i],
            arrays["main_group"][i], arrays["ndelec"][i],
            eheat.get(z, "0"), arrays["ams"][i], ios + iop + iod,
        ])
    write_csv(
        os.path.join(data_dir, "element_data.csv"),
        provenance(
            ["src/models/parameters_C.F90 (ios, iop, iod, npq, main_group, "
             "ndelec, eheat, ams)"],
            ["tore (core charge) has no data statement; it is derived as "
             "tore = ios + iop + iod (src/run_mopac.F90:129, also "
             "src/interface/mopac_api_initialize.F90:118)",
             "runtime overrides NOT applied here: switch.F90 "
             "fractional_metal_ion sets tore(85)=-0.5, tore(87)=+0.5 for "
             "pseudo-ion use with transition metals",
             "eheat entries absent from the source (Z=84,85,87-89,91-101) "
             "are emitted as 0",
             "main_group: 1=.true., 0=.false.; eheat_kcal in kcal/mol; "
             "mass = ams (amu)"],
        ),
        ["z", "sym", "ios", "iop", "iod", "npq_s", "npq_p", "npq_d",
         "main_group", "ndelec", "eheat_kcal", "mass", "tore"],
        erow,
    )

    # =======================================================================
    # report
    # =======================================================================
    d_elements = sorted(i for (n, i, j) in pm6
                        if n == "zd6" and float(pm6[(n, i, j)]) != 0.0)

    rel_pm6 = "src/models/parameters_for_PM6_C.F90"
    rel_spk = "src/models/parameters_for_PM6_Sparkles_C.F90"
    rel_par = "src/models/parameters_C.F90"

    def quote(fdict, key, rel):
        lineno, text = fdict[key]
        return "`%s:%d`: `%s`" % (rel, lineno, text.strip())

    spot_rows = []

    def spot(desc, srcq, csv_val):
        spot_rows.append((desc, srcq, csv_val))

    spot("uss6(1)", quote(pm6_lines, ("uss6", 1, None), rel_pm6), g("uss6", 1))
    spot("betas6(1)", quote(pm6_lines, ("betas6", 1, None), rel_pm6),
         g("betas6", 1))
    spot("zs6(1)", quote(pm6_lines, ("zs6", 1, None), rel_pm6), g("zs6", 1))
    spot("gss6(1)", quote(pm6_lines, ("gss6", 1, None), rel_pm6), g("gss6", 1))
    spot("gues61(1,1)", quote(pm6_lines, ("gues61", 1, 1), rel_pm6),
         g("gues61", 1, 1))
    spot("uss6(6)", quote(pm6_lines, ("uss6", 6, None), rel_pm6), g("uss6", 6))
    spot("zd6(22) Ti", quote(pm6_lines, ("zd6", 22, None), rel_pm6),
         g("zd6", 22))
    spot("f0sd6(26) Fe", quote(pm6_lines, ("f0sd6", 26, None), rel_pm6),
         g("f0sd6", 26))
    spot("v_par6(1)", quote(pm6_lines, ("v_par6", 1, None), rel_pm6),
         pm6[("v_par6", 1, None)])
    spot("alpb(1,1)", quote(pair_lines, ("alpb", 1, 1), rel_pm6),
         pairs[(1, 1)]["alpb"])
    spot("xfac(1,1)", quote(pair_lines, ("xfac", 1, 1), rel_pm6),
         pairs[(1, 1)]["xfac"])
    spot("alpb(5,1)", quote(pair_lines, ("alpb", 5, 1), rel_pm6),
         pairs[(5, 1)]["alpb"])
    spot("gss6sp(57) La", quote(spk_lines, ("gss6sp", 57, None), rel_spk),
         gs("gss6sp", 57))
    spot("eheat(1)", "`%s:%d`: `%s`" % (rel_par, eheat_lines[1][0],
                                        eheat_lines[1][1]), eheat[1])
    spot("ams(1)", "`%s:%d`: `data ams / 1.00790d0, ...`"
         % (rel_par, list_lines["ams"][0]), arrays["ams"][0])
    spot("ios(24) Cr", "`%s:%d`: `data ios ... (row K-Kr: '1, 2, 2, 2, 2, 1, "
         "2, ...' -> Cr=1)`" % (rel_par, list_lines["ios"][0]),
         arrays["ios"][23])

    rpt = []
    rpt.append("# PM6 parameter extraction report")
    rpt.append("")
    rpt.append("Source: MOPAC %s (%s), license %s." % (TAG, REPO_URL, LICENSE))
    rpt.append("Extraction script: `%s`, run with Python %s."
               % (SCRIPT, sys.version.split()[0]))
    rpt.append("")
    rpt.append("## Parsed value counts per array")
    rpt.append("")
    rpt.append("| array | count |")
    rpt.append("|---|---|")
    for k, v in counts.items():
        rpt.append("| %s | %d |" % (k, v))
    rpt.append("")
    rpt.append("Self-check: every file was parsed via two independent regex "
               "paths and the two result sets were compared key-by-key and "
               "value-by-value (script raises on any mismatch). List-style "
               "data statements (`N*x` repeats, `&` continuations) were "
               "expanded by two independent tokenizers and compared "
               "element-wise; each list length was verified against the "
               "declared dimension (107).")
    rpt.append("")
    rpt.append("## Elements with PM6 parameters")
    rpt.append("")
    rpt.append("%d elements have at least one nonzero value among "
               "uss..hsp and appear in `pm6_parameters.csv`:" %
               len(pm6_elements))
    rpt.append("")
    rpt.append(", ".join("%d(%s)" % (z, sym(z)) for z in pm6_elements))
    rpt.append("")
    rpt.append("## Elements with d orbitals (zd6 nonzero): %d"
               % len(d_elements))
    rpt.append("")
    rpt.append(", ".join("%d(%s)" % (z, sym(z)) for z in d_elements))
    rpt.append("")
    rpt.append("## Pairwise core-core parameters")
    rpt.append("")
    rpt.append("%d (zi,zj) pairs, each with both alpb and xfac "
               "(zi >= zj as stored; MOPAC symmetrizes at runtime)."
               % len(pairs))
    rpt.append("")
    rpt.append("## Sparkles")
    rpt.append("")
    rpt.append("Lanthanide 3+ sparkles for Z=%d..%d (%d elements): "
               "gss6sp, alp6sp and two Gaussians gues6sp1/2/3(z,1..2)."
               % (min(spk_elements), max(spk_elements), len(spk_elements)))
    rpt.append("")
    rpt.append("## Spot checks (Fortran source line vs CSV value)")
    rpt.append("")
    rpt.append("| quantity | source line | CSV value |")
    rpt.append("|---|---|---|")
    for desc, srcq, val in spot_rows:
        rpt.append("| %s | %s | %s |" % (desc, srcq, val))
    rpt.append("")
    rpt.append("## Anomalies and notes")
    rpt.append("")
    rpt.append("- `tore` has no `data` statement anywhere in the source; "
               "MOPAC computes `tore = ios + iop + iod` "
               "(src/run_mopac.F90:129 and "
               "src/interface/mopac_api_initialize.F90:118). "
               "`element_data.csv` emits that derived value.")
    rpt.append("- switch.F90 `fractional_metal_ion` unconditionally "
               "overrides `tore(85) = -0.5` and `tore(87) = +0.5` at "
               "runtime (pseudo-halide / pseudo-alkali ions for transition "
               "metal work). The CSV keeps the base derived values "
               "(85 -> 7, 87 -> 1); apply the override in code if needed.")
    rpt.append("- `eheat` has no data statements for Z=84, 85, 87-89, "
               "91-101; those rows are emitted as 0.")
    rpt.append("- v_par6 only has data statements for indices "
               "1, 2, 7, 8, 9, 10, 11; all other indices are emitted as 0 "
               "(uninitialised in the Fortran module; static storage "
               "zero-fills them in practice).")
    rpt.append("- Element 98 in parameters_for_PM6_C.F90 is 'Mithril' "
               "(MOPAC internal test element, uss6/betas6/zs6/gss6 present) "
               "and element 102 is the capped bond 'Cb' with "
               "betas6 = -9999999.0. Elements 100/101/103-106 are sparkles "
               "with only alp6 = 1.5; none of these appear in "
               "pm6_parameters.csv unless they have a nonzero uss..hsp "
               "entry (98 and 102 do, sparkles do not).")
    rpt.append("- ios contains negative occupancies for the charged "
               "pseudo-elements (Z=101 '-3' -> -3, 105 '--' -> -2, "
               "106 '-' -> -1), which propagate into the derived tore.")
    rpt.append("- ams(98) = 0.00005 (Mithril) and ams(102) = 1.0079 "
               "(capped bond) are intentional in the source.")
    rpt.append("- polvo6 and the CPE_* arrays were parsed (see counts) but "
               "are outside the requested pm6_parameters.csv schema and "
               "are not emitted.")
    rpt.append("- Z=97..107 symbols use MOPAC's elemts_C.F90 labels: "
               "Bk, Mi, XX, +3, -3, Cb, ++, +, --, -, Tv. Note MOPAC's "
               "cap_elemnt array disagrees at Z=98 ('CF' vs 'Mi'); the "
               "primary `elemnt` array was used.")
    rpt.append("- THIRD_PARTY_NOTICES.md is referenced by the CSV "
               "provenance headers as the canonical license notice "
               "location for these extracted constants.")
    rpt.append("")

    rpt_path = os.path.join(proj, "tools", "extract_report.md")
    with open(rpt_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rpt))
    print("wrote %s" % rpt_path)
    print("\nextraction completed successfully")


if __name__ == "__main__":
    main()
