"""
Shared helpers for the ndfeb-slm data pipeline:
  - text normalisation for title / DOI matching
  - processing-method normalisation
  - dopant -> element parsing
  - rule-based QC flags for suspicious extracted values

Imported by split_gold_set.py and eda_ndfeb.py.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

PROPS = ["hcj_kOe", "br_T", "bhmax_MGOe", "tc_C"]
NUMERIC = PROPS + ["annealing_temp_C"]

# ------------------------------------------------------------------ matching keys
def norm_title(s):
    """Lower-case, strip, collapse whitespace, drop a trailing period (the 'case-insensitive stripped' key)."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".").strip()


def norm_title_alnum(s):
    """Looser key: letters and digits only. Catches 'Spark Plasma' vs 'Spark-Plasma', stray spaces, etc."""
    return re.sub(r"[^a-z0-9]", "", norm_title(s))


def norm_doi(s):
    if not isinstance(s, str) or not s.strip():
        return ""
    s = s.strip().lower()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", s)


def leakage_groups(df):
    """
    Union-find over rows: two rows are in the same group if they share a DOI or an
    alphanumeric-normalised title. Rows in one group must land on the same side of the split.
    """
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    for key_fn, col in ((norm_doi, "doi"), (norm_title_alnum, "title")):
        first = {}
        for i, v in enumerate(df[col].map(key_fn)):
            if not v:
                continue
            if v in first:
                union(i, first[v])
            else:
                first[v] = i
    return np.array([find(i) for i in range(len(df))])


# ------------------------------------------------------------------ processing method
_PROC_RULES = [
    ("Simulation (not experimental)", ["simulation"]),
    ("Chemical / reduction-diffusion", ["reduction-diffusion", "reduction diffusion", "diffusion-reduction"]),
    ("Grain boundary diffusion / coating", ["grain boundary diffus", "gbd", "diffus", "dip-coat", "dip coat",
                                            "electrophoretic", "chemical bath", "coating", "two-end"]),
    ("Spark plasma sintering", ["spark plasma", "sps", "spark-plasma", "field-assisted sintering"]),
    ("HDDR / hydrogen processing", ["hddr", "hydrogenation", "hydrogen"]),
    ("Hot deformation / hot pressing", ["hot-deform", "hot deform", "die-upset", "die upset", "die upsetting",
                                        "hot-press", "hot press", "hot working", "semi-solid"]),
    ("Film deposition", ["sputter", "pulsed laser deposition", "pulse-laser", "epitaxial", "deposition",
                         "laser annealing", "thin film"]),
    ("Melt spinning / rapid solidification", ["melt-spun", "melt spun", "melt-spin", "melt spin", "rapid",
                                              "quench", "as-spun", "melt-spinning"]),
    ("Additive manufacturing", ["laser powder", "selective laser", "additive", "3d", "fused deposition",
                                "fdm", "baam", "cold spray"]),
    ("Bonded / moulded", ["bond", "compression mold", "injection mold", "extrusion", "moulding", "molding"]),
    ("Milling / mechanochemical", ["ball mill", "ball-mill", "mechanical", "mechanochem", "milling", "hebm"]),
    ("Chemical / reduction-diffusion", ["reduction-diffusion", "reduction diffusion", "chemical", "sol-gel", "solvothermal",
                                        "combustion", "sonochem", "self-assembly"]),
    ("Amorphous crystallisation / casting", ["amorphous", "crystalliz", "devitrif", "copper mold", "casting",
                                             "arc-melt", "solidification", "glassy", "atomiz"]),
    ("Conventional sintering", ["sinter", "powder metallurg", "powder-metallurg", "strip cast", "jet mill",
                                "dual alloy", "double main phase", "dual-main-phase", "blending"]),
    ("Annealing / heat treatment", ["anneal", "heat treatment", "temper"]),
]


def normalize_processing(s):
    if not isinstance(s, str) or not s.strip():
        return "Not reported"
    t = s.lower()
    for label, keys in _PROC_RULES:
        if any(k in t for k in keys):
            return label
    return "Other"


# ------------------------------------------------------------------ dopants -> elements
ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As
Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn""".split())

_NAMES = {
    "dysprosium": "Dy", "terbium": "Tb", "praseodymium": "Pr", "neodymium": "Nd", "lanthanum": "La",
    "cerium": "Ce", "gallium": "Ga", "copper": "Cu", "aluminium": "Al", "aluminum": "Al", "cobalt": "Co",
    "boron": "B", "carbon": "C", "oxygen": "O", "rgo": "C", "graphene": "C", "vanadium": "V",
}
# Carriers in compounds such as DyF3, TbH2, Dy2O3, DyN, and the Nd2Fe14B matrix itself
EXCLUDE_FROM_DOPANTS = {"H", "F", "O", "N", "Fe", "B"}
_JUNK = {"none", "and", "n/a", "na", "-", ""}


def parse_dopant_elements(s):
    """'Ce85Al15, Pr70Cu15Al15' -> {'Ce','Al','Pr','Cu'}; 'Dysprosium, Ga' -> {'Dy','Ga'}."""
    if not isinstance(s, str) or s.strip().lower() in _JUNK:
        return set()
    t = s
    for name, sym in _NAMES.items():
        t = re.sub(rf"\b{name}\b", sym, t, flags=re.I)
    found = {m for m in re.findall(r"[A-Z][a-z]?", t) if m in ELEMENTS}
    return found - EXCLUDE_FROM_DOPANTS


# ------------------------------------------------------------------ QC flags
FOUR_PI = 12.566


def _is_nd_fe_b(row):
    s = f"{row.get('title', '')} {row.get('composition', '')}"
    has_rfeb = re.search(r"Fe\W*_?\(?14\)?\W*B|Fe[-–]B|FeB|R-Fe-B|RE-Fe-B|Fe\s*\d*\s*B\s*\d", s)
    return bool(re.search(r"Nd", s) or has_rfeb)


def qc_flags(row):
    """Return a list of human-readable reasons a row deserves a closer look."""
    f = []
    h, br, bh, tc, ta = (row.get(c) for c in ["hcj_kOe", "br_T", "bhmax_MGOe", "tc_C", "annealing_temp_C"])

    for c in PROPS:
        v = row.get(c)
        if pd.notna(v) and abs(v - FOUR_PI) < 1e-3:
            f.append(f"{c}=12.566 (4π: unit-conversion artefact, not a measured value)")
    if pd.notna(h) and pd.notna(bh) and h == bh:
        f.append("Hcj == BHmax (value copied into two fields?)")
    if pd.notna(br) and br > 1.61:
        f.append("Br > 1.61 T (above Nd2Fe14B saturation)")
    if pd.notna(bh) and bh > 59:
        f.append("BHmax > 59 MGOe (above record sintered magnets, theoretical max ~64)")
    if pd.notna(bh) and pd.notna(br) and bh > 25 * br ** 2 * 1.02:
        f.append("BHmax > Br²/4μ0 limit for the reported Br")
    if pd.notna(h) and h > 40:
        f.append("Hcj > 40 kOe (very high, verify)")
    if pd.notna(tc) and (tc < 250 or tc > 420):
        f.append("Tc outside 250–420 °C (Nd2Fe14B ≈ 312 °C, Co raises it)")
    if pd.notna(tc) and tc in (300, 300.0):
        f.append("Tc = 300 exactly (possibly a test/operating temperature, not Curie point)")
    if pd.notna(ta) and ta >= 1000:
        f.append("annealing_temp ≥ 1000 °C (probably the sintering temperature)")
    if pd.notna(ta) and abs((ta * 100) % 100 - 15) < 0.5:
        f.append("annealing_temp ends in .15 (Kelvin value stored as °C?)")
    if not _is_nd_fe_b(row):
        f.append("composition/title is not Nd-Fe-B (Sm-Co, MnBi, soft magnet, ...)")
    proc = str(row.get("processing_method", "")).lower()
    if "simulation" in proc:
        f.append("computational study (simulation), not experimental")
    if re.search(r"\breview\b", str(row.get("title", "")), re.I):
        f.append("review article (values may be quoted from other work)")
    return f


def add_qc_columns(df):
    df = df.copy()
    flags = df.apply(lambda r: qc_flags(r.to_dict()), axis=1)
    df["qc_flag_count"] = flags.map(len)
    df["qc_flags"] = flags.map("; ".join)
    return df
