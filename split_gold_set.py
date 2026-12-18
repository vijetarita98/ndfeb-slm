"""
Step 4A - reproducible Train / Gold-test split for ndfeb-slm.

Inputs : ndfeb_database.csv, filtered_ndfeb.json (title + abstract per paper)
Outputs: train_244.csv, gold_test_50.csv, gold_test_50_for_review.csv, split_report.txt

How the split works
1. Rows that share a DOI or an alphanumeric-normalised title are grouped (near-duplicates);
   any multi-row group goes entirely to train so the gold set cannot leak.
2. Each row gets a stratum from WHICH properties it reports (Hcj / Br / BHmax / Tc).
   Rare combinations are merged so every stratum has enough rows.
3. Gold quotas per stratum are proportional to the stratum size (largest-remainder rounding),
   with a floor of MIN_PER_STRATUM so rare properties such as Tc are not left with 1-2 rows.
4. Rows are drawn within each stratum with random_state=42.

Usage: python split_gold_set.py [--db ndfeb_database.csv] [--json filtered_ndfeb.json]
"""

import argparse
import json
import sys
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ndfeb_qc import (NUMERIC, PROPS, add_qc_columns, leakage_groups, norm_doi,
                      norm_title, norm_title_alnum, normalize_processing)

RANDOM_STATE = 42
N_GOLD = 50
MIN_PER_STRATUM = 5          # floor so rare property groups are still represented
FUZZY_LEAK_THRESHOLD = 0.92  # title similarity above which train/gold rows are reported as near-duplicates


# ------------------------------------------------------------------ strata
def property_stratum(row):
    has = {p: pd.notna(row[p]) for p in PROPS}
    if has["tc_C"]:
        return "Tc (+any)"                 # Tc is rare: every Tc row in one stratum
    if has["br_T"] and (has["hcj_kOe"] or has["bhmax_MGOe"]):
        return "Br + other"
    if has["br_T"]:
        return "Br only"
    if has["hcj_kOe"] and has["bhmax_MGOe"]:
        return "Hcj + BHmax"
    if has["hcj_kOe"]:
        return "Hcj only"
    if has["bhmax_MGOe"]:
        return "BHmax only"
    return "none"


def allocate_quotas(sizes, n_total, floor):
    """Proportional allocation with a per-stratum floor, then largest-remainder rounding to hit n_total exactly."""
    sizes = pd.Series(sizes)
    quota = sizes.clip(upper=floor).astype(int)          # floor (can't exceed the stratum size)
    remaining = n_total - quota.sum()
    if remaining < 0:
        raise ValueError("MIN_PER_STRATUM too large for N_GOLD")
    spare = sizes - quota
    raw = spare / spare.sum() * remaining
    add = np.floor(raw).astype(int)
    leftover = remaining - add.sum()
    order = (raw - add).sort_values(ascending=False).index
    add[order[:leftover]] += 1
    return (quota + add).clip(upper=sizes)


# ------------------------------------------------------------------ abstracts
def load_abstracts(json_path):
    with open(json_path, encoding="utf-8") as f:
        papers = json.load(f)
    if isinstance(papers, dict):                      # e.g. {"results": [...]}
        papers = next(v for v in papers.values() if isinstance(v, list))
    by_title, by_alnum, by_doi = {}, {}, {}
    for p in papers:
        t, a = p.get("title") or p.get("display_name") or "", p.get("abstract") or ""
        by_title.setdefault(norm_title(t), (t, a))
        by_alnum.setdefault(norm_title_alnum(t), (t, a))
        d = norm_doi(p.get("doi") or "")
        if d:
            by_doi.setdefault(d, (t, a))
    return by_title, by_alnum, by_doi


def attach_abstracts(gold, json_path):
    by_title, by_alnum, by_doi = load_abstracts(json_path)
    alnum_keys = list(by_alnum)
    out = []
    for _, r in gold.iterrows():
        method, hit = "unmatched", None
        if norm_title(r["title"]) in by_title:
            method, hit = "exact (case-insensitive, stripped)", by_title[norm_title(r["title"])]
        elif norm_title_alnum(r["title"]) in by_alnum:
            method, hit = "alphanumeric-normalised title", by_alnum[norm_title_alnum(r["title"])]
        elif norm_doi(r["doi"]) in by_doi:
            method, hit = "DOI", by_doi[norm_doi(r["doi"])]
        else:
            close = get_close_matches(norm_title_alnum(r["title"]), alnum_keys, n=1, cutoff=0.9)
            if close:
                method, hit = "fuzzy title (verify!)", by_alnum[close[0]]
        out.append({"abstract_match": method,
                    "json_title": hit[0] if hit else "",
                    "abstract": hit[1] if hit else ""})
    return pd.concat([gold.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ------------------------------------------------------------------ checks & report
def leakage_report(train, gold):
    lines = []
    d_tr = {norm_doi(x) for x in train["doi"]} - {""}
    d_go = {norm_doi(x) for x in gold["doi"]} - {""}
    t_tr = {norm_title_alnum(x) for x in train["title"]} - {""}
    t_go = {norm_title_alnum(x) for x in gold["title"]} - {""}
    doi_overlap, title_overlap = d_tr & d_go, t_tr & t_go
    lines.append(f"DOI overlap train∩gold          : {len(doi_overlap)}")
    lines.append(f"Normalised-title overlap        : {len(title_overlap)}")
    near = []
    for g in gold["title"]:
        for t in train["title"]:
            s = SequenceMatcher(None, norm_title_alnum(g), norm_title_alnum(t)).ratio()
            if s >= FUZZY_LEAK_THRESHOLD:
                near.append((round(s, 3), g, t))
    lines.append(f"Fuzzy near-duplicates (≥{FUZZY_LEAK_THRESHOLD})  : {len(near)}")
    for s, g, t in near:
        lines.append(f"   {s}  GOLD: {g}\n          TRAIN: {t}")
    ok = not doi_overlap and not title_overlap and not near
    lines.append("LEAKAGE CHECK: " + ("PASSED - zero DOI/title overlap" if ok else "FAILED"))
    return ok, "\n".join(lines)


def side_by_side(train, gold, full):
    rows = []
    for c in NUMERIC:
        a, b = train[c].dropna(), gold[c].dropna()
        p = ks_2samp(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        for name, s, df in (("train", a, train), ("gold", b, gold)):
            rows.append({"column": c, "split": name, "n": len(s),
                         "coverage_%": round(100 * len(s) / len(df), 1),
                         "mean": s.mean(), "median": s.median(), "std": s.std(),
                         "min": s.min(), "max": s.max(),
                         "KS_p (train vs gold)": p if name == "gold" else np.nan})
    stats = pd.DataFrame(rows).set_index(["column", "split"]).round(3)

    strata = pd.DataFrame({"full": full["stratum"].value_counts(),
                           "train": train["stratum"].value_counts(),
                           "gold": gold["stratum"].value_counts()}).fillna(0).astype(int)
    strata["gold_%"] = (100 * strata["gold"] / len(gold)).round(1)
    strata["full_%"] = (100 * strata["full"] / len(full)).round(1)

    proc = pd.DataFrame({"train_%": train["processing_method"].map(normalize_processing)
                         .value_counts(normalize=True) * 100,
                         "gold_%": gold["processing_method"].map(normalize_processing)
                         .value_counts(normalize=True) * 100}).fillna(0).round(1) \
        .sort_values("train_%", ascending=False)

    yrs = pd.DataFrame({"train": train["year"].describe(), "gold": gold["year"].describe()}).round(1)
    return stats, strata, proc, yrs


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ndfeb_database.csv")
    ap.add_argument("--json", default="filtered_ndfeb.json")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.db)
    df.insert(0, "row_id", np.arange(len(df)))        # stable id back to the master table
    df["stratum"] = df.apply(property_stratum, axis=1)
    df["dup_group"] = leakage_groups(df)
    group_size = df.groupby("dup_group")["row_id"].transform("size")

    multi = df[group_size > 1]
    if len(multi):
        print(f"Near-duplicate groups found ({len(multi)} rows) - forced into TRAIN:")
        for _, r in multi.iterrows():
            print(f"   row {r.row_id}: {r.title[:90]}  [{r.doi}]")

    candidates = df[group_size == 1]
    sizes = candidates["stratum"].value_counts()
    quotas = allocate_quotas(sizes, N_GOLD, MIN_PER_STRATUM)

    rng = np.random.RandomState(RANDOM_STATE)
    gold_ids = []
    for stratum in sorted(quotas.index):              # sorted -> order-independent reproducibility
        pool = candidates[candidates["stratum"] == stratum].sort_values("row_id")
        gold_ids += pool.sample(n=int(quotas[stratum]), random_state=rng)["row_id"].tolist()

    gold = df[df["row_id"].isin(gold_ids)].sort_values("row_id")
    train = df[~df["row_id"].isin(gold_ids)].sort_values("row_id")
    assert len(gold) == N_GOLD and len(train) == len(df) - N_GOLD
    assert set(gold.row_id).isdisjoint(train.row_id)

    keep = ["row_id"] + [c for c in pd.read_csv(args.db, nrows=0).columns] + ["stratum"]
    train[keep].to_csv(out / f"train_{len(train)}.csv", index=False)
    gold[keep].to_csv(out / f"gold_test_{len(gold)}.csv", index=False)

    # ---- review file with abstracts
    gold_qc = add_qc_columns(gold[keep])
    if Path(args.json).exists():
        review = attach_abstracts(gold_qc, args.json)
        n_un = (review["abstract_match"] == "unmatched").sum()
        print(f"\nAbstract matching: {review['abstract_match'].value_counts().to_dict()}")
        if n_un:
            print(f"WARNING: {n_un} gold titles not found in {args.json} - fill these abstracts by hand.")
    else:
        print(f"\nWARNING: {args.json} not found - review file written without abstracts.")
        review = gold_qc.assign(abstract_match="json not found", json_title="", abstract="")
    for p in PROPS + ["annealing_temp_C"]:
        review[f"{p}_verified"] = ""                  # fill during manual review
    review["is_experimental_ndfeb"] = ""              # y / n
    review["reviewer_notes"] = ""
    review.to_csv(out / f"gold_test_{len(gold)}_for_review.csv", index=False, encoding="utf-8-sig")

    # ---- checks & stats
    ok, leak = leakage_report(train, gold)
    stats, strata, proc, yrs = side_by_side(train, gold, df)
    pd.set_option("display.width", 160, "display.max_columns", 20)
    report = "\n\n".join([
        f"SPLIT  random_state={RANDOM_STATE}  train={len(train)}  gold={len(gold)}",
        "== Leakage ==\n" + leak,
        "== Property strata (gold quota floor = %d) ==\n%s" % (MIN_PER_STRATUM, strata.to_string()),
        "== Numeric columns, side by side (KS p > 0.05 -> no evidence the distributions differ) ==\n"
        + stats.to_string(),
        "== Normalised processing method (%) ==\n" + proc.to_string(),
        "== Publication year ==\n" + yrs.to_string(),
        "== Gold rows with QC flags (check these first in review) ==\n" + "\n".join(
            f"row {r.row_id}: {r.qc_flags}" for r in gold_qc.itertuples() if r.qc_flag_count),
    ])
    print("\n" + report)
    (out / "split_report.txt").write_text(report, encoding="utf-8")
    if not ok:
        sys.exit("Leakage detected - see report.")


if __name__ == "__main__":
    main()
