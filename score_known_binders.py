#!/usr/bin/env python3
"""
score_known_binders.py  --  score the known A1/A2A binders (the selectivity
model's TRAINING set: Burggraaf et al. Additional file 1) with the SAME two
objectives the optimiser uses, so their (selectivity, quality) values can be
overlaid on your Pareto fronts for comparison.

It imports molecule_moea and calls selectivity_score() and quality_score()
directly -- the very functions in _compute_scores() -- so the scoring is
identical to a real run (it respects Config.selectivity_mode, default "model").

Output: a CSV with one row per molecule:
    smiles, selectivity, quality, acceptable[, measured_pA1, measured_pA2A,
    measured_window]

Run it next to molecule_moea.py (with your trained selectivity_window_model.json
present so the model loads instead of retraining):

    python score_known_binders.py
"""
import os
import sys
import csv

import pandas as pd
from rdkit import Chem
from rdkit import rdBase

import molecule_moea as m
import selectivity_model as sm     # for the exact data path + column names

# ============================ EDIT HERE ============================
# Where the known-binders table lives.  Defaults try the code's expected name
# first, then the paper's original filename.
INPUT_CANDIDATES = [
    sm.DATA_PATH,                          # "additional_file_1.tsv"
    "13321_2020_438_MOESM1_ESM.tsv",       # paper's original Additional file 1
]
OUTPUT_PATH      = "known_binders_scored.csv"
MAX_MOLECULES    = None        # None = score all; set an int to subset (random sample)
SAMPLE_SEED      = 0
APPLY_BINDING_FILTER = False    # True also docks each molecule (slow; needs vina +
                                # receptor) and applies the non-binder penalty, exactly
                                # like a run with Config.use_binding_filter=True
# ==================================================================


def _find_input():
    for p in INPUT_CANDIDATES:
        if p and os.path.exists(p):
            return p
    sys.exit("ERROR: none of these input files were found: "
             + ", ".join(str(p) for p in INPUT_CANDIDATES)
             + "\nPut the known-binders TSV next to this script (a SMILES column "
               f"named '{sm.SMILES_COL}'), or edit INPUT_CANDIDATES.")


def main():
    src = _find_input()
    sep = "\t" if src.endswith(".tsv") else ","
    df = pd.read_csv(src, sep=sep)
    if sm.SMILES_COL not in df.columns:
        sys.exit(f"ERROR: '{sm.SMILES_COL}' column not in {src}. "
                 f"Columns present: {list(df.columns)}")

    df = df.dropna(subset=[sm.SMILES_COL]).drop_duplicates(subset=[sm.SMILES_COL])
    have_measured = sm.A1_COL in df.columns and sm.A2A_COL in df.columns
    total = len(df)

    if MAX_MOLECULES is not None and total > MAX_MOLECULES:
        df = df.sample(n=MAX_MOLECULES, random_state=SAMPLE_SEED).reset_index(drop=True)
        print(f"Subsetting: {MAX_MOLECULES} of {total} molecules (random, "
              f"seed={SAMPLE_SEED}).")
    else:
        print(f"Scoring all {total} molecules from {src}.")

    if APPLY_BINDING_FILTER:
        m.Config.use_binding_filter = True
        m.binding_filter.self_check()
    print(f"selectivity_mode = {m.Config.selectivity_mode} | "
          f"binding_filter = {APPLY_BINDING_FILTER}\n")

    rows = []
    n = len(df)
    for i, rec in df.iterrows():
        smi = rec[sm.SMILES_COL]
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            sel, qual, acc = -10.0, 0.0, False
        else:
            sel = m.selectivity_score(smi)
            qual = m.quality_score(smi)
            acc = m.is_acceptable_mol(smi)
            if APPLY_BINDING_FILTER and not m.binding_filter.passes_binding_filter(smi):
                sel, qual = m.NON_BINDER_PENALTY     # (0, 0.0)
        row = {"smiles": smi, "selectivity": sel, "quality": qual,
               "acceptable": acc}
        if have_measured:
            a1, a2a = rec[sm.A1_COL], rec[sm.A2A_COL]
            row["measured_pA1"] = a1
            row["measured_pA2A"] = a2a
            try:
                row["measured_window"] = float(a1) - float(a2a)
            except (TypeError, ValueError):
                row["measured_window"] = ""
        rows.append(row)
        if (len(rows)) % 200 == 0:
            print(f"  scored {len(rows)}/{n} ...", flush=True)

    fields = ["smiles", "selectivity", "quality", "acceptable"]
    if have_measured:
        fields += ["measured_pA1", "measured_pA2A", "measured_window"]
    with open(OUTPUT_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # quick summary
    sels = [r["selectivity"] for r in rows if r["acceptable"]]
    quals = [r["quality"] for r in rows if r["acceptable"]]
    print(f"\nWrote {len(rows)} rows -> {OUTPUT_PATH}")
    print(f"  acceptable (passed structural filters): {sum(r['acceptable'] for r in rows)}")
    if sels:
        print(f"  predicted selectivity: min {min(sels):.2f}  "
              f"median {sorted(sels)[len(sels)//2]:.2f}  max {max(sels):.2f}")
        print(f"  quality:               min {min(quals):.2f}  "
              f"median {sorted(quals)[len(quals)//2]:.2f}  max {max(quals):.2f}")


if __name__ == "__main__":
    main()
