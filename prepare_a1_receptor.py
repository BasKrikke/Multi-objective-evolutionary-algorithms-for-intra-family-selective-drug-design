"""
prepare_a1_receptor.py
======================
Build a rigid AutoDock Vina receptor (PDBQT) for the human A1 adenosine receptor
from PDB 5UEN, and report the docking-box centre/size, ready to paste into
binding_filter.py.

>>> RUN THIS ON A MACHINE WITH INTERNET <<<
(The optimiser sandbox cannot reach the RCSB PDB, so this step is done locally.)

What 5UEN is
------------
Crystal structure of the human A1AR fused to apocytochrome b562RIL ("bRIL"),
bound to the covalent antagonist DU172 (covalently linked to Tyr271 7.36),
crystallised as a dimer (chains A and B).  The receptor sequence is split
(UniProt P30542 residues 2-211 and 228-311) because the bRIL fusion is inserted
into intracellular loop 3.

What this script does, step by step
-----------------------------------
1.  Download 5UEN.pdb from RCSB.
2.  Locate the bound ligand (DU172) and record its centroid + extent  -> this
    defines the docking box (the orthosteric pocket).
3.  Keep ONE receptor chain (default A) and only its amino-acid residues;
    drop the ligand, waters, ions, lipids, sugars and cryoprotectants.
    The bRIL fusion sits on the intracellular side, far from the orthosteric
    pocket, so the small search box already excludes it; removing it is
    optional and controlled by KEEP_RESSEQ_RANGE.
4.  Add hydrogens and set protonation for pH 7.4 (PDBFixer); also fills in any
    missing heavy atoms/side chains.
5.  Write receptor.pdbqt (rigid receptor, Gasteiger charges, AutoDock atom
    types) via OpenBabel.
6.  Print the exact RECEPTOR_PDBQT / BOX_CENTER / BOX_SIZE values for
    binding_filter.py, and remind you to validate by re-docking DU172.

Dependencies
------------
    pip install biopython pdbfixer openmm openbabel-wheel
(conda-forge works too: conda install -c conda-forge biopython pdbfixer openmm openbabel)

A note on rigour
----------------
OpenBabel's PDBQT export is the easy, dependency-light route and is fine for a
binder/non-binder gate.  For publication-grade docking, prepare the receptor
with the ADFR suite's `prepare_receptor` (or Meeko's `mk_prepare_receptor`)
instead of OpenBabel at step 5 - the upstream steps are identical.
"""

import os
import sys
import urllib.request

import numpy as np
from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PDB_ID          = "5UEN"
RECEPTOR_CHAIN  = "A"                 # which chain to keep (5UEN is an A/B dimer)
LIGAND_RESNAME  = None                # None = auto-detect; or force e.g. "DU1"
KEEP_RESSEQ_RANGE = (1, 320)          # 5UEN: A1AR is residues 4-316; this drops
                                      # the bRIL fusion (residues 1001-1106).
                                      # Set to None to keep the whole chain.
BOX_PADDING     = 10.0                # Angstrom added around the ligand extent
BOX_MIN_SIDE    = 20.0                # don't let any box side fall below this
PH              = 7.4

RAW_PDB         = f"{PDB_ID}.pdb"
# If a local structure is already on disk it is used directly (no download).
# A downloaded/uploaded mmCIF (5UEN.cif) or PDB (5UEN.pdb) both work.
LOCAL_INPUTS    = (f"{PDB_ID}.cif", f"{PDB_ID}.pdb", RAW_PDB)
CLEAN_PDB       = "receptor_clean.pdb"
PROTONATED_PDB  = "receptor_H.pdb"
OUT_PDBQT       = "receptor.pdbqt"

# residues that are NOT the drug: solvent, ions, lipids, sugars, cryoprotectants
NON_LIGAND_HET = {
    "HOH", "WAT", "DOD",
    "NA", "CL", "K", "MG", "CA", "ZN", "SO4", "PO4", "ACT", "EDO", "GOL",
    "PEG", "PG4", "1PE", "P6G", "OLA", "OLC", "OLB", "PLM", "STE", "CLR",
    "Y01", "HEM", "NAG", "BMA", "MAN", "FUC", "MES", "TRS", "BOG",
}


# ---------------------------------------------------------------------------
# Step 1 - obtain the structure (prefer a local CIF/PDB, else download)
# ---------------------------------------------------------------------------
def load_structure():
    """Return a Bio.PDB Structure, from a local .cif/.pdb if present, else by
    downloading the PDB.  mmCIF and PDB are both supported."""
    local = next((p for p in LOCAL_INPUTS if os.path.exists(p)), None)
    if local is None:
        url = f"https://files.rcsb.org/download/{PDB_ID}.pdb"
        print(f"[1] no local structure found; downloading {url}")
        urllib.request.urlretrieve(url, RAW_PDB)
        local = RAW_PDB

    if local.lower().endswith(".cif"):
        print(f"[1] reading local mmCIF: {local}")
        parser = MMCIFParser(QUIET=True)
    else:
        print(f"[1] reading local PDB: {local}")
        parser = PDBParser(QUIET=True)
    return parser.get_structure(PDB_ID, local)


# ---------------------------------------------------------------------------
# Step 2 - find the ligand and define the box
# ---------------------------------------------------------------------------
def find_ligand_and_box(structure):
    """Return (resname, box_center, box_size) for the bound drug-like ligand."""
    model = structure[0]
    hets = []                          # (resname, residue, n_atoms)
    for chain in model:
        if chain.id != RECEPTOR_CHAIN:           # box must match the kept chain
            continue
        for res in chain:
            if res.id[0].strip() == "":          # standard residue (protein)
                continue
            if res.resname.strip() in NON_LIGAND_HET:
                continue
            hets.append((res.resname.strip(), res, len(list(res.get_atoms()))))

    if not hets:
        raise RuntimeError("no candidate ligand found - set LIGAND_RESNAME by hand.")

    print("[2] candidate HET groups (resname, #atoms):",
          [(n, c) for n, _, c in hets])

    if LIGAND_RESNAME is not None:
        chosen = [h for h in hets if h[0] == LIGAND_RESNAME]
        if not chosen:
            raise RuntimeError(f"LIGAND_RESNAME={LIGAND_RESNAME} not found.")
        resname, res, _ = chosen[0]
    else:
        resname, res, _ = max(hets, key=lambda h: h[2])   # biggest = the drug
        print(f"[2] auto-selected ligand: {resname} "
              f"(override with LIGAND_RESNAME if wrong; for 5UEN this is DU172)")

    coords = np.array([a.coord for a in res.get_atoms()])
    center = coords.mean(axis=0)
    extent = coords.max(axis=0) - coords.min(axis=0)
    size = np.maximum(extent + 2 * BOX_PADDING, BOX_MIN_SIDE)
    return resname, center, size


# ---------------------------------------------------------------------------
# Step 3 - keep one clean receptor chain
# ---------------------------------------------------------------------------
class ReceptorSelect(Select):
    def accept_chain(self, chain):
        return chain.id == RECEPTOR_CHAIN

    def accept_residue(self, residue):
        if residue.id[0].strip() != "":          # drop all HETATM (ligand/water/ion)
            return False
        if KEEP_RESSEQ_RANGE is not None:
            lo, hi = KEEP_RESSEQ_RANGE
            if not (lo <= residue.id[1] <= hi):
                return False
        return True

    def accept_atom(self, atom):
        return atom.element != "H"               # let PDBFixer add fresh hydrogens


def write_clean_chain(structure):
    io = PDBIO()
    io.set_structure(structure)
    io.save(CLEAN_PDB, ReceptorSelect())
    print(f"[3] wrote cleaned chain {RECEPTOR_CHAIN} -> {CLEAN_PDB}")


# ---------------------------------------------------------------------------
# Step 4 - add hydrogens / protonate at pH 7.4
# ---------------------------------------------------------------------------
def protonate():
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile

    print(f"[4] protonating at pH {PH} with PDBFixer")
    fixer = PDBFixer(filename=CLEAN_PDB)
    fixer.findMissingResidues()
    fixer.missingResidues = {}            # don't model long missing loops de novo
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(PH)
    with open(PROTONATED_PDB, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh)
    print(f"[4] wrote protonated receptor -> {PROTONATED_PDB}")


# ---------------------------------------------------------------------------
# Step 5 - convert to a rigid PDBQT
# ---------------------------------------------------------------------------
def to_pdbqt():
    from openbabel import pybel
    print("[5] converting to PDBQT (rigid receptor) with OpenBabel")
    mol = next(pybel.readfile("pdb", PROTONATED_PDB))
    # 'r' => rigid receptor (no torsion tree); keeps existing hydrogens
    mol.write("pdbqt", OUT_PDBQT, overwrite=True, opt={"r": True})
    print(f"[5] wrote {OUT_PDBQT}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    structure = load_structure()
    ligname, center, size = find_ligand_and_box(structure)
    write_clean_chain(structure)
    protonate()
    to_pdbqt()

    cx, cy, cz = (round(float(v), 3) for v in center)
    sx, sy, sz = (round(float(v), 1) for v in size)
    print("\n" + "=" * 70)
    print("DONE.  Paste these into binding_filter.py:\n")
    print(f'    RECEPTOR_PDBQT = "{os.path.abspath(OUT_PDBQT)}"')
    print(f"    BOX_CENTER     = ({cx}, {cy}, {cz})   # centroid of {ligname}")
    print(f"    BOX_SIZE       = ({sx}, {sy}, {sz})")
    print("\nValidate before trusting scores: re-dock the native ligand and")
    print("confirm you recover its crystal pose (heavy-atom RMSD < ~2 A).")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
