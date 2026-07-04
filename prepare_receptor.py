"""
prepare_receptor.py
====================
Generalised version of prepare_a1_receptor.py: prepare a rigid AutoDock Vina
receptor (PDBQT) + docking box for ANY receptor, driven by a small table.  Used
here to prepare the A2A and A3 receptors for docking_selectivity.py, the same way
the A1 receptor (5UEN) was prepared.

For each receptor it:
  1. reads a local mmCIF/PDB (or downloads by PDB id),
  2. centres the docking box on the chosen co-crystallised orthosteric ligand,
  3. keeps ONE receptor chain and only its amino acids (drops ligand, waters,
     ions, detergents, and - for cryo-EM complexes - the G-protein/nanobody
     chains, since only the receptor chain is kept),
  4. adds hydrogens / protonates at pH 7.4 (PDBFixer),
  5. writes a rigid PDBQT (OpenBabel),
  6. prints the RECEPTORS entry to paste into docking_selectivity.py.

Dependencies:
    pip install biopython pdbfixer openmm openbabel-wheel
"""

import os
import sys
import urllib.request

import numpy as np
from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select


# ---------------------------------------------------------------------------
# Receptor table: one row per receptor to prepare.
#   name          : label used in docking_selectivity.RECEPTORS
#   inputs        : local file(s) to try (mmCIF/PDB), in order
#   pdb_id        : fallback to download if no local file is present
#   chain         : the receptor chain to keep
#   ligand        : orthosteric ligand resname to centre the box on (None=auto)
#   keep_range    : (lo, hi) residue-number window to keep, or None for all
#   out           : output PDBQT filename
# ---------------------------------------------------------------------------
RECEPTORS = [
    {"name": "A2A", "inputs": ("2ydv_updated.cif", "2YDV.cif", "2YDV.pdb"),
     "pdb_id": "2YDV", "chain": "A", "ligand": "NEC", "keep_range": None,
     "out": "receptor_A2A.pdbqt"},      # 2YDV: A2A + agonist NECA (NEC)
    {"name": "A3",  "inputs": ("9EBH.cif", "9EBH.pdb"),
     "pdb_id": "9EBH", "chain": "R", "ligand": "ADN", "keep_range": None,
     "out": "receptor_A3.pdbqt"},        # 9EBH: A3 + adenosine (ADN); chain R is
                                         # the receptor, A/B/E/G are the G protein
]

BOX_PADDING  = 10.0     # Angstrom added around the ligand extent
BOX_MIN_SIDE = 20.0     # don't let any box side fall below this
PH           = 7.4

# residues that are NOT the drug: solvent, ions, lipids/detergents, sugars, cryo
NON_LIGAND_HET = {
    "HOH", "WAT", "DOD", "NA", "CL", "K", "MG", "CA", "ZN", "SO4", "PO4", "ACT",
    "EDO", "GOL", "PEG", "PG4", "1PE", "P6G", "OLA", "OLC", "OLB", "PLM", "STE",
    "CLR", "Y01", "HEM", "NAG", "BMA", "MAN", "FUC", "MES", "TRS", "BOG",
    "SOG", "OCT", "LDA", "LMT", "DMU",          # detergents (2YDV has SOG)
}


def load_structure(spec):
    local = next((p for p in spec["inputs"] if os.path.exists(p)), None)
    if local is None:
        raw = f"{spec['pdb_id']}.pdb"
        url = f"https://files.rcsb.org/download/{spec['pdb_id']}.pdb"
        print(f"[1] {spec['name']}: no local file; downloading {url}")
        urllib.request.urlretrieve(url, raw)
        local = raw
    parser = MMCIFParser(QUIET=True) if local.lower().endswith(".cif") \
        else PDBParser(QUIET=True)
    print(f"[1] {spec['name']}: reading {local}")
    return parser.get_structure(spec["name"], local)


def find_box(structure, spec):
    model = structure[0]
    chain = model[spec["chain"]]
    hets = []
    for res in chain:
        if res.id[0].strip() == "":
            continue
        rn = res.resname.strip()
        if rn in NON_LIGAND_HET:
            continue
        hets.append((rn, res, len(list(res.get_atoms()))))
    if not hets:
        raise RuntimeError(f"{spec['name']}: no candidate ligand in chain {spec['chain']}")
    if spec["ligand"]:
        chosen = [h for h in hets if h[0] == spec["ligand"]]
        if not chosen:
            raise RuntimeError(f"{spec['name']}: ligand {spec['ligand']} not found "
                               f"(candidates: {[h[0] for h in hets]})")
        rn, res, _ = chosen[0]
    else:
        rn, res, _ = max(hets, key=lambda h: h[2])
    coords = np.array([a.coord for a in res.get_atoms()])
    center = coords.mean(axis=0)
    size = np.maximum(coords.max(axis=0) - coords.min(axis=0) + 2 * BOX_PADDING,
                      BOX_MIN_SIDE)
    print(f"[2] {spec['name']}: box on {rn} -> center {center.round(3)}, size {size.round(1)}")
    return rn, center, size


class ReceptorSelect(Select):
    def __init__(self, spec):
        self.spec = spec

    def accept_chain(self, chain):
        return chain.id == self.spec["chain"]

    def accept_residue(self, residue):
        if residue.id[0].strip() != "":
            return False
        if self.spec["keep_range"] is not None:
            lo, hi = self.spec["keep_range"]
            if not (lo <= residue.id[1] <= hi):
                return False
        return True

    def accept_atom(self, atom):
        return atom.element != "H"


def clean_chain(structure, spec, out_pdb):
    io = PDBIO()
    io.set_structure(structure)
    io.save(out_pdb, ReceptorSelect(spec))
    print(f"[3] {spec['name']}: wrote cleaned chain {spec['chain']} -> {out_pdb}")


def protonate(in_pdb, out_pdb, name):
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile
    fixer = PDBFixer(filename=in_pdb)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(PH)
    with open(out_pdb, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh)
    print(f"[4] {name}: protonated at pH {PH} -> {out_pdb}")


def to_pdbqt(in_pdb, out_pdbqt, name):
    from openbabel import pybel
    mol = next(pybel.readfile("pdb", in_pdb))
    mol.write("pdbqt", out_pdbqt, overwrite=True, opt={"r": True})
    print(f"[5] {name}: wrote rigid receptor -> {out_pdbqt}")


def prepare(spec):
    structure = load_structure(spec)
    lig, center, size = find_box(structure, spec)
    clean_pdb = f"_clean_{spec['name']}.pdb"
    prot_pdb = f"_H_{spec['name']}.pdb"
    clean_chain(structure, spec, clean_pdb)
    protonate(clean_pdb, prot_pdb, spec["name"])
    to_pdbqt(prot_pdb, spec["out"], spec["name"])
    cx, cy, cz = (round(float(v), 3) for v in center)
    sx, sy, sz = (round(float(v), 1) for v in size)
    return dict(name=spec["name"], pdbqt=spec["out"],
                center=(cx, cy, cz), size=(sx, sy, sz), ligand=lig)


def main():
    results = [prepare(s) for s in RECEPTORS]
    print("\n" + "=" * 70)
    print("DONE.  RECEPTORS entries for docking_selectivity.py:\n")
    for r in results:
        print(f'    {{"name": "{r["name"]}", "pdbqt": "{r["pdbqt"]}",')
        print(f'     "center": {r["center"]}, "size": {r["size"]}}},'
              f'   # box on {r["ligand"]}')
    print("\nValidate each by re-docking its native ligand (RMSD < ~2 A).")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
