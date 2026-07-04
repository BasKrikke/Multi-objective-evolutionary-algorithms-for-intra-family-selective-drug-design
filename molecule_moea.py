"""
Multi-objective molecular optimisation with NSGA-II.

Goal
----
Evolve molecules that are SELECTIVE for one receptor in a family over the
others (e.g. A1 over A2) while also being reasonable drug candidates.

    objective 1 : selectivity  (predicted by an external evaluator)  -> maximise
    objective 2 : quality      (QED x synth-accessibility x alerts) -> maximise

How it works
------------
* Molecules are stored as SELFIES strings.  SELFIES guarantees that every
  string decodes to a syntactically valid molecule, so mutation/crossover can
  never produce something un-parseable.  SELFIES alone is NOT enough, though:
  it will happily build huge or chemically silly molecules, so every candidate
  is passed through `is_acceptable_mol()` which rejects metals, exotic
  elements, oversized molecules, etc.
* A seed molecule (butane) is mutated to build the starting population.
* NSGA-II comes from the `pymoo` library (a standard, well maintained MOEA
  library).  We provide custom Sampling / Crossover / Mutation operators that
  act on SELFIES strings; everything else (non-dominated sort, crowding
  distance, selection) is pymoo's tested implementation.
* The optimiser runs with a manual ask/tell loop so we can (a) count real
  objective-function calls, (b) print the current Pareto front every X calls,
  and (c) stop on either a fixed budget OR a fixed target.

Swapping in another MOEA
------------------------
The problem and the three operators are algorithm-agnostic.  To use a
different multi-objective EA just change `make_algorithm()` to return e.g.
pymoo's SMSEMOA, AGEMOEA or MOEAD - the rest of the code is unchanged.
"""

import random
import time
import json
import collections
import numpy as np

import selfies as sf
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import QED, Descriptors, FilterCatalog, rdMolDescriptors, rdFingerprintGenerator

# the synthetic-accessibility scorer ships in RDKit's Contrib dir (not the main
# API), so we add it to the path before importing it
import os, sys
from rdkit.Chem import RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer            # Ertl & Schuffenhauer synthetic-accessibility score

from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.termination import NoTermination
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.util.ref_dirs import get_reference_directions

import matplotlib
matplotlib.use("Agg")          # so it works without a display
import matplotlib.pyplot as plt

import selectivity_model        # objective 1 (default): the selectivity-window model
import docking_selectivity      # objective 1 (alternative): Vina docking on both receptors
import binding_filter           # optional AutoDock Vina binding gate (toggle in Config)
import representation           # pluggable representation / operator backends

RDLogger.DisableLog("rdApp.*")  # silence RDKit parsing chatter


# ===========================================================================
# 1. CONFIGURATION  (all the knobs live here)
# ===========================================================================
class Config:
    # The starting molecule(s).  Either a single SMILES string (the original
    # behaviour) OR a list/tuple of SMILES to seed from a SET of molecules.  Any
    # number of seeds is accepted (assumed < pop_size); the rest of the starting
    # population is grown from them.
    seed_smiles   = "CCCCC"

    # If True, SKIP all evolution: just evaluate the seed set (Config.seed_smiles)
    # exactly as given and output its Pareto front - no mutation, no crossover, no
    # generations.  An easy on/off switch for "score this set and show the front".
    evaluate_only = False

    # When seeding from a set, how many extra local variants to grow around EACH
    # provided molecule (via the backend's own mutation), on top of the exact
    # seeds and the normal seed pool.
    seed_neighbours_per_seed = 10

    pop_size      = 100          # population size
    print_every   = 1000000      # X: print the Pareto front every X obj-fn calls

    # ---- stopping rule: pick ONE ----
    stop_mode     = "budget"    # "budget" or "target"
    budget        = 10000        # max number of (real) objective-function calls
    # a target is reached when SOME molecule meets BOTH thresholds at once.
    # selectivity is now a selectivity-WINDOW value; the paper calls a compound
    # A1AR-selective at window >= +2 (>=100-fold), so that is a natural target.
    target        = {"selectivity": 2.0, "quality": 0.50}

    # Upper bound on the evaluation cache (distinct molecules remembered).  None =
    # unbounded (default; keeps the full archive).  Set an int (e.g. 50000) for
    # very long runs to cap memory: the least-recently-used molecules are evicted.
    # Eviction never loses the Pareto front (kept separately) and never changes
    # budget accounting (a repeat still counts as a call); an evicted molecule is
    # simply recomputed if it ever recurs.  Keep it well above pop_size + seed_pool_size.
    max_cache_size = None

    # ---- objective 1 = selectivity scoring method ----
    #   "model"   - the QSAR selectivity-window model (selectivity_model.py); the
    #               original, fast, default route.
    #   "docking" - dock the molecule into BOTH receptors with Vina and derive
    #               selectivity from the binding-energy difference
    #               (docking_selectivity.py).  Slow (k dockings/molecule) and needs
    #               a prepared PDBQT per receptor; same scale/sign as the model.
    selectivity_mode = "model"

    # ---- objective 2 = combined medicinal-QUALITY score (0..1) ----
    # quality = QED**w_qed * SA_norm**w_sa            (weighted geometric mean
    #                                                  of drug-likeness & synth.)
    #           * brenk_penalty**(n_brenk_alerts)     (gentle reactive-group pen.)
    #           * esol_factor                         (aqueous-solubility band)
    #           * fsp3_factor                         (3D-character band)
    # QED & SA are the core (they can legitimately be low, so they carry the
    # exponents).  ESOL and Fsp3 are bounded developability adjustments layered
    # on top - they nudge rather than dominate, and (crucially) never drive the
    # whole score to 0, so a perfectly flat aromatic drug is not annihilated.
    quality_w_qed = 0.6         # weight on QED        (w_qed + w_sa should = 1)
    quality_w_sa  = 0.4         # weight on synthesizability
    brenk_penalty = 0.9         # multiplier applied once per Brenk alert hit

    # ESOL (Delaney) estimated log-solubility -> a band factor in
    # [esol_min_factor, 1].  Soluble (logS >= esol_hi) keeps the full score;
    # poorly soluble (logS <= esol_lo) is scaled down to esol_min_factor.
    esol_hi         = -2.0      # logS at/above which solubility is "fine"
    esol_lo         = -6.0      # logS at/below which solubility is "poor"
    esol_min_factor = 0.6       # worst-case solubility retains 60% of the score

    # Fraction sp3 (Csp3 / C) -> a MILD bonus band in [fsp3_min_factor, 1].
    # Flat/fully-aromatic molecules keep fsp3_min_factor; sp3-rich get up to 1.
    fsp3_min_factor = 0.9       # flattest molecule retains 90% (<=10% nudge)

    # ---- chemistry filters (these keep mutations sensible) ----
    allowed_atoms = {"C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
    max_mol_wt    = 600.0       # Daltons
    max_heavy     = 50          # heavy-atom count
    min_heavy     = 2

    # ring-size window: reject rings smaller/larger than this (drug-like rings
    # are 5-7).  Set ring_min_size = 3 if you want to allow cyclopropyl/oxetane.
    # NB the fused 5+6 purine system (the adenosine pharmacophore) still passes.
    ring_min_size = 5           # rejects 3- and 4-membered (strained) rings
    ring_max_size = 8           # rejects 8+-membered (macrocyclic, floppy) rings

    random_seed   = 27

    # ---- starting-population construction ----
    # The initial seeds often produce molecules that fail a filter or (with the
    # binding gate on) don't bind, leaving a population that is mostly zeros.  So
    # instead of building exactly `pop_size` individuals, we generate a much
    # LARGER candidate pool, score it, and then choose the initial population to
    # PREFER molecules that bind (nonzero score) while staying chemically diverse.
    seed_pool_size     = 500   # candidate seeds generated & screened (use > pop_size)
    seed_mutations_min = 1       # mutations applied to the seed per candidate (min)
    seed_mutations_max = 8       # ... and max (wider than the in-run 1-5, to build up)
    # Seeding uses DIFFERENT operator frequencies than the in-run mutation: it
    # builds molecules UP (more inserts/fragments) with FEW deletes/splits, since
    # the goal is to grow the tiny seed into binding-capable scaffolds, not trim.
    # weights order = [replace, insert, delete, fragment, split]
    op_weights      = (0.32, 0.22, 0.18, 0.18, 0.10)   # normal in-run mutation
    seed_op_weights = (0.22, 0.34, 0.04, 0.36, 0.04)   # seeding: build up, few deletes
    # Whether the (potentially large) seeding screen consumes the objective-call
    # budget.  False (default) = seeding is preprocessing: it does not eat the
    # budget and is identical across algorithms, so comparisons start from an
    # equivalent population and `budget` measures the search itself.  True = every
    # screened molecule counts like any other objective call.
    seed_counts_toward_budget = False
    # Fraction of the population that should be binders before we start filling
    # with non-binders.  We always take as many diverse binders as exist up to
    # pop_size; this only matters when binders are scarce (then the remaining
    # slots are filled with the most diverse non-binders so the EA still starts
    # from a full, varied population rather than a handful of points).
    seed_min_binder_fraction = 1.0

    # ---- which multi-objective EA to run (easily swappable) ----
    #   "nsga2"    - NSGA-II            (Pareto-rank + crowding distance)
    #   "sms_emoa" - SMS-EMOA           (hypervolume-based steady-state selection)
    #   "moead"    - MOEA/D             (decomposition into scalar subproblems)
    # All three are pymoo implementations driven by the SAME custom operators,
    # so switching is a single string here.  Aliases like "sms-emoa" / "moea/d"
    # are also accepted.
    algorithm     = "sms_emoa"

    # MOEA/D-only settings (ignored by NSGA-II / SMS-EMOA).  MOEA/D's population
    # size equals the number of reference directions, so we derive that from
    # pop_size (das-dennis with n_partitions = pop_size-1 gives pop_size points
    # for 2 objectives).
    moead_n_neighbors          = 15      # size of each subproblem's neighbourhood
    moead_prob_neighbor_mating = 0.9     # prob. of mating within the neighbourhood

    # ---- molecule REPRESENTATION / genetic-operator backend ----
    # How molecules are encoded and mutated.  Switching is a single line here;
    # the NSGA-II loop, objectives and filters are unchanged either way.
    #   "selfies" (default) - genotype is a SELFIES string, mutated by token
    #       edits + fragment splices + the split move.  Runs out of the box.
    #   "mol_opt"           - genotype is a fixed-length LATENT VECTOR from a
    #       PRETRAINED mol_opt SMILES-VAE; mutation = a small Gaussian step in
    #       latent space, crossover = interpolation, decode = the VAE decoder.
    #       Needs a one-time mol_opt checkout + torch (see representation.py);
    #       set molopt_dir below.  No training on our part.
    #   "mol_opt_memetic"   - HYBRID: the VAE supplies a drug-like starting
    #       population and occasional global "jumps", but the per-step search is
    #       SELFIES local edits (which - unlike the collapsed VAE latent - are
    #       heritable and local, so selection can actually accumulate gains).
    representation = "moler"
    # ---- MoLeR backend (representation = "moler") ----------------------------
    # MoLeR is a modern, non-collapsed graph VAE (microsoft/molecule-generation),
    # used here instead of the collapsed mol_opt VAE.  Point this at the FOLDER
    # that contains your downloaded MoLeR .pkl checkpoint (the directory, not the
    # file).  Needs `pip install molecule-generation`.  ~ is expanded; you can
    # also set the MOLER_MODEL_DIR environment variable instead.
    moler_model_dir    = "~/moler_model"     # <-- set to YOUR checkpoint folder
    # The mol_opt VAE loader is self-contained (see molopt_vae.py) and only needs
    # the model checkpoint + vocab.  Leave these None to auto-discover them under
    # molopt_assets/ , molopt_vae/checkpoint/ , mol_opt/main/selfies_vae/ , ... or
    # set explicit paths.  molopt_dir is an extra place to search.
    molopt_dir         = None      # extra dir to search for the checkpoint/vocab
    molopt_model_path  = None      # explicit path to the .pt model (or auto)
    molopt_vocab_path  = None      # explicit path to the vocab    (or auto)
    molopt_temp        = 0.2       # decode softmax temperature (per-vector seeded)
    memetic_jump_prob  = 0.1       # (mol_opt_memetic) chance a mutation is a VAE jump

    # latent-backend step sizes (used by mol_opt AND moler; ignored for "selfies")
    latent_mutation_sigma = 0.5    # Gaussian std for a mutation step (prior-scale)
    latent_seed_sigma     = 1.0    # spread for seeding when not sampling the prior
    latent_max_tries      = 10     # retries to land on an acceptable decode

    # ---- optional AutoDock Vina binding filter (single on/off switch) ----
    # When True, EVERY evaluated molecule is docked into a prepared receptor and
    # anything that does not bind (best Vina score worse than the threshold set
    # in binding_filter.py) is penalised on both objectives, so the optimiser
    # discards it.  This is the structure-based half of the paper's non-binder
    # filter, and it fixes the "weird molecule" reward-hacking.
    # Needs Vina + Meeko installed and a prepared receptor PDBQT (see
    # binding_filter.py).  WARNING: docking costs ~seconds per molecule, so a
    # full budget run can take many hours.  Flip this to True to switch it on.
    use_binding_filter = False


# SELFIES tokens the mutation operator is allowed to use
ALPHABET = [
    "[C]", "[=C]", "[#C]",
    "[N]", "[=N]", "[#N]",
    "[O]", "[=O]",
    "[S]", "[=S]",
    "[F]", "[Cl]", "[Br]",
    "[Ring1]", "[Ring2]",
    "[Branch1]", "[Branch2]", "[=Branch1]",
]


# ===========================================================================
# 2. CHEMISTRY HELPERS
# ===========================================================================
def selfies_to_smiles(selfies_str):
    """Decode SELFIES -> canonical SMILES (or None if it somehow fails)."""
    try:
        smiles = sf.decoder(selfies_str)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


# nitro group -NO2 (charge-separated form), allowed as a specific exception to
# the neutral-only rule in is_acceptable_mol
_NITRO_SMARTS = Chem.MolFromSmarts("[N+](=O)[O-]")

# Unstable / reactive functional groups to reject outright.  Each is too
# hydrolytically or chemically labile to be a useful drug candidate, and the
# generator over-produces several of them.  Tested to flag the bad motifs while
# leaving stable look-alikes alone (aromatic ethers/furans, esters/carbamates,
# amidines & guanidines, stable acetals, N-oxides, oximes).
_UNSTABLE_GROUP_SMARTS = [
    # enol ether: non-aromatic C=C-O-C, the ether O not being an ester oxygen
    ("enol ether",       "[CX3;!a]=[CX3;!a][OX2][#6;!$([CX3]=[OX1])]"),
    # free enol: non-aromatic C=C-OH (tautomerises)
    ("enol",             "[CX3;!a]=[CX3;!a][OX2H1]"),
    # enamine: non-aromatic C=C-N (amine, not enamide/sulfonamide/conjugated)
    ("enamine",          "[CX3;!a]=[CX3;!a][NX3;!$([NX3][CX3]=[OX1]);"
                         "!$([NX3][CX3]=[SX1]);!$([NX3][SX4](=O)=O);!$([NX3]=*)]"),
    # cyclopentadiene: 5-membered carbocycle with two endocyclic C=C
    ("cyclopentadiene",  "[#6]1=[#6][#6]=[#6][#6]1"),
    # cyclic imine: endocyclic non-aromatic C=N that is not an amidine/imidate
    ("cyclic imine",     "[CX3;!a;!$([CX3](=[NX2])[#7,#8,#16])]=@[NX2;!a]"),
    # aminal: geminal N-C-N
    ("aminal",           "[NX3][CX4][NX3]"),
    # N,O-acetal / hemiaminal ether: geminal N-C-O
    ("N,O-acetal",       "[NX3][CX4][OX2]"),
    # hemiketal / hemiacetal / gem-diol: an -OH and another O on the same sp3 C
    ("hemiketal/gem-diol", "[OX2H1][CX4][OX2]"),
    # orthoester: three O on one sp3 carbon
    ("orthoester",       "[CX4]([OX2])([OX2])[OX2]"),
    # acid anhydride
    ("anhydride",        "[CX3](=[OX1])[OX2][CX3]=[OX1]"),
    # peroxide / hydroperoxide
    ("peroxide",         "[OX2][OX2]"),
    # acyl halide
    ("acyl halide",      "[CX3](=[OX1])[F,Cl,Br,I]"),
    # nitroso / N-nitroso (C-N=O or N-N=O); nitro is charged and handled above
    ("nitroso",          "[NX2]=[OX1]"),
]
_UNSTABLE_GROUP_PATTERNS = [(name, Chem.MolFromSmarts(sma))
                            for name, sma in _UNSTABLE_GROUP_SMARTS]


def is_acceptable_mol(smiles):
    """Filter that SELFIES validity does not give us for free.

    Rejects empty molecules, disallowed elements (incl. all metals),
    over-large molecules, etc.  Returns True if the molecule is acceptable.
    """
    if smiles is None or smiles == "":
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < Config.min_heavy or n_heavy > Config.max_heavy:
        return False

    # The nitro group -NO2 is drug-relevant but is written with formal charges
    # (RDKit canonicalises it as [N+](=O)[O-]).  We allow it as a specific
    # exception to the "everything must be neutral" rule below: collect the
    # atom indices of every nitro N+/O- so the charge check can skip them.
    nitro_atoms = set()
    for match in mol.GetSubstructMatches(_NITRO_SMARTS):
        nitro_atoms.update(match)

    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in Config.allowed_atoms:
            return False
        # keep things neutral / simple - EXCEPT the legitimate nitro group
        if atom.GetFormalCharge() != 0 and atom.GetIdx() not in nitro_atoms:
            return False
        # reject hypervalent sulfur (valence > 2) UNLESS it is a clean
        # sulfoxide/sulfone/sulfonamide, i.e. the extra valence is taken up by
        # double-bonded oxygens (S=O, O=S=O).  This kills the weird high-valence
        # S the generator over-produces while keeping drug-like sulfonyl groups.
        if atom.GetSymbol() == "S" and atom.GetTotalValence() > 2:
            n_double_o = sum(
                1 for b in atom.GetBonds()
                if b.GetBondTypeAsDouble() == 2.0
                and b.GetOtherAtom(atom).GetSymbol() == "O")
            sulfinyl = atom.GetTotalValence() == 4 and n_double_o >= 1   # S(=O)
            sulfonyl = atom.GetTotalValence() == 6 and n_double_o >= 2   # O=S=O
            if not (sulfinyl or sulfonyl):
                return False

    # ring-size window: drop strained small rings and floppy macrocycles
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if not (Config.ring_min_size <= len(ring) <= Config.ring_max_size):
            return False

    # reject cyclopropene and cyclobutene: an (endocyclic) double bond inside a
    # 3- or 4-membered ring.  These strained-ring alkenes are far too unstable to
    # be useful (this also catches their equally-unstable hetero-analogues such as
    # azirines/oxetes).  Saturated small rings - cyclopropane, cyclobutane,
    # oxetane, etc. - are NOT affected (no in-ring double bond), and an EXOCYCLIC
    # double bond such as methylenecyclopropane is left alone because that bond is
    # not part of the ring.  A ring's bond count equals its size, so len() of the
    # bond-ring gives the ring size.
    for bond_ring in ring_info.BondRings():
        if len(bond_ring) in (3, 4) and any(
                mol.GetBondWithIdx(bi).GetBondType() == Chem.BondType.DOUBLE
                for bi in bond_ring):
            return False

    # reject quinoid / exocyclic double bonds on aromatic carbons (the "C=c"
    # artifact SELFIES produces, e.g. ...CC=c1cc2c3...). A clean aromatic
    # carbon's ring bonds are aromatic, never an explicit C=C double bond; such
    # a bond means a quinone-methide-like, generally unphysical system.  (C=O
    # carbonyls on/near aromatics are fine and are NOT matched, since they
    # involve oxygen.)
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            if (a1.GetSymbol() == "C" and a2.GetSymbol() == "C"
                    and (a1.GetIsAromatic() or a2.GetIsAromatic())):
                return False

    # reject cumulated double bonds (allenes / cumulenes: =C=, e.g. C=C=C, the
    # chained-double-bond artifact the generator over-produces).  These are
    # essentially never used in drugs.  A carbon at the centre of a cumulene
    # carries TWO double bonds, so we reject any carbon with >=2 double bonds.
    # This is specific to the pathology: a normal carbonyl / acid / amide carbon
    # has exactly ONE double bond and is untouched, aromatic ring bonds are
    # aromatic (not "DOUBLE") so they don't count, and a sulfone's two S=O bonds
    # sit on sulfur (already handled above), not carbon.
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "C":
            n_double = sum(1 for b in atom.GetBonds()
                           if b.GetBondType() == Chem.BondType.DOUBLE)
            if n_double >= 2:
                return False

    # reject specific unstable / reactive functional groups (enol ethers, enols,
    # enamines, cyclopentadiene, cyclic imines, aminals / N,O-acetals, hemiketals /
    # gem-diols, orthoesters, anhydrides, peroxides, acyl halides, nitroso).  These
    # are too labile to be useful candidates; stable look-alikes (aromatic ethers,
    # esters, amidines, stable acetals, N-oxides, oximes) are deliberately spared.
    for _name, patt in _UNSTABLE_GROUP_PATTERNS:
        if patt is not None and mol.HasSubstructMatch(patt):
            return False

    if Descriptors.MolWt(mol) > Config.max_mol_wt:
        return False

    return True


def split_tokens(selfies_str):
    """Split a SELFIES string into its bracketed tokens, e.g.
    '[C][=N]' -> ['[C]', '[=N]']."""
    return list(sf.split_selfies(selfies_str))


def join_tokens(tokens):
    return "".join(tokens)


# Whole-group fragments that token-by-token edits almost never assemble on their
# own, yet are extremely common in drugs.  Each entry is (spec, placement, weight):
#   placement "anywhere"    - spec is a SELFIES token list, spliced in at a random
#                position; works for self-contained rings / chains (ring-closure
#                tokens reference only fragment atoms).
#   placement "substituent" - spec is the GROUP's SMILES; the group is attached
#                (via RDKit) to a RANDOM carbon that has a free valence - mid-chain,
#                terminal, OR on a ring - so e.g. -NH2 / -OH can go at ANY position
#                (amine at C2 of pentane, or onto a ring -> aniline), not only at a
#                chain end.  The group's FIRST atom is the attachment point.
#   placement "append"      - spec is a SELFIES token list added at the END (still
#                supported; no fragment uses it now since "substituent" subsumes it).
#   weight     - RELATIVE selection probability when a "fragment" mutation fires
#                (need not sum to 1; random.choices normalises).  Weights favour the
#                groups most common in drugs and down-weight liabilities (nitro,
#                sulfonic acid).
# To add more, append a row: a ring/chain as (tokens, "anywhere", w), or a group as
# (group_smiles, "substituent", w).
FRAGMENTS = [
    # rings: spliced into the chain ("anywhere"); very common and essentially
    # impossible to close by random token edits, so they carry the most weight
    (split_tokens(sf.encoder("c1ccccc1")),   "anywhere", 10),  # benzene
    (split_tokens(sf.encoder("c1ccncc1")),   "anywhere",  8),  # pyridine
    (split_tokens(sf.encoder("C1CCNCC1")),   "anywhere",  8),  # piperidine
    (split_tokens(sf.encoder("C1CNCCN1")),   "anywhere",  8),  # piperazine
    (split_tokens(sf.encoder("C1CNCCO1")),   "anywhere",  6),  # morpholine
    (split_tokens(sf.encoder("c1ccncn1")),   "anywhere",  6),  # pyrimidine
    (split_tokens(sf.encoder("c1cnc[nH]1")), "anywhere",  5),  # imidazole
    (split_tokens(sf.encoder("c1cc[nH]n1")), "anywhere",  5),  # pyrazole
    (split_tokens(sf.encoder("c1ccsc1")),    "anywhere",  4),  # thiophene
    # functional groups: attached as a SUBSTITUENT onto a random carbon (any
    # position - mid-chain, terminal, or ring), spec = the group's SMILES.
    ("N",            "substituent", 5),  # primary amine   -NH2
    ("O",            "substituent", 5),  # alcohol         -OH
    ("C(=O)O",       "substituent", 6),  # carboxylic acid -COOH
    ("C(F)(F)F",     "substituent", 5),  # trifluoromethyl -CF3
    ("C#N",          "substituent", 4),  # nitrile         -C#N
    ("[N+](=O)[O-]", "substituent", 2),  # nitro           -NO2
    ("S(=O)(=O)O",   "substituent", 2),  # sulfonic acid   -SO3H
    # small saturated carbon chains: spliced into the chain ("anywhere")
    (split_tokens(sf.encoder("CC")),         "anywhere",  4),  # ethane (ethyl)
    (split_tokens(sf.encoder("CCC")),        "anywhere",  3),  # propane (propyl)
]

# relative weights pulled out once, in the same order as FRAGMENTS
_FRAGMENT_WEIGHTS = [w for (_, _, w) in FRAGMENTS]


def _attach_substituent(selfies_str, group_smiles):
    """Attach a functional group to a RANDOM carbon of the molecule that has a
    free valence - mid-chain, terminal, or on a ring - and return the new SELFIES
    string (or None if it can't be done).  This lets groups like -NH2 / -OH be
    placed at ANY position (e.g. an amine at C2 of pentane, or onto a ring to give
    aniline), not only at a chain end.  Attachment is restricted to carbons, which
    keeps the result sensible (primary amine / alcohol / acid on carbon) and avoids
    odd N-N / N-O linkages.  The group's first atom is the attachment point."""
    smiles = selfies_to_smiles(selfies_str)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    grp = Chem.MolFromSmiles(group_smiles)
    if mol is None or grp is None:
        return None
    cands = [a.GetIdx() for a in mol.GetAtoms()
             if a.GetSymbol() == "C" and a.GetTotalNumHs() > 0]
    if not cands:
        return None
    rw = Chem.RWMol(Chem.CombineMols(mol, grp))
    rw.AddBond(random.choice(cands), mol.GetNumAtoms(), Chem.BondType.SINGLE)
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return sf.encoder(Chem.MolToSmiles(m))
    except Exception:
        return None


# ===========================================================================
# 3. OBJECTIVE FUNCTIONS
# ===========================================================================
def selectivity_score(smiles):
    """OBJECTIVE 1 - A1/A2A selectivity (higher = more A1-selective).

    Two interchangeable methods (Config.selectivity_mode):
      "model"   - the QSAR selectivity-window model (selectivity_model.py): the
                  predicted pActivity(A1) - pActivity(A2A); positive = A1-selective,
                  the paper's A1-selective threshold is +2 (>=100-fold).  Default.
      "docking" - dock into both receptors with Vina and derive selectivity from
                  the binding-energy difference (docking_selectivity.py); returned
                  on the same scale and sign convention.
    Invalid molecules score strongly non-selective either way.
    """
    if Config.selectivity_mode == "docking":
        return docking_selectivity.selectivity_from_docking(smiles)
    return selectivity_model.predict_selectivity(smiles)


def qed_score(smiles):
    """QED drug-likeness (0..1) from RDKit - one component of the quality score."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    try:
        return float(QED.qed(mol))
    except Exception:
        return 0.0


# Brenk structural-alert catalogue (reactive / unstable / toxic substructures),
# built once.  Used as a gentle penalty - note some real drugs trip one alert,
# so it must not be a hard veto.
_brenk_params = FilterCatalog.FilterCatalogParams()
_brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK = FilterCatalog.FilterCatalog(_brenk_params)


def _esol_logs(mol):
    """Delaney (2004) ESOL estimate of aqueous log-solubility, logS (mol/L).

        logS = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RotBonds - 0.74*AP

    where AP (aromatic proportion) = aromatic heavy atoms / heavy atoms.
    Higher logS = more soluble.  Pure RDKit descriptors, microsecond-cheap.
    """
    clogp = Descriptors.MolLogP(mol)
    mw    = Descriptors.MolWt(mol)
    rb    = Descriptors.NumRotatableBonds(mol)
    heavy = mol.GetNumHeavyAtoms()
    arom  = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    ap    = (arom / heavy) if heavy else 0.0
    return 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def quality_score(smiles):
    """OBJECTIVE 2 - combined medicinal-quality score in [0, 1] (higher = better).

    Cheap, complementary measures rolled into one:
      * QED       - Bickerton drug-likeness                        (0..1)
      * SA_norm   - normalised synthetic accessibility,            (0..1)
                    SA_norm = (10 - SA) / 9, so easy-to-make -> 1
      * Brenk     - count of reactive/unstable/toxic alerts (penalty)
      * ESOL      - Delaney estimated aqueous solubility (logS) -> a band
                    factor in [esol_min_factor, 1] (poorly soluble -> lower)
      * Fsp3      - fraction of sp3 carbons -> a MILD band factor in
                    [fsp3_min_factor, 1] (rewards 3D character)

    QED and SA_norm form a weighted GEOMETRIC mean (a molecule must be good on
    BOTH drug-likeness and synthesizability - being great at one cannot rescue
    being terrible at the other).  Brenk, ESOL and Fsp3 are then layered on as
    bounded multiplicative adjustments:

        quality = QED**w_qed * SA_norm**w_sa
                  * brenk_penalty**(n_alerts) * esol_factor * fsp3_factor

    ESOL and Fsp3 are deliberately bounded (they never reach 0) so they shape
    the score without annihilating otherwise-fine molecules - e.g. a flat
    aromatic drug keeps most of its quality.  Invalid molecules score 0.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return 0.0
    try:
        qed = float(QED.qed(mol))
        sa = float(sascorer.calculateScore(mol))            # 1 (easy) .. 10 (hard)
        sa_norm = min(1.0, max(0.0, (10.0 - sa) / 9.0))
        n_alerts = len(_BRENK.GetMatches(mol))

        # ESOL -> band factor in [esol_min_factor, 1]
        logs = _esol_logs(mol)
        frac = (logs - Config.esol_lo) / (Config.esol_hi - Config.esol_lo)
        frac = min(1.0, max(0.0, frac))                     # clamp to [0, 1]
        esol_factor = Config.esol_min_factor + (1.0 - Config.esol_min_factor) * frac

        # Fsp3 -> mild band factor in [fsp3_min_factor, 1]
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))   # already 0..1
        fsp3_factor = Config.fsp3_min_factor + (1.0 - Config.fsp3_min_factor) * fsp3

        quality = (qed ** Config.quality_w_qed
                   * sa_norm ** Config.quality_w_sa
                   * Config.brenk_penalty ** n_alerts
                   * esol_factor
                   * fsp3_factor)
        return float(quality)
    except Exception:
        return 0.0


# ===========================================================================
# 4. THE PROBLEM  (wraps the objectives, counts calls, caches results)
# ===========================================================================
# Scores given to a molecule that fails the optional binding filter, so the
# optimiser treats a predicted non-binder as undesirable on BOTH objectives
# (and it is therefore dominated off the Pareto front).
NON_BINDER_PENALTY = (0, 0.0)      # (selectivity, quality)


class SelectivityQEDProblem(ElementwiseProblem):
    """pymoo minimises, so we return the NEGATED scores.

    A cache makes sure we never spend budget evaluating the same molecule
    twice; `n_calls` therefore counts *real* model calls only.
    """

    def __init__(self):
        super().__init__(n_var=1, n_obj=2, n_ieq_constr=0)
        self.cache = collections.OrderedDict()  # smiles -> (selectivity, quality)
        self.n_calls = 0       # real objective-function calls
        # Maintained INCREMENTALLY as molecules are scored, so the Pareto front
        # and the target check never re-scan the whole (growing) archive - this
        # is what keeps per-checkpoint cost flat instead of growing with the run.
        self.front = []            # [(sel_r, qed_r, smiles)] non-dominated set
        self._front_pts = set()    # rounded (sel,qed) points already on the front
        self._target_hit = False   # set once any molecule meets BOTH targets

    def _note_result(self, smiles, sel, qed):
        """Fold one scored molecule into the running target flag + Pareto front.
        O(front size) per call, so independent of how large the archive grows."""
        if not self._target_hit:
            t = Config.target
            if sel >= t["selectivity"] and qed >= t["quality"]:
                self._target_hit = True
        sr, qr = round(sel, 4), round(qed, 4)
        if (sr, qr) in self._front_pts:
            return                                   # point already represented
        for fs, fq, _ in self.front:                 # dominated by the front?
            if fs >= sr and fq >= qr and (fs > sr or fq > qr):
                return
        kept = []                                    # else add, drop what it beats
        for fs, fq, fsmi in self.front:
            if sr >= fs and qr >= fq and (sr > fs or qr > fq):
                self._front_pts.discard((fs, fq))
                continue
            kept.append((fs, fq, fsmi))
        kept.append((sr, qr, smiles))
        self.front = kept
        self._front_pts.add((sr, qr))

    def _compute_scores(self, smiles):
        """Compute (and cache) the two objective scores for a molecule, WITHOUT
        touching the call counter.  Repeats are answered from the cache."""
        if smiles in self.cache:
            self.cache.move_to_end(smiles)           # LRU: mark recently used
            return self.cache[smiles]
        sel = selectivity_score(smiles)
        quality = quality_score(smiles)
        # optional binding gate: a predicted non-binder is pushed off the front
        if Config.use_binding_filter and not binding_filter.passes_binding_filter(smiles):
            sel, quality = NON_BINDER_PENALTY
        self.cache[smiles] = (sel, quality)
        self._note_result(smiles, sel, quality)      # update front + target flag
        cap = Config.max_cache_size                  # bound memory on long runs
        if cap and len(self.cache) > cap:
            self.cache.popitem(last=False)           # evict least-recently-used
        return (sel, quality)

    def evaluate_smiles(self, smiles):
        # A repeat molecule is answered from the cache (no re-run of the
        # expensive objectives / docking), but it STILL counts as an objective
        # call: "pulling a molecule from memory" uses stored knowledge about a
        # molecule, so it consumes budget just like a fresh evaluation.
        val = self._compute_scores(smiles)
        self.n_calls += 1          # one molecule = one call to the objectives
        return val

    def screen_smiles(self, smiles):
        """Score a candidate during starting-population construction.  Whether
        this consumes the budget is controlled by Config.seed_counts_toward_budget
        (default False = seeding is preprocessing and does not eat the budget)."""
        val = self._compute_scores(smiles)
        if Config.seed_counts_toward_budget:
            self.n_calls += 1
        return val

    def _evaluate(self, x, out, *args, **kwargs):
        smiles = backend().to_smiles(x[0])
        if smiles is None:
            out["F"] = [0.0, 0.0]          # worst possible (negated below = 0)
            return
        sel, quality = self.evaluate_smiles(smiles)
        out["F"] = [-sel, -quality]        # negate -> minimisation


# ===========================================================================
# 5. CUSTOM OPERATORS ON SELFIES STRINGS
# ===========================================================================
def random_mutation(selfies_str, max_tries=20, weights=None):
    """Apply ONE random edit and return a new SELFIES string whose decoded
    molecule passes `is_acceptable_mol`.  Falls back to the original if no
    acceptable edit is found.

    `weights` (order [replace, insert, delete, fragment, split]) defaults to the
    in-run Config.op_weights; the starting-population builder passes the separate
    Config.seed_op_weights so seeding can use different patterns (e.g. fewer
    deletes, more inserts/fragments).

    Edits:
      replace / insert / delete - single-token tweaks.
      fragment                  - splice in a whole drug-like group (benzene,
                                  COOH, ...) so these otherwise-rare groups show.
      split                     - cut the token list in two and keep ONE half,
                                  chosen at random.  This SUBSTANTIALLY shortens
                                  a molecule, which lets the search escape when
                                  individuals grow long and stall (they can no
                                  longer improve by small edits).  Both halves
                                  are kept >= 2 tokens and the result still has
                                  to pass is_acceptable_mol, so invalid/too-small
                                  outputs are simply retried rather than emitted.
    """
    tokens = split_tokens(selfies_str)
    if weights is None:
        weights = Config.op_weights
    for _ in range(max_tries):
        new = list(tokens)
        op = random.choices(
            ["replace", "insert", "delete", "fragment", "split"],
            weights=weights)[0]
        if op == "replace" and new:
            new[random.randrange(len(new))] = random.choice(ALPHABET)
        elif op == "insert":
            new.insert(random.randint(0, len(new)), random.choice(ALPHABET))
        elif op == "delete" and len(new) > 2:
            del new[random.randrange(len(new))]
        elif op == "fragment":
            frag, placement, _ = random.choices(
                FRAGMENTS, weights=_FRAGMENT_WEIGHTS)[0]
            if placement == "substituent":
                # `frag` is the GROUP's SMILES (e.g. "N", "O", "C(=O)O"): attach
                # it to a RANDOM carbon - mid-chain, terminal, or on a ring - via
                # RDKit, so groups land at ANY position (amine at C2 of pentane,
                # -OH onto a ring, etc.), not only at the ends.
                cand = _attach_substituent(join_tokens(new), frag)
                if cand is not None and is_acceptable_mol(selfies_to_smiles(cand)):
                    return cand
                continue                       # attachment failed -> retry
            elif placement == "append":
                new = new + list(frag)
            else:                              # "anywhere": splice the token list
                pos = random.randint(0, len(new))
                new[pos:pos] = list(frag)
        elif op == "split" and len(new) >= 4:
            # cut so that EACH half keeps at least 2 tokens, then randomly
            # continue with one half -> roughly halves the molecule's length
            cut = random.randint(2, len(new) - 2)
            new = new[:cut] if random.random() < 0.5 else new[cut:]
        else:
            continue
        cand = join_tokens(new)
        if is_acceptable_mol(selfies_to_smiles(cand)):
            return cand
    return selfies_str


# ---------------------------------------------------------------------------
# Representation backend wiring.
# The optimiser talks to the *active* backend (selected by Config.representation)
# rather than to SELFIES directly, so the encoding can be swapped without
# touching the operators below.  The SELFIES backend just wraps the existing
# functions, so the default behaviour is byte-for-byte unchanged.
# ---------------------------------------------------------------------------
class SelfiesBackend(representation.Representation):
    """The original approach behind the common interface: genotype = SELFIES
    string; operators = the token-edit/fragment/split mutation, single-point
    crossover, and seed-mutation sampling already defined in this module."""
    name = "selfies"

    def seed_population(self, seed_smiles, n, accept):
        seed = sf.encoder(seed_smiles)
        genos = [seed]                              # individual 0 is the seed
        for _ in range(1, n):
            s = seed
            for _ in range(random.randint(1, 5)):   # a few mutations each
                s = random_mutation(s)
            genos.append(s)
        return genos

    def seed_candidates(self, seed_smiles, n_candidates, accept):
        """Generate a POOL of candidate seed genotypes for the extensive
        starting-population builder.  Uses the seeding-specific operator weights
        (more inserts/fragments, fewer deletes) and a wider mutation-count range
        so the tiny seed is grown into varied, binding-capable scaffolds."""
        seed = sf.encoder(seed_smiles)
        lo, hi = Config.seed_mutations_min, Config.seed_mutations_max
        genos = [seed]                              # keep the raw seed as well
        for _ in range(1, n_candidates):
            s = seed
            for _ in range(random.randint(lo, hi)):
                s = random_mutation(s, weights=Config.seed_op_weights)
            genos.append(s)
        return genos

    def mutate(self, genotype, accept):
        return random_mutation(genotype)            # already filters internally

    def crossover(self, g1, g2, accept):
        a = split_tokens(g1)
        b = split_tokens(g2)
        if len(a) < 2 or len(b) < 2:
            return g1, g2
        ca = random.randint(1, len(a) - 1)
        cb = random.randint(1, len(b) - 1)
        c1 = join_tokens(a[:ca] + b[cb:])
        c2 = join_tokens(b[:cb] + a[ca:])
        o1 = c1 if accept(selfies_to_smiles(c1)) else g1   # keep child if OK
        o2 = c2 if accept(selfies_to_smiles(c2)) else g2   # else keep the parent
        return o1, o2

    def to_smiles(self, genotype):
        return selfies_to_smiles(genotype)

    def genotype_from_smiles(self, smiles):
        """SMILES -> genotype (a SELFIES string).  None if it can't be encoded."""
        try:
            return sf.encoder(smiles)
        except Exception:
            return None


representation.register("selfies", lambda **kw: SelfiesBackend())


class MemeticBackend(representation.Representation):
    """Hybrid of the mol_opt VAE and SELFIES local search.

    Motivation: the heritability diagnostic shows the VAE's latent mutations are
    NON-LOCAL and NON-HERITABLE (offspring are largely unrelated to parents, so
    selection can't accumulate gains and the search plateaus after seeding),
    while SELFIES edits ARE local and heritable.  So this backend uses each for
    what it's good at:
      * the VAE supplies DRUG-LIKE GLOBAL STRUCTURE - a diverse starting
        population and occasional big "jumps" to fresh drug-like regions;
      * SELFIES token/fragment edits do the LOCAL HILL-CLIMBING that actually
        improves a molecule step by step.
    The genotype is a SELFIES string throughout (decoded from the VAE at seeding
    / jump time), so crossover and the bulk of mutation operate with real
    chemical locality.  This keeps the VAE's drug-likeness while restoring the
    heritability the pure-latent search lacks.
    """
    name = "mol_opt_memetic"

    def __init__(self, provider, jump_prob=0.1, max_tries=20):
        self.provider = provider          # MolOptVaeProvider (prior samples + decode)
        self.jump_prob = jump_prob        # chance a mutation is a VAE global jump
        self.max_tries = max_tries

    def _vae_genotype(self):
        """One VAE prior molecule as an acceptable SELFIES genotype, or None."""
        for _ in range(self.max_tries):
            z = self.provider.sample_prior_latents(1)
            smi = representation._canonical(self.provider.decode(z)[0])
            if smi and is_acceptable_mol(smi):
                try:
                    return sf.encoder(smi)
                except Exception:
                    continue
        return None

    def seed_population(self, seed_smiles, n, accept):
        genos, tries = [], 0
        while len(genos) < n and tries < n * 20:
            tries += 1
            g = self._vae_genotype()
            if g is not None:
                genos.append(g)
        # fallback if the VAE underdelivers: top up with seed mutations
        while len(genos) < n:
            s = sf.encoder(seed_smiles)
            for _ in range(random.randint(1, 5)):
                s = random_mutation(s, weights=Config.seed_op_weights)
            genos.append(s)
        return genos

    def seed_candidates(self, seed_smiles, n_candidates, accept):
        return self.seed_population(seed_smiles, n_candidates, accept)

    def mutate(self, genotype, accept):
        # occasional VAE global jump (drug-like, escapes local optima); otherwise
        # a local SELFIES edit (the heritable hill-climb)
        if random.random() < self.jump_prob:
            j = self._vae_genotype()
            if j is not None:
                return j
        return random_mutation(genotype)

    def crossover(self, g1, g2, accept):
        a, b = split_tokens(g1), split_tokens(g2)
        if len(a) < 2 or len(b) < 2:
            return g1, g2
        ca = random.randint(1, len(a) - 1)
        cb = random.randint(1, len(b) - 1)
        c1 = join_tokens(a[:ca] + b[cb:])
        c2 = join_tokens(b[:cb] + a[ca:])
        o1 = c1 if accept(selfies_to_smiles(c1)) else g1
        o2 = c2 if accept(selfies_to_smiles(c2)) else g2
        return o1, o2

    def to_smiles(self, genotype):
        return selfies_to_smiles(genotype)

    def genotype_from_smiles(self, smiles):
        try:
            return sf.encoder(smiles)
        except Exception:
            return None

    def self_check(self):
        if self._vae_genotype() is None:
            raise RuntimeError("memetic backend: the VAE produced no acceptable "
                               "seed molecule - check the checkpoint / Config paths.")
        print(f"[memetic] ready: mol_opt VAE seeds + jumps, SELFIES local search "
              f"(jump_prob={self.jump_prob})")


def _make_memetic(**kw):
    provider = representation.MolOptVaeProvider(
        model_path=kw.get("model_path"), vocab_path=kw.get("vocab_path"),
        molopt_dir=kw.get("molopt_dir"), temp=kw.get("temp", 0.5))
    return MemeticBackend(provider, jump_prob=kw.get("jump_prob", 0.1))


representation.register("mol_opt_memetic", _make_memetic)


_BACKEND = None
_BACKEND_NAME = None


def backend():
    """Return the active representation backend, (re)building it if the
    Config.representation selection changed.  Cached so it is built once."""
    global _BACKEND, _BACKEND_NAME
    if _BACKEND is None or _BACKEND_NAME != Config.representation:
        if Config.representation == "selfies":
            _BACKEND = representation.get_backend("selfies")
        else:
            if Config.representation == "moler":
                import moler_backend  # noqa: F401  (registers the "moler" backend)
            _BACKEND = representation.get_backend(
                Config.representation,
                molopt_dir=Config.molopt_dir,
                model_path=Config.molopt_model_path,
                vocab_path=Config.molopt_vocab_path,
                temp=Config.molopt_temp,
                jump_prob=Config.memetic_jump_prob,
                moler_model_dir=Config.moler_model_dir,
                mutation_sigma=Config.latent_mutation_sigma,
                seed_sigma=Config.latent_seed_sigma,
                max_tries=Config.latent_max_tries)
        _BACKEND_NAME = Config.representation
    return _BACKEND


# Morgan fingerprint generator (new RDKit API; avoids the deprecated
# AllChem.GetMorganFingerprintAsBitVect, which prints a DEPRECATION warning).
_DIVERSITY_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def _morgan_fp(smiles):
    """Morgan (ECFP4-like) bit fingerprint for diversity, or None if invalid."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return _DIVERSITY_FP_GEN.GetFingerprint(mol)


def _diverse_subset(items, k, already=None):
    """Greedy farthest-point selection for chemical diversity.

    `items` is a list of dicts with keys 'fp' (fingerprint) and 'quality'.
    Returns up to k items chosen to be mutually dissimilar (max-min Tanimoto
    distance), seeded with the highest-quality item so a strong binder anchors
    the set.  `already` (optional) is a list of previously-chosen items the new
    picks should also stay distant from (used when filling non-binder slots so
    they differ from the binders already selected).  Maintains a running
    minimum-distance array, so the whole thing is O(n*k).
    """
    if k <= 0 or not items:
        return []
    n = len(items)
    fps = [it["fp"] for it in items]
    mind = np.ones(n)                       # current distance to the chosen set
    for i, fp in enumerate(fps):
        if fp is None:
            mind[i] = -1.0                  # invalid -> lowest priority

    # distance to any pre-existing selection ('already')
    base_fps = [a["fp"] for a in (already or []) if a["fp"] is not None]
    if base_fps:
        for i, fp in enumerate(fps):
            if fp is not None:
                sims = DataStructs.BulkTanimotoSimilarity(fp, base_fps)
                mind[i] = min(mind[i], 1.0 - max(sims))

    def _update_after_choosing(j):
        if fps[j] is not None:
            sims = DataStructs.BulkTanimotoSimilarity(fps[j], fps)
            for i, s in enumerate(sims):
                d = 1.0 - s
                if d < mind[i]:
                    mind[i] = d
        mind[j] = -1.0                      # exclude the chosen item

    # anchor on the highest-quality item (so the most binding one is kept)
    first = max(range(n), key=lambda i: (items[i]["quality"], mind[i]))
    chosen = [first]
    _update_after_choosing(first)
    while len(chosen) < k:
        j = int(np.argmax(mind))
        if mind[j] < 0:                     # nothing acceptable left
            break
        chosen.append(j)
        _update_after_choosing(j)
    return [items[i] for i in chosen]


def _seed_list():
    """Config.seed_smiles normalised to a list of canonical SMILES.

    Accepts either a single string (one seed, the original behaviour) or a
    list/tuple of strings (a SET of seeds).  Unparseable entries are skipped
    with a warning, and duplicates (by canonical SMILES) are removed."""
    raw = Config.seed_smiles
    items = [raw] if isinstance(raw, (str, bytes)) else list(raw)
    out, seen = [], set()
    for s in items:
        smi = representation._canonical(s)
        if not smi:
            print(f"[seed] WARNING: skipping unparseable seed SMILES: {s!r}")
            continue
        if smi not in seen:
            seen.add(smi)
            out.append(smi)
    if not out:
        raise ValueError("Config.seed_smiles contains no valid molecules.")
    return out


def build_starting_population(problem, b, n_samples):
    """Construct the initial population.

    Supports a SET of seed molecules (Config.seed_smiles may be one SMILES or a
    list).  The candidate pool is built from, in order: the exact seed molecules
    themselves (when the backend can encode a given SMILES), a few local variants
    grown around each seed (via the backend's own mutation, so it is seed-aware
    for both the SELFIES and latent backends), and the backend's native seed pool
    spread across the seeds.  That pool is then screened/diversified/padded to
    n_samples exactly as before.

    NOTE: with the mol_opt VAE backend, posterior collapse means encode->decode
    does not faithfully reproduce a specific molecule, so the EXACT seeds cannot
    be guaranteed in the population there; seeding falls back to the prior.  With
    SELFIES (and non-collapsed latent models such as CDDD/MoLeR) the exact seeds
    are preserved.
    Returns a list of genotypes of length n_samples.
    """
    seeds = _seed_list()
    pool_size = max(Config.seed_pool_size, n_samples)
    has_g = hasattr(b, "genotype_from_smiles")

    candidates = []
    seed_genos = []
    for smi in seeds:                                   # 1) the exact seeds
        g = b.genotype_from_smiles(smi) if has_g else None
        if g is not None:
            seed_genos.append(g)
    candidates.extend(seed_genos)

    for g in seed_genos:                                # 2) local variants per seed
        for _ in range(Config.seed_neighbours_per_seed):
            try:
                candidates.append(b.mutate(g, is_acceptable_mol))
            except Exception:
                break

    remaining = max(0, pool_size - len(candidates))     # 3) native seed pool
    if remaining or not candidates:
        per_seed = max(1, remaining // len(seeds))
        for smi in seeds:
            try:
                candidates += b.seed_candidates(smi, per_seed, is_acceptable_mol)
            except Exception as e:
                print(f"[seed] WARNING: seed_candidates failed for {smi!r}: {e}")

    # screen + de-duplicate by canonical SMILES (duplicates waste diversity)
    scored, seen = [], set()
    for g in candidates:
        smi = b.to_smiles(g)
        if smi is None or smi in seen:
            continue
        seen.add(smi)
        sel, quality = problem.screen_smiles(smi)
        scored.append({"geno": g, "smiles": smi, "sel": sel,
                       "quality": quality, "fp": _morgan_fp(smi)})

    binders = [s for s in scored if s["quality"] > 0.0]
    others = [s for s in scored if s["quality"] <= 0.0]
    print(f"[seed] {len(seeds)} seed(s); screened {len(scored)} unique candidates "
          f"from a pool of {len(candidates)}: {len(binders)} binders (nonzero "
          f"score), {len(others)} non-binders.")

    chosen = _diverse_subset(binders, n_samples)
    if len(chosen) < n_samples:                        # not enough binders
        need = n_samples - len(chosen)
        chosen += _diverse_subset(others, need, already=chosen)
    print(f"[seed] initial population: {len(chosen)} molecules "
          f"({sum(c['quality'] > 0 for c in chosen)} binders).")

    genos = [c["geno"] for c in chosen]
    # Pad if the pool yielded fewer distinct molecules than pop_size (tiny pools,
    # very tight filters, or a backend whose seeding underdelivers).  Request the
    # whole shortfall at once, cycling through the seeds, and if the backend can't
    # supply more, duplicate an already-chosen (valid) genotype rather than
    # crashing - NSGA-II will diversify the duplicates away within a few gens.
    guard = 0
    while len(genos) < n_samples and guard < n_samples + 10:
        seed_for_pad = seeds[guard % len(seeds)]
        need = n_samples - len(genos)
        try:
            extra = b.seed_candidates(seed_for_pad, need, is_acceptable_mol)
        except Exception:
            extra = []
        guard += 1
        if extra:
            genos.extend(extra[:need])
        elif genos:
            genos.append(genos[len(genos) % len(genos)])
        else:
            break
    return genos[:n_samples]


class MolSampling(Sampling):
    """Build the initial population via the extensive, binding-preferring,
    diversity-aware seeding process (see build_starting_population)."""

    def _do(self, problem, n_samples, *args, **kwargs):
        genos = build_starting_population(problem, backend(), n_samples)
        X = np.empty((n_samples, 1), dtype=object)
        for i, g in enumerate(genos):
            X[i, 0] = g
        return X


class MolCrossover(Crossover):
    """Crossover via the active backend (single-point for SELFIES, latent
    interpolation for the VAE backend)."""

    def __init__(self):
        super().__init__(n_parents=2, n_offsprings=2)

    def _do(self, problem, X, *args, **kwargs):
        _, n_matings, _ = X.shape
        Y = np.empty((self.n_offsprings, n_matings, 1), dtype=object)
        b = backend()
        for k in range(n_matings):
            o1, o2 = b.crossover(X[0, k, 0], X[1, k, 0], is_acceptable_mol)
            Y[0, k, 0], Y[1, k, 0] = o1, o2
        return Y


class MolMutation(Mutation):
    """Mutate each individual with probability `prob` via the active backend."""

    def __init__(self, prob=0.9):
        super().__init__()
        self.prob = prob

    def _do(self, problem, X, *args, **kwargs):
        b = backend()
        for i in range(len(X)):
            if random.random() < self.prob:
                X[i, 0] = b.mutate(X[i, 0], is_acceptable_mol)
        return X


# ===========================================================================
# 6. ALGORITHM FACTORY  (swap MOEAs here)
# ===========================================================================
def make_algorithm(name="nsga2"):
    """Return a configured pymoo algorithm using our custom operators.

    Three MOEAs are wired up and fully interchangeable - they all consume the
    SAME MolSampling / MolCrossover / MolMutation operators and the same
    problem, so the only thing that changes is the selection strategy:
        "nsga2"    - NSGA-II    : non-dominated sorting + crowding distance
        "sms_emoa" - SMS-EMOA   : steady-state, hypervolume-contribution survival
        "moead"    - MOEA/D     : decomposes into scalar subproblems on a set of
                                  reference directions
    Aliases ("sms-emoa", "smsemoa", "moea/d", "moea-d", ...) are accepted.
    """
    key = name.lower().replace("-", "").replace("_", "").replace("/", "")
    # one fresh operator set per call (pymoo mutates operator state internally)
    sampling, crossover, mutation = MolSampling(), MolCrossover(), MolMutation(prob=0.9)

    if key == "nsga2":
        return NSGA2(
            pop_size=Config.pop_size,
            sampling=sampling, crossover=crossover, mutation=mutation,
            eliminate_duplicates=False,   # our cache handles duplicate work
        )

    if key == "smsemoa":
        return SMSEMOA(
            pop_size=Config.pop_size,
            sampling=sampling, crossover=crossover, mutation=mutation,
            eliminate_duplicates=False,
        )

    if key == "moead":
        # MOEA/D's population size == number of reference directions; derive
        # ~pop_size evenly-spaced directions on the 2-objective simplex.
        ref_dirs = get_reference_directions(
            "das-dennis", n_dim=2, n_partitions=max(1, Config.pop_size - 1))
        return MOEAD(
            ref_dirs=ref_dirs,
            n_neighbors=Config.moead_n_neighbors,
            prob_neighbor_mating=Config.moead_prob_neighbor_mating,
            sampling=sampling, crossover=crossover, mutation=mutation,
        )

    raise ValueError(f"unknown algorithm: {name!r} "
                     "(expected one of: nsga2, sms_emoa, moead)")


# ===========================================================================
# 7. PARETO-FRONT UTILITIES
# ===========================================================================
def _skyline_front(cache):
    """Non-dominated set over a {smiles:(sel,qed)} archive in O(n log n) (2D
    skyline).  Used as a fallback when no incremental front is available."""
    points = {}                              # one representative per rounded point
    for smiles, (sel, qed) in cache.items():
        points.setdefault((round(sel, 4), round(qed, 4)), smiles)
    items = sorted(((sel, qed, smi) for (sel, qed), smi in points.items()),
                   key=lambda r: (-r[0], -r[1]))     # sel desc, then qed desc
    front, max_q = [], float("-inf")
    for sel, qed, smi in items:
        if qed > max_q:                      # higher sel than all kept + higher qed
            front.append((sel, qed, smi))
            max_q = qed
    return front


def current_pareto_front(problem):
    """Return the current Pareto front as a list of (selectivity, qed, smiles),
    sorted by selectivity high->low.

    The front is the non-dominated set over EVERY distinct molecule evaluated so
    far.  It is maintained INCREMENTALLY (problem.front) as molecules are scored,
    so this is O(front size) - it does NOT re-scan the growing archive each time
    it is called (that scan was what made long runs slow down).  Falls back to an
    efficient skyline over the cache if the incremental front isn't present."""
    front = getattr(problem, "front", None)
    if front is None:
        front = _skyline_front(problem.cache)
    out = list(front)
    out.sort(key=lambda r: r[0], reverse=True)   # selectivity high -> low
    return out


def target_reached(problem):
    """True if some evaluated molecule meets BOTH target thresholds.  O(1): the
    flag is set incrementally as molecules are scored."""
    hit = getattr(problem, "_target_hit", None)
    if hit is not None:
        return hit
    t = Config.target                            # fallback for externally-filled caches
    return any(sel >= t["selectivity"] and qed >= t["quality"]
               for sel, qed in problem.cache.values())


def print_front(n_calls, front):
    print(f"\n=== Pareto front after {n_calls} objective-function calls "
          f"({len(front)} molecules) ===")
    print(f"{'selectivity':>12} {'quality':>8}   SMILES")
    for sel, qed, smiles in front:
        print(f"{sel:12.3f} {qed:8.3f}   {smiles}")


def population_rows(pop):
    """Return EVERY member of a pymoo population as (selectivity, qed, smiles).

    No de-duplication: this is the raw starting population, so identical
    molecules (and the seed itself) are all kept.  Scores are read straight
    off the evaluated individuals (pymoo stores the NEGATED objectives, so we
    flip the sign back to the real selectivity/QED values).
    """
    rows = []
    for ind in pop:
        smiles = backend().to_smiles(ind.X[0])
        sel = -float(ind.F[0])
        qed = -float(ind.F[1])
        rows.append((sel, qed, smiles))
    return rows


def print_population(label, rows):
    """Print an arbitrary set of (selectivity, qed, smiles) rows."""
    print(f"\n=== {label} ({len(rows)} molecules) ===")
    print(f"{'selectivity':>12} {'quality':>8}   SMILES")
    for sel, qed, smiles in rows:
        print(f"{sel:12.3f} {qed:8.3f}   {smiles}")


def fmt_hms(seconds):
    """Format an elapsed time in seconds as H:MM:SS.s for readable logs."""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):d}:{int(m):02d}:{s:05.2f}"


def print_settings(title):
    """Print every Config knob (and the binding-filter settings when on) so a
    run's parameters are recorded verbatim at both the start and the end."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    for k, v in vars(Config).items():
        if k.startswith("__") or callable(v):
            continue
        print(f"    {k:20} = {v!r}")
    if Config.use_binding_filter:
        print(f"    {'binding_filter':20} : receptor={binding_filter.RECEPTOR_PDBQT}, "
              f"box_center={binding_filter.BOX_CENTER}, box_size={binding_filter.BOX_SIZE}, "
              f"threshold={binding_filter.BINDING_THRESHOLD} kcal/mol")
    print("=" * 70)


# ===========================================================================
# 8. MAIN OPTIMISATION LOOP
# ===========================================================================
def _evaluate_only_run(problem, t0):
    """Score the seed SET exactly as given and return its Pareto front, with NO
    mutation, crossover or generations (Config.evaluate_only).  The molecules are
    scored directly from SMILES (no representation round-trip), so this works for
    any backend/config.  Returns the same (snapshots, start_pop, problem, runtime)
    tuple a normal run() does, so saving/plotting is unchanged."""
    seeds = _seed_list()
    print(f"[evaluate-only] scoring {len(seeds)} molecule(s); no mutation/evolution.")
    start_pop = []
    for smi in seeds:
        sel, qual = problem.evaluate_smiles(smi)     # scores, caches, updates front
        start_pop.append((sel, qual, smi))
    front = current_pareto_front(problem)
    print_front(problem.n_calls, front)
    runtime = time.time() - t0
    print(f"[evaluate-only] evaluated {len(start_pop)} molecule(s); front has "
          f"{len(front)} point(s); runtime {fmt_hms(runtime)}.")
    return [(problem.n_calls, front)], start_pop, problem, runtime


def run(algorithm_name=None):
    if algorithm_name is None:           # default to the Config selection
        algorithm_name = Config.algorithm
    random.seed(Config.random_seed)
    np.random.seed(Config.random_seed)

    print_settings(f"RUN SETTINGS (start)  -  algorithm = {algorithm_name}")
    t0 = time.time()                  # wall-clock timer for the whole run

    problem = SelectivityQEDProblem()
    problem.algorithm_name = algorithm_name   # so plotting / storage can label it

    if Config.evaluate_only:                  # score the seed set, no evolution
        if Config.selectivity_mode == "docking":
            docking_selectivity.self_check()
        if Config.use_binding_filter:
            binding_filter.self_check()
        return _evaluate_only_run(problem, t0)

    algorithm = make_algorithm(algorithm_name)
    algorithm.setup(problem, termination=NoTermination(),
                    seed=Config.random_seed, verbose=False)

    backend().self_check()               # latent backends: load model / fail fast
    if Config.selectivity_mode == "docking":   # all receptors prepared? fail fast
        docking_selectivity.self_check()
    if Config.use_binding_filter:        # catch misconfiguration before a long run
        binding_filter.self_check()

    snapshots = []            # list of (n_calls, front) for the final chart
    next_print = Config.print_every
    start_pop = None          # the evaluated starting population (set below)

    while True:
        pop = algorithm.ask()
        algorithm.evaluator.eval(problem, pop)   # triggers _evaluate + counting
        algorithm.tell(infills=pop)

        # the very first population pymoo hands back is the seed + its mutations
        # (built by MolSampling); record and print it once, before any evolution.
        if start_pop is None:
            start_pop = population_rows(pop)
            print_population("Starting population (seed + mutations)", start_pop)

        n = problem.n_calls
        hit_target = (Config.stop_mode == "target") and target_reached(problem)
        hit_budget = (Config.stop_mode == "budget") and (n >= Config.budget)

        # NSGA-II evaluates a whole population each generation, so the call
        # count jumps in steps; we therefore check the "every X calls" rule at
        # generation boundaries and always print once more at the end.
        if n >= next_print or hit_target or hit_budget:
            front = current_pareto_front(problem)
            print_front(n, front)
            print(f"    (runtime so far: {fmt_hms(time.time() - t0)})")
            snapshots.append((n, front))
            while n >= next_print:
                next_print += Config.print_every

        if hit_target:
            print(f"\n>>> Target reached after {n} calls "
                  f"(selectivity>={Config.target['selectivity']}, "
                  f"quality>={Config.target['quality']}).")
            break
        if hit_budget:
            print(f"\n>>> Budget of {Config.budget} calls exhausted.")
            break

    total = time.time() - t0
    print(f"\n>>> Total runtime: {fmt_hms(total)} "
          f"({problem.n_calls} objective-function calls).")
    # also return the problem (its .cache is the full archive of every evaluated
    # molecule) and the total runtime, so callers/experiment harnesses can store
    # all the data, not just the final front.
    return snapshots, start_pop, problem, total


# ===========================================================================
# 9. OUTPUTS: unique run names, run-data storage, and the Pareto-front chart
# ===========================================================================
_PRETTY_ALGO = {"nsga2": "NSGA-II", "sms_emoa": "SMS-EMOA", "moead": "MOEA/D"}


def _pretty_algo(name):
    return _PRETTY_ALGO.get(str(name).lower(), str(name).upper())


def _runs_dir():
    """Folder for single-run outputs, created next to THIS source file."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(d, exist_ok=True)
    return d


def run_tag(algorithm_name=None):
    """A unique, descriptive slug for a run: the most important parameters plus a
    date-time stamp, so plots and storage files never overwrite each other.
    E.g. 'selfies_nsga2_model_b6000_p200_20260618-153012'."""
    algorithm_name = algorithm_name or Config.algorithm
    ts = time.strftime("%Y%m%d-%H%M%S")
    bf = "_bf" if Config.use_binding_filter else ""
    return (f"{Config.representation}_{str(algorithm_name).lower()}_"
            f"{Config.selectivity_mode}_b{Config.budget}_p{Config.pop_size}{bf}_{ts}")


def _config_snapshot():
    """Every public Config parameter, as a JSON-serialisable dict."""
    out = {}
    for k in dir(Config):
        if k.startswith("_"):
            continue
        v = getattr(Config, k)
        if callable(v):
            continue
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out


def _records(rows):
    """[(sel, qual, smiles), ...] -> [{smiles, selectivity, quality}, ...]."""
    recs = []
    for r in rows or []:
        if r is None:
            continue
        sel, qual, smi = r[0], r[1], r[2]
        recs.append({"smiles": smi,
                     "selectivity": None if sel is None else round(float(sel), 4),
                     "quality": None if qual is None else round(float(qual), 4)})
    return recs


def _hv2d(front, ref=(-3.0, 0.0)):
    """Reference-relative 2D hypervolume (both objectives maximised): one number
    summarising how high AND how wide a front is, for tracking progress."""
    rx, ry = ref
    pts = sorted({(float(s), float(q)) for s, q, _ in front
                  if s is not None and q is not None},
                 key=lambda p: (-p[0], -p[1]))
    hv, y_prev = 0.0, ry
    for x, y in pts:
        if x <= rx or y <= ry:
            continue
        if y > y_prev:
            hv += (x - rx) * (y - y_prev)
            y_prev = y
    return round(hv, 5)


def save_run_data(snapshots, start_pop, problem, runtime,
                  algorithm_name=None, tag=None, out_dir=None):
    """Write ONE self-contained JSON storage file capturing everything needed to
    analyse / reproduce a run:
      * meta        - algorithm, timestamp, runtime, call count, HV reference;
      * parameters  - a full snapshot of Config;
      * seeds       - random seed, seed SMILES, and the starting population;
      * snapshots   - the Pareto front (and its hypervolume) at each checkpoint
                      = the best molecules at each generation recorded;
      * final_front - the last front;
      * archive     - EVERY distinct molecule evaluated, with both objectives.

    The file gets a unique name (see run_tag) inside a 'runs/' folder next to
    this source file.  Returns the path."""
    algorithm_name = (algorithm_name or getattr(problem, "algorithm_name", None)
                      or Config.algorithm)
    tag = tag or run_tag(algorithm_name)
    out_dir = out_dir or _runs_dir()
    path = os.path.join(out_dir, tag + ".json")

    snaps = [{"n_calls": int(n), "hypervolume": _hv2d(front), "front": _records(front)}
             for n, front in snapshots]

    archive = [{"smiles": smi,
                "selectivity": None if s is None else round(float(s), 4),
                "quality": None if q is None else round(float(q), 4)}
               for smi, (s, q) in getattr(problem, "cache", {}).items()]

    data = {
        "meta": {
            "tag": tag,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "algorithm": algorithm_name,
            "algorithm_pretty": _pretty_algo(algorithm_name),
            "runtime_seconds": round(float(runtime), 2),
            "runtime_hms": fmt_hms(runtime),
            "n_calls": int(getattr(problem, "n_calls", 0)),
            "n_archive": len(archive),
            "hypervolume_reference": [-3.0, 0.0],
        },
        "parameters": _config_snapshot(),
        "seeds": {
            "random_seed": Config.random_seed,
            "seed_smiles": Config.seed_smiles,
            "starting_population": _records(start_pop),
        },
        "snapshots": snaps,
        "final_front": snaps[-1]["front"] if snaps else [],
        "archive": archive,
    }
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"Run data written to {path}  ({len(archive)} molecules archived)")
    return path


def plot_all_fronts(snapshots, start_pop=None, out_path=None, algorithm_name=None,
                    max_lines=10):
    """Scatter every recorded Pareto front on one chart, coloured by how many
    objective-function calls had been made when it was recorded.

    If `start_pop` is given, every molecule of the starting population is also
    drawn as a separate, clearly-marked layer (red crosses) so you can see
    where the search began relative to the fronts it later produced.
    """
    if not snapshots:
        print("nothing to plot")
        return

    algorithm_name = algorithm_name or Config.algorithm
    if out_path is None:                       # single-run: unique paired name
        out_path = os.path.join(_runs_dir(), run_tag(algorithm_name) + ".png")

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.colormaps["viridis"]

    # --- starting population: ALL members, as a distinct scatter cloud ---
    if start_pop:
        sp_sel = [r[0] for r in start_pop if r[2] is not None]
        sp_qed = [r[1] for r in start_pop if r[2] is not None]
        ax.scatter(sp_sel, sp_qed, marker="x", s=55, c="red",
                   linewidths=1.4, alpha=0.8, zorder=5,
                   label=f"starting population ({len(sp_sel)} molecules)")

    # Show at most `max_lines` fronts: too many lines make the chart unreadable.
    # Pick them evenly spaced across the run, ALWAYS keeping the first and last.
    total = len(snapshots)
    if total > max_lines:
        idx = sorted({round(j * (total - 1) / (max_lines - 1))
                      for j in range(max_lines)})
        shown = [snapshots[i] for i in idx]
    else:
        shown = list(snapshots)

    # colour by actual call count so the progression reads dark -> bright
    max_calls = max((c for c, _ in snapshots), default=1) or 1
    for calls, front in shown:
        sel = [r[0] for r in front]
        qed = [r[1] for r in front]
        order = np.argsort(sel)            # connect points for readability
        sel = np.array(sel)[order]
        qed = np.array(qed)[order]
        ax.plot(sel, qed, "-o", color=cmap(calls / max_calls), markersize=6,
                linewidth=1.2, label=f"{calls} calls")

    xl = ("A1 selectivity window over A2A/A3 (docking)"
          if Config.selectivity_mode == "docking"
          else "A1/A2A selectivity window (QSAR model)")
    ax.set_xlabel(f"Objective 1: {xl}  (higher = more A1-selective)", fontsize=11)
    ax.set_ylabel("Objective 2: medicinal quality  (higher = better)", fontsize=11)
    ax.set_title(f"{_pretty_algo(algorithm_name)} Pareto fronts over the course of the run",
                 fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    # legend OUTSIDE the axes (to the right) so it never covers the data
    leg_title = "objective-fn calls"
    if total > len(shown):
        leg_title += f"\n(showing {len(shown)} of {total} fronts)"
    leg = ax.legend(title=leg_title, fontsize=9, loc="upper left",
                    bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)

    # self-describing parameter box so the chart is unambiguous on its own
    info = (f"representation: {Config.representation}\n"
            f"objective-1: {Config.selectivity_mode}\n"
            f"pop {Config.pop_size} · budget {Config.budget}"
            + (" · binding-filter" if Config.use_binding_filter else ""))
    ax.text(0.015, 0.015, info, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.75))

    fig.savefig(out_path, dpi=150, bbox_inches="tight", bbox_extra_artists=[leg])
    print(f"Chart written to {out_path}")
    return out_path


# ===========================================================================
if __name__ == "__main__":
    algo = Config.algorithm
    snaps, start_pop, problem, runtime = run()    # uses Config.algorithm
    tag = run_tag(algo)                            # one tag -> paired .json + .png
    save_run_data(snaps, start_pop, problem, runtime, algorithm_name=algo, tag=tag)
    plot_all_fronts(snaps, start_pop,
                    out_path=os.path.join(_runs_dir(), tag + ".png"),
                    algorithm_name=algo)
