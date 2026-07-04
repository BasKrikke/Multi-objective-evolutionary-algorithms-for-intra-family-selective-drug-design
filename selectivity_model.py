"""
Selectivity-window model  -  objective 1 for the optimiser.

Reimplements the headline model from:
    Burggraaf et al. (2020) "Quantitative prediction of selectivity between
    the A1 and A2A adenosine receptors", J Cheminform 12:33.

What the paper's model does
---------------------------
Instead of predicting two affinities and subtracting, it trains ONE regressor
directly on the affinity DIFFERENCE (the "selectivity-window"):

        window = pActivity(A1AR) - pActivity(A2AAR)

    window > 0   -> A1AR-selective   (paper: window >= +2  == >=100-fold A1-selective)
    window < 0   -> A2AAR-selective  (paper: window <= -2  == >=100-fold A2A-selective)
    window ~ 0   -> dual binder

Why we retrain instead of loading their model
----------------------------------------------
The paper released the TRAINING DATA (Additional file 1: compound SMILES +
activities) but NOT a portable trained model - their model lives inside
Pipeline Pilot (commercial software), so there is no weights file to load.
We therefore rebuild the SAME architecture with open tools:

    * descriptors  : RDKit  (the eight 2D descriptors the paper lists, below)
    * fingerprint  : FCFP6  == RDKit Morgan radius 3 with feature invariants
    * regressor    : XGBoost with the paper's hyper-parameters

The data the paper used is openly licensed (CC-BY / CC0), so retraining is fine.

How to use
----------
1. Put the paper's data at DATA_PATH as a CSV with three columns:
       a SMILES column, a pActivity-A1 column, a pActivity-A2A column
   (adjust the *_COL names below to match the file).
2. Train once:        python3 selectivity_model.py
   -> trains, prints a held-out performance check, saves the model to MODEL_PATH.
3. The optimiser just calls  predict_selectivity(smiles).

If the real data file is missing, a clearly-labelled SYNTHETIC dataset is used
so the whole pipeline still runs; swap in Additional file 1 for real results.
"""

import os
import random
import warnings

import numpy as np
import pandas as pd

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

import xgboost as xgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH  = "additional_file_1.tsv"          # paper's Additional file 1 (TSV)
MODEL_PATH = "selectivity_window_model.json"  # where the trained model is saved

# column names in DATA_PATH (these match the paper's Additional file 1)
SMILES_COL = "Canonical_Smiles"
A1_COL     = "pactivity_A1"
A2A_COL    = "pactivity_A2A"

# FCFP6 reduced to 2024 features: confirmed from the Pipeline Pilot protocol
# ("Convert Fingerprints To" = 2024) and the 2024 FCFP_6 columns in Add. file 5.
FP_BITS = 2024
FP_RADIUS = 3           # FCFP6 == Morgan diameter 6 == radius 3

# XGBoost settings exactly as reported in the paper's Methods
XGB_PARAMS = dict(
    n_estimators=1000,          # "maximum number of trees 1000"
    learning_rate=0.3,          # "learning rate 0.3"
    max_depth=7,                # "maximum depth 7"
    subsample=1.0,              # "data fraction 1.0"
    colsample_bytree=0.7,       # "descriptor fraction 0.7"
    objective="reg:squarederror",
    n_jobs=4,
)

# A1AR-selective decision threshold from the paper (window >= +2 == >=100-fold)
A1_SELECTIVE_THRESHOLD = 2.0


# ---------------------------------------------------------------------------
# Featurisation  (the exact descriptor set listed in the paper + FCFP6)
# ---------------------------------------------------------------------------
_fp_gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_BITS,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)

# names of the eight physicochemical descriptors, in order
PHYS_NAMES = ["ALogP", "MolWt", "HBD", "HBA", "RotBonds",
              "NumAtoms", "NumRings", "NumAromaticRings"]


def compute_features(smiles):
    """Return the feature vector (8 descriptors + 2048 FCFP6 bits) or None."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    phys = np.array([
        Descriptors.MolLogP(mol),                 # ALogP (Crippen logP)
        Descriptors.MolWt(mol),                   # molecular weight
        Descriptors.NumHDonors(mol),              # H-bond donors
        Descriptors.NumHAcceptors(mol),           # H-bond acceptors
        Descriptors.NumRotatableBonds(mol),       # rotatable bonds
        mol.GetNumHeavyAtoms(),                    # number of (heavy) atoms
        rdMolDescriptors.CalcNumRings(mol),        # number of rings
        rdMolDescriptors.CalcNumAromaticRings(mol) # number of aromatic rings
    ], dtype=float)
    fp = np.zeros((FP_BITS,), dtype=float)
    bitvect = _fp_gen.GetFingerprint(mol)
    for i in bitvect.GetOnBits():
        fp[i] = 1.0
    return np.concatenate([phys, fp])


def featurise_many(smiles_list, labels):
    """Compute features for a list, dropping molecules that fail to parse."""
    X, y = [], []
    for smi, lab in zip(smiles_list, labels):
        feats = compute_features(smi)
        if feats is not None:
            X.append(feats)
            y.append(lab)
    return np.array(X), np.array(y)


# ---------------------------------------------------------------------------
# Data loading  (real file if present, else a clearly-labelled synthetic set)
# ---------------------------------------------------------------------------
def load_dataset():
    """Return (smiles_list, window_values).

    Uses the paper's data at DATA_PATH if available, otherwise a synthetic
    stand-in so the pipeline is runnable.
    """
    if os.path.exists(DATA_PATH):
        sep = "\t" if DATA_PATH.endswith(".tsv") else ","
        df = pd.read_csv(DATA_PATH, sep=sep)
        missing = [c for c in (SMILES_COL, A1_COL, A2A_COL) if c not in df.columns]
        if missing:
            raise ValueError(f"{DATA_PATH} is missing column(s): {missing}. "
                             f"Edit SMILES_COL / A1_COL / A2A_COL to match.")
        # the selectivity-window needs BOTH affinities, so keep only compounds
        # measured on A1 *and* A2A (this drops the single-receptor rows and
        # leaves the paper's training set: A1/A2A dataset + semi-selective).
        df = df.dropna(subset=[SMILES_COL, A1_COL, A2A_COL])
        df = df.drop_duplicates(subset=[SMILES_COL])
        window = (df[A1_COL] - df[A2A_COL]).to_numpy()    # selectivity-window
        print(f"Loaded {len(df)} dual-measured compounds from {DATA_PATH} "
              f"({int((window>=A1_SELECTIVE_THRESHOLD).sum())} A1-selective, "
              f"{int((window<=-2).sum())} A2A-selective).")
        return df[SMILES_COL].tolist(), window

    warnings.warn(
        f"\n*** {DATA_PATH} not found - using SYNTHETIC training data. ***\n"
        "    The ML pipeline is real, but the numbers are meaningless until\n"
        "    you drop in the paper's Additional file 1 and re-run training.\n",
        stacklevel=2)
    return _make_synthetic_dataset()


def _make_synthetic_dataset(n=600, seed=0):
    """Generate random valid molecules with a synthetic selectivity-window.

    The label is an ARBITRARY smooth function of a few descriptors so XGBoost
    has something learnable; it has nothing to do with real A1/A2A activity.
    """
    rng = random.Random(seed)
    # SELFIES uses uppercase atom symbols only; aromaticity is derived on decode
    alphabet = ["[C]", "[=C]", "[N]", "[=N]", "[O]", "[=O]",
                "[S]", "[F]", "[Cl]", "[Ring1]", "[Ring2]", "[Branch1]"]
    smiles_list, labels = [], []
    while len(smiles_list) < n:
        tokens = [rng.choice(alphabet) for _ in range(rng.randint(5, 25))]
        smi = sf.decoder("".join(tokens))
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumHeavyAtoms() < 3:
            continue
        n_n = sum(a.GetSymbol() == "N" for a in mol.GetAtoms())
        n_o = sum(a.GetSymbol() == "O" for a in mol.GetAtoms())
        n_ar = rdMolDescriptors.CalcNumAromaticRings(mol)
        logp = Descriptors.MolLogP(mol)
        window = (2.0 * np.tanh(0.5 * (n_n - n_o))
                  + 1.0 * np.tanh(n_ar - 1)
                  + 0.4 * (logp - 2.0)
                  + rng.gauss(0, 0.3))
        smiles_list.append(Chem.MolToSmiles(mol))
        labels.append(window)
    return smiles_list, np.array(labels)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _murcko_scaffold(smiles):
    """Bemis-Murcko scaffold SMILES, used to group analogues into the same CV
    fold (a proxy for the paper's chemical-cluster folds)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or smiles
    except Exception:
        return smiles


def cross_validate(smiles_list, X, y):
    """Scaffold-grouped 5-fold CV; report ROC for the A1- and A2A-selective
    classes exactly as the paper does (threshold +/-2 on the window)."""
    groups = np.array([_murcko_scaffold(s) for s in smiles_list])
    gkf = GroupKFold(n_splits=5)
    a1, a2a = [], []
    for tr, te in gkf.split(X, y, groups):
        m = xgb.XGBRegressor(**XGB_PARAMS)
        m.fit(X[tr], y[tr])
        p, t = m.predict(X[te]), y[te]
        if (t >= 2).any() and (t < 2).any():
            a1.append(roc_auc_score(t >= 2, p))           # A1-selective
        if (t <= -2).any() and (t > -2).any():
            a2a.append(roc_auc_score(t <= -2, -p))        # A2A-selective
    print("Scaffold-grouped 5-fold CV (compare to paper 0.88 / 0.80):")
    print(f"  ROC A1AR-selective  = {np.mean(a1):.2f} +/- {np.std(a1):.2f}")
    print(f"  ROC A2AAR-selective = {np.mean(a2a):.2f} +/- {np.std(a2a):.2f}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(save=True, validate=True):
    """Train the selectivity-window regressor and (optionally) save it.

    Following the paper, the FINAL model is fitted on ALL compounds; the
    cross-validation above is only to report honest predictive performance.
    """
    smiles_list, window = load_dataset()
    # keep SMILES and labels aligned with the rows that featurise successfully
    feats = [(s, compute_features(s), w) for s, w in zip(smiles_list, window)]
    feats = [(s, f, w) for (s, f, w) in feats if f is not None]
    smiles_ok = [s for (s, f, w) in feats]
    X = np.array([f for (s, f, w) in feats])
    y = np.array([w for (s, f, w) in feats])
    print(f"Featurised {len(X)} molecules -> {X.shape[1]} features each.")

    if validate:
        cross_validate(smiles_ok, X, y)

    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X, y)                       # final model uses all data
    if save:
        model.save_model(MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")
    return model


# ---------------------------------------------------------------------------
# Prediction API used by the optimiser
# ---------------------------------------------------------------------------
_model = None


def _get_model():
    """Load the saved model, training one on first use if none exists."""
    global _model
    if _model is None:
        _model = xgb.XGBRegressor(**XGB_PARAMS)
        if os.path.exists(MODEL_PATH):
            _model.load_model(MODEL_PATH)
        else:
            warnings.warn("No saved model found - training one now.", stacklevel=2)
            _model = train_model(save=True)
    return _model


def predict_selectivity(smiles):
    """Predicted A1/A2A selectivity-window for a SMILES (higher = more A1-selective).

    Invalid molecules get a strongly A2A-selective score so the optimiser
    treats them as undesirable.
    """
    feats = compute_features(smiles)
    if feats is None:
        return -10.0
    model = _get_model()
    return float(model.predict(feats.reshape(1, -1))[0])


if __name__ == "__main__":
    train_model(save=True)
