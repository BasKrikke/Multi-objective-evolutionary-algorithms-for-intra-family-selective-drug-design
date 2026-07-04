"""
docking_selectivity.py  -  ALTERNATIVE objective 1: selectivity from docking.

The default objective 1 is the QSAR selectivity-window *model* (selectivity_model.py).
This module is an alternative: dock the molecule into the TARGET receptor and one
or more OFF-TARGET receptors with AutoDock Vina, then turn the binding-energy
differences into a single selectivity score on the SAME scale and sign convention
as the model (positive = target-selective; ~+2 corresponds to ~100-fold), so it
drops into the optimiser without changing anything downstream.

Select it with `Config.selectivity_mode = "docking"` in molecule_moea.py. The
model route is preserved and remains the default.

----------------------------------------------------------------------------
Turning several affinities into ONE selectivity number (and trusting Vina only
as far as it deserves)
----------------------------------------------------------------------------
Vina reports a binding free energy dG in kcal/mol (more negative = stronger).
We convert each dG to a pseudo-pActivity on the model's scale via the
thermodynamic relation  pA = -dG / (2.303 RT) ~ -dG / 1.366  (298 K), so one
"log unit" of selectivity ~ 1.366 kcal/mol and the paper's +2 (100-fold)
threshold keeps its meaning.

Per off-target i:   window_i = pA(target) - pA(off_i) = (dG_off_i - dG_target)/1.366
Combined:           min over off-targets ("worst-case", default) or their mean.

Vina is an IMPERFECT, noisy estimator of real affinity. Four safeguards:

1. Difference, not absolute.  We never trust an absolute Vina number as an
   affinity; we only use the DIFFERENCE between two receptors scored by the SAME
   function, which cancels much of Vina's systematic, molecule-specific bias.
   This is exactly the regime where docking is most reliable.
2. Noise dead-zone (soft-threshold).  Differences smaller than a noise margin
   (~Vina's error, expressed in log units) are shrunk toward zero, so a window
   that is within docking noise is reported as "dual / not selective" rather than
   over-interpreted.  window <- sign(window) * max(0, |window| - NOISE_MARGIN).
3. Must actually bind the target.  A molecule cannot be meaningfully
   "target-selective" if it does not bind the target at all, so if the target's
   best energy is weaker than TARGET_BIND_THRESHOLD the score is penalised.
4. Failures are penalised.  If a molecule can't be embedded/prepared/docked in
   any receptor, it gets the non-selective penalty (treated as undesirable).

----------------------------------------------------------------------------
Receptor preparation (do this ONCE per receptor, outside the loop)
----------------------------------------------------------------------------
Each receptor needs a rigid PDBQT + a search box, prepared exactly like the A1
receptor (see prepare_a1_receptor.py).  For comparability with the paper, use the
same structures: A1AR = 5UEN (already prepared as receptor.pdbqt), A2AAR = 5OLZ.
Prepare 5OLZ with the same script (swap PDB_ID / chain), then fill in its file
name, box centre and box size in RECEPTORS below.  Add A2B / A3 entries for
whole-family selectivity.  Validate each by re-docking its native ligand.

WARNING: this docks the molecule into EVERY receptor on EVERY evaluation, so it
is even slower than the single-receptor binding filter (k receptors ~ k x the
cost).  Best used with a modest budget, or to re-score a finished Pareto front.
When selectivity_mode == "docking" you normally do NOT also need
Config.use_binding_filter (safeguard 3 already requires target binding).
"""

import os
import math

import binding_filter   # reuse its ligand prep + Vina plumbing (no changes to it)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# The FIRST entry is the TARGET; every later entry is an off-target.  Each needs
# a prepared rigid PDBQT and the search box (centre + size), just like the A1
# receptor in binding_filter.py.
RECEPTORS = [
    {"name": "A1",  "pdbqt": "receptor.pdbqt",        # 5UEN, the target (already prepared)
     "center": (55.969, 58.897, 143.624), "size": (33.3, 29.0, 30.8)},
    {"name": "A2A", "pdbqt": "receptor_A2A.pdbqt",    # 2YDV (A2A + agonist NECA), box on NEC
     "center": (32.03, 8.705, -16.1), "size": (23.0, 30.0, 28.0)},
    {"name": "A3",  "pdbqt": "receptor_A3.pdbqt",     # 9EBH (A3 + adenosine), chain R, box on ADN
     "center": (116.857, 128.227, 90.399), "size": (25.5, 22.4, 28.6)},
]

# thermodynamic conversion: 2.303 * R * T at 298 K ~ 1.366 kcal/mol per log unit
KCAL_PER_LOG = 1.3642

# a molecule must bind the TARGET at least this well (kcal/mol) to count as
# selective; weaker target binding -> penalised (you can't be selective for a
# receptor you don't bind).
TARGET_BIND_THRESHOLD = -7.0

# Vina noise: windows within this many log units are treated as 0 (dual binder).
# ~1 log unit ~ 1.37 kcal/mol, roughly Vina's typical error.
NOISE_MARGIN_LOG = 0.3

# combine multiple off-targets: "worst" (min window; conservative, "selective
# over the WHOLE family") or "mean".
COMBINE = "mean"

# Vina search settings (kept in step with binding_filter)
EXHAUSTIVENESS = 8
N_POSES        = 8

# score for molecules that don't bind the target or can't be docked
NON_SELECTIVE_PENALTY = -10.0


# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------
_engines = {}        # pdbqt path -> built Vina engine (maps depend on receptor+box)
_dock_cache = {}     # (smiles, pdbqt) -> best Vina score
_sel_cache = {}      # smiles -> unified selectivity score


# ---------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------
def is_available():
    """(ok, reason): are deps installed and all receptor files present?"""
    try:
        binding_filter._import_deps()
    except RuntimeError as e:
        return False, str(e)
    if len(RECEPTORS) < 2:
        return False, ("docking selectivity needs >= 2 receptors "
                       "(1 target + >= 1 off-target) in RECEPTORS.")
    missing = [r["pdbqt"] for r in RECEPTORS if not os.path.exists(r["pdbqt"])]
    if missing:
        return False, (f"missing receptor PDBQT file(s): {missing}. Prepare each "
                       "(see prepare_a1_receptor.py and this module's docstring) "
                       "and set its name/box in RECEPTORS.")
    return True, "ok"


def self_check():
    """Fail fast (with guidance) if docking selectivity is on but not ready."""
    ok, reason = is_available()
    if not ok:
        raise RuntimeError("docking selectivity is ON but not ready:\n  " + reason)
    print(f"[docking_selectivity] ready: target={RECEPTORS[0]['name']}, "
          f"off-targets={[r['name'] for r in RECEPTORS[1:]]}, combine={COMBINE}, "
          f"noise_margin={NOISE_MARGIN_LOG} log units "
          f"(~{NOISE_MARGIN_LOG * KCAL_PER_LOG:.1f} kcal/mol), "
          f"target binds when <= {TARGET_BIND_THRESHOLD} kcal/mol")


# ---------------------------------------------------------------------------
# Docking (one engine per receptor, reusing binding_filter's ligand prep)
# ---------------------------------------------------------------------------
def _engine(rec):
    """Build (once) and return the Vina engine for a receptor."""
    key = rec["pdbqt"]
    if key not in _engines:
        deps = binding_filter._import_deps()
        v = deps["Vina"](sf_name="vina", verbosity=0)
        v.set_receptor(rec["pdbqt"])
        with binding_filter._silence_c_stdio():
            v.compute_vina_maps(center=list(rec["center"]), box_size=list(rec["size"]))
        _engines[key] = v
    return _engines[key]


def _dock(smiles, rec):
    """Best Vina energy (kcal/mol) for `smiles` in receptor `rec`, or None."""
    ck = (smiles, rec["pdbqt"])
    if ck in _dock_cache:
        return _dock_cache[ck]
    score = None
    pdbqt = binding_filter._ligand_pdbqt(smiles)     # same 3D prep as the filter
    if pdbqt is not None:
        try:
            v = _engine(rec)
            with binding_filter._silence_c_stdio():
                v.set_ligand_from_string(pdbqt)
                v.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
                energies = v.energies(n_poses=1)     # row 0 = best pose
            score = float(energies[0][0])            # col 0 = total affinity
        except Exception:
            score = None
    _dock_cache[ck] = score
    return score


def dock_all(smiles):
    """Dock into every receptor; return {name: energy_or_None}."""
    return {r["name"]: _dock(smiles, r) for r in RECEPTORS}


# ---------------------------------------------------------------------------
# Unify the per-receptor energies into a single selectivity score
# ---------------------------------------------------------------------------
def _shrink(window):
    """Soft-threshold: pull `window` toward 0 by the noise margin (and clamp at
    0), so differences within docking noise don't read as selectivity."""
    return math.copysign(max(0.0, abs(window) - NOISE_MARGIN_LOG), window)


def selectivity_from_docking(smiles):
    """Single selectivity score from docking (higher = more target-selective).

    Same scale/sign as the model: positive = selective for RECEPTORS[0] (the
    target); ~+2 ~ 100-fold.  Returns NON_SELECTIVE_PENALTY for molecules that
    don't bind the target or can't be docked.
    """
    if smiles in _sel_cache:
        return _sel_cache[smiles]

    energies = dock_all(smiles)
    target = RECEPTORS[0]["name"]
    e_target = energies[target]

    if e_target is None or any(energies[r["name"]] is None for r in RECEPTORS[1:]):
        score = NON_SELECTIVE_PENALTY                 # couldn't dock somewhere
    elif e_target > TARGET_BIND_THRESHOLD:
        score = NON_SELECTIVE_PENALTY                 # doesn't really bind target
    else:
        pa_target = -e_target / KCAL_PER_LOG
        windows = []
        for r in RECEPTORS[1:]:
            pa_off = -energies[r["name"]] / KCAL_PER_LOG
            windows.append(_shrink(pa_target - pa_off))
        if not windows:
            score = 0.0
        elif COMBINE == "mean":
            score = sum(windows) / len(windows)
        else:                                         # "worst" = least selective off-target
            score = min(windows)

    _sel_cache[smiles] = score
    return score


if __name__ == "__main__":
    ok, reason = is_available()
    print("available:", ok, "-", reason)
    if ok:
        test = "c1ccc(cc1)Nc1nc(nc2c1ncn2C1CCCC1)N"   # an adenosine-like probe
        print("energies:", dock_all(test))
        print("selectivity_from_docking:", selectivity_from_docking(test))
