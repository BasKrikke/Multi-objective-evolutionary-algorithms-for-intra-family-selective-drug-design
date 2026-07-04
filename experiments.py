#!/usr/bin/env python3
"""
experiments.py - an easy-to-edit driver for running batches of experiments.

HOW TO USE
----------
1. Edit COMMON  (settings shared by every experiment).
2. Edit EXPERIMENTS  (one line per experiment: a name + the settings that differ).
3. Optionally raise REPEATS to run each experiment several times with different
   random seeds (good for averaging out noise).
4. Run it:    python experiments.py
   (do it inside tmux on the server so it survives a disconnect)

WHAT YOU GET   (everything lands in the ./runs/ folder next to molecule_moea.py)
-------------
  * <experiment>__<...>.json  - full run data (parameters, seeds, every molecule,
                                the Pareto front at each checkpoint, hypervolume)
  * <experiment>__<...>.png   - the Pareto-front chart for that run
  * experiment_summary_<timestamp>.csv - one row per run: best selectivity, best
                                quality, final hypervolume, runtime, etc.

Each experiment runs in isolation: Config is snapshotted and restored, the
representation backend is rebuilt, and a fresh archive is used, so one experiment
never leaks into the next.  A run that errors is logged and skipped; the batch
continues.
"""

import os
import csv
import time
import random
import traceback

import numpy as np

import molecule_moea as m
from molecule_moea import Config


# ===========================================================================
# 1) SETTINGS SHARED BY EVERY EXPERIMENT  -- edit freely
# ===========================================================================
COMMON = dict(
    selectivity_mode   = "model",     # "model" (QSAR, fast) or "docking" (slow)
    algorithm          = "nsga2",     # "nsga2" | "sms_emoa" | "moead"
    budget             = 2000,        # objective-function calls per run
    pop_size           = 100,
    print_every        = 200,
    use_binding_filter = False,       # True = Vina-dock every molecule (SLOW)
    seed_pool_size     = 1000,
)


# ===========================================================================
# 2) THE EXPERIMENTS  -- add / remove / edit lines freely
#    Each entry: a short name + a dict of Config settings that differ from COMMON.
#    Any Config field can be overridden here (representation, budget, algorithm,
#    memetic_jump_prob, molopt_temp, latent_mutation_sigma, max_cache_size, ...).
# ===========================================================================
EXPERIMENTS = [
    dict(name="selfies",        overrides=dict(representation="selfies")),
    dict(name="vae",            overrides=dict(representation="mol_opt")),
    dict(name="vae_memetic",    overrides=dict(representation="mol_opt_memetic",
                                               memetic_jump_prob=0.1)),

    # ---- examples you can switch on (binding filter + VAE, as you wanted) ----
    # dict(name="vae_bindingfilter",
    #      overrides=dict(representation="mol_opt", use_binding_filter=True,
    #                     budget=800)),                       # smaller: docking is slow
    # dict(name="memetic_bindingfilter",
    #      overrides=dict(representation="mol_opt_memetic", use_binding_filter=True,
    #                     budget=800, memetic_jump_prob=0.2)),
    # dict(name="selfies_smsemoa", overrides=dict(representation="selfies",
    #                                             algorithm="sms_emoa")),
]


# ===========================================================================
# 3) REPEATS  -- how many times to run each experiment (different seed each time)
# ===========================================================================
REPEATS   = 1
BASE_SEED = 0          # repeat r uses seed BASE_SEED + r


# ===========================================================================
#                  --- machinery below; no need to edit ---
# ===========================================================================
def _snapshot_config():
    """Capture every public Config field so we can restore it after a run."""
    return {k: getattr(Config, k) for k in dir(Config)
            if not k.startswith("_") and not callable(getattr(Config, k))}


def _restore_config(snap):
    for k, v in snap.items():
        setattr(Config, k, v)


def _apply(overrides):
    for k, v in overrides.items():
        if not hasattr(Config, k):
            print(f"  WARNING: Config has no field '{k}' - typo?  (skipping it)")
            continue
        setattr(Config, k, v)


def _reset_backend():
    """Force the representation backend to rebuild for the new Config."""
    m._BACKEND = None
    m._BACKEND_NAME = None


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    Config.random_seed = seed


def _run_summary(name, seed, tag, snaps, problem, runtime):
    front = snaps[-1][1] if snaps else []
    best_sel  = max((s for s, q, _ in front), default=float("nan"))
    best_qual = max((q for s, q, _ in front), default=float("nan"))
    return {
        "experiment":      name,
        "seed":            seed,
        "tag":             tag,
        "algorithm":       Config.algorithm,
        "representation":  Config.representation,
        "selectivity_mode": Config.selectivity_mode,
        "binding_filter":  Config.use_binding_filter,
        "budget":          Config.budget,
        "pop_size":        Config.pop_size,
        "n_calls":         getattr(problem, "n_calls", 0),
        "front_size":      len(front),
        "best_selectivity": round(best_sel, 4),
        "best_quality":     round(best_qual, 4),
        "final_hypervolume": m._hv2d(front),
        "runtime_seconds": round(runtime, 1),
    }


def main():
    runs_dir = m._runs_dir()
    summary_path = os.path.join(
        runs_dir, "experiment_summary_" + time.strftime("%Y%m%d-%H%M%S") + ".csv")
    rows = []

    total = len(EXPERIMENTS) * REPEATS
    done = 0
    t0 = time.time()
    print(f"Running {len(EXPERIMENTS)} experiment(s) x {REPEATS} repeat(s) "
          f"= {total} run(s).  Output -> {runs_dir}\n")

    for exp in EXPERIMENTS:
        name = exp["name"]
        for r in range(REPEATS):
            seed = BASE_SEED + r
            done += 1
            label = f"[{done}/{total}] {name}" + (f"  seed={seed}" if REPEATS > 1 else "")
            print("=" * 70)
            print(label)
            print("=" * 70)

            snap = _snapshot_config()
            try:
                _apply(COMMON)
                _apply(exp["overrides"])
                _seed_everything(seed)
                _reset_backend()

                algo = Config.algorithm
                tag = f"{name}_seed{seed}__" + m.run_tag(algo)

                snaps, start, problem, runtime = m.run(algo)

                m.save_run_data(snaps, start, problem, runtime,
                                algorithm_name=algo, tag=tag)
                m.plot_all_fronts(snaps, start,
                                  out_path=os.path.join(runs_dir, tag + ".png"),
                                  algorithm_name=algo)

                row = _run_summary(name, seed, tag, snaps, problem, runtime)
                rows.append(row)
                print(f"  -> best selectivity {row['best_selectivity']}, "
                      f"best quality {row['best_quality']}, "
                      f"HV {row['final_hypervolume']}, "
                      f"{row['runtime_seconds']}s\n")
            except Exception:
                print(f"  !! experiment '{name}' (seed {seed}) FAILED:")
                traceback.print_exc()
                print()
            finally:
                _restore_config(snap)
                _reset_backend()

            # write the summary after every run so partial results survive a crash
            if rows:
                with open(summary_path, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    dt = time.time() - t0
    print("=" * 70)
    print(f"All done in {dt/60:.1f} min.  {len(rows)}/{total} run(s) succeeded.")
    print(f"Summary: {summary_path}")
    if rows:
        print("\nname                 repr            sel    qual   HV")
        for row in rows:
            print(f"  {row['experiment']:<18} {row['representation']:<14} "
                  f"{row['best_selectivity']:<6} {row['best_quality']:<6} "
                  f"{row['final_hypervolume']}")


if __name__ == "__main__":
    main()
