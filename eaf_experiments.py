#!/usr/bin/env python3
"""
eaf_experiments.py  --  overnight batch runner for an Empirical Attainment
Function (EAF) study.

Runs each algorithm REPEATS times with different random seeds (everything else
identical), in the order NSGA-II -> SMS-EMOA -> MOEA/D, and writes everything to
a separate ./eaf/ folder with the algorithm + seed marked in every filename.

It imports your molecule_moea.py and only sets, per run, the algorithm + random
seed + pop_size + budget; all other settings (representation, selectivity_mode,
filters, ...) are taken from your molecule_moea.Config as uploaded.  Each run is
isolated (Config is snapshot/restored) and the results are written incrementally,
so the job is safe to leave in tmux and survives a crash or the Sunday reboot:
re-running simply SKIPS runs whose JSON already exists and continues.

Run it:   python eaf_experiments.py        (ideally inside tmux)
"""
import os
import csv
import glob
import json
import time
import traceback

import molecule_moea as m
# If you want a non-default representation backend that must self-register
# (e.g. cddd / moler), import it here so Config.representation can name it:
# import cddd_backend            # noqa
# import moler_backend           # noqa

# ============================ EDIT HERE ============================
POP_SIZE   = 50                               # << requested
BUDGET     = 1000                                 # << requested
REPEATS    = 30                                   # runs per algorithm (different seeds)
BASE_SEED  = 0                                    # seeds are BASE_SEED .. BASE_SEED+REPEATS-1
ALGORITHMS = ["nsga2", "sms_emoa", "moead"]       # run order (NSGA-II -> SMS-EMOA -> MOEA/D)

# Binding filter docks EVERY molecule with Vina.  A single 1000-budget run with it
# on can take many minutes to hours, so 60 runs will NOT finish overnight.  For an
# EAF the algorithm comparison is still valid on the model + quality objectives
# without it, so it is OFF by default.  Options:
#   False -> force OFF  (recommended for this 60-run study)
#   True  -> force ON   (only if you accept a multi-day runtime)
#   None  -> use whatever molecule_moea.Config.use_binding_filter says (True in your file)
USE_BINDING_FILTER = False

# Leave as None to use molecule_moea.Config.representation (your file: "mol_opt").
# Set a string (e.g. "selfies") to override it for the whole study.
REPRESENTATION = "selfies"

SAVE_PLOTS = False                                # per-run PNGs (not needed for EAF)
EAF_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eaf")
# ==================================================================


# ---- Config isolation -------------------------------------------------------
def _snapshot_config():
    return {k: getattr(m.Config, k) for k in vars(m.Config)
            if not k.startswith("__") and not callable(getattr(m.Config, k))}


def _restore_config(snap):
    for k, v in snap.items():
        setattr(m.Config, k, v)


def _seeds():
    return list(range(BASE_SEED, BASE_SEED + REPEATS))


def _tag(algo, seed):
    """Deterministic (no timestamp) so a resumed job can detect finished runs."""
    return f"eaf_{m.Config.representation}_{algo}_seed{seed:02d}"


# ---- per-run + consolidated outputs -----------------------------------------
def _write_front_csv(json_path):
    with open(json_path) as f:
        d = json.load(f)
    out = json_path[:-5] + "_front.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["selectivity", "quality", "smiles"])
        for pt in d.get("final_front", []):
            w.writerow([pt.get("selectivity"), pt.get("quality"), pt.get("smiles")])


def _rebuild_consolidated():
    """Rebuild the consolidated EAF tables from every per-run JSON on disk.
    Idempotent (safe to call after every run / on resume)."""
    all_rows, summary, per_algo = [], [], {}
    for p in sorted(glob.glob(os.path.join(EAF_DIR, "eaf_*_seed*.json"))):
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception:
            continue
        algo = d["meta"]["algorithm"]
        seed = d["seeds"]["random_seed"]
        front = d.get("final_front", [])
        snaps = d.get("snapshots", [])
        hv = snaps[-1]["hypervolume"] if snaps else None
        sels = [pt["selectivity"] for pt in front if pt.get("selectivity") is not None]
        quals = [pt["quality"] for pt in front if pt.get("quality") is not None]
        for i, pt in enumerate(front):
            row = [algo, seed, i, pt.get("selectivity"), pt.get("quality")]
            all_rows.append(row)
            per_algo.setdefault(algo, []).append([seed, i, pt.get("selectivity"),
                                                  pt.get("quality")])
        summary.append([algo, seed, d["meta"].get("n_calls"), len(front),
                        max(sels) if sels else None, max(quals) if quals else None,
                        hv, d["meta"].get("runtime_seconds")])

    # all algorithms together
    with open(os.path.join(EAF_DIR, "eaf_all_fronts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "run", "point", "selectivity", "quality"])
        w.writerows(all_rows)
    # one file per algorithm (each is the EAF input for that algorithm)
    for algo, rows in per_algo.items():
        with open(os.path.join(EAF_DIR, f"eaf_{algo}_fronts.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "point", "selectivity", "quality"])
            w.writerows(rows)
    # one-row-per-run summary
    with open(os.path.join(EAF_DIR, "eaf_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "seed", "n_calls", "front_size",
                    "best_selectivity", "best_quality", "final_hypervolume",
                    "runtime_seconds"])
        w.writerows(summary)


_README = """EAF data -- how to read it
==========================
Objectives: selectivity (MAXIMIZE) and quality (MAXIMIZE).  BOTH ARE MAXIMIZED.

Most EAF / attainment-surface tools (R 'eaf' package, Python 'eafpy') assume
MINIMIZATION.  To use them, NEGATE both objective columns (multiply by -1) so
that smaller = better.  Each (algorithm, seed) pair is ONE approximation set;
there are 20 sets per algorithm.

Files
-----
eaf_<repr>_<algo>_seed<NN>.json        full per-run record (meta, full Config,
                                       every snapshot, final front, full archive).
eaf_<repr>_<algo>_seed<NN>_front.csv   that single run's final Pareto front.
eaf_<algo>_fronts.csv                  all 20 seeds of one algorithm stacked;
                                       columns: run (=seed, one set), point,
                                       selectivity, quality.  <-- EAF input.
eaf_all_fronts.csv                     same, all algorithms (adds 'algorithm').
eaf_summary.csv                        one row per run: front size, best
                                       objectives, final hypervolume, runtime.
"""


def main():
    os.makedirs(EAF_DIR, exist_ok=True)
    with open(os.path.join(EAF_DIR, "README_EAF.txt"), "w") as f:
        f.write(_README)

    snap0 = _snapshot_config()
    # common settings applied to every run (everything else stays as your file)
    m.Config.pop_size = POP_SIZE
    m.Config.budget = BUDGET
    m.Config.stop_mode = "budget"
    if REPRESENTATION is not None:
        m.Config.representation = REPRESENTATION
    if USE_BINDING_FILTER is not None:
        m.Config.use_binding_filter = USE_BINDING_FILTER

    plan = [(a, s) for a in ALGORITHMS for s in _seeds()]   # algo-major order
    total = len(plan)
    print("=" * 70)
    print(f"EAF batch: {len(ALGORITHMS)} algorithms x {REPEATS} seeds = {total} runs")
    print(f"order: {' -> '.join(ALGORITHMS)}")
    print(f"pop_size={POP_SIZE}  budget={BUDGET}  representation={m.Config.representation}"
          f"  selectivity_mode={m.Config.selectivity_mode}"
          f"  binding_filter={m.Config.use_binding_filter}")
    print(f"output folder: {EAF_DIR}")
    print("=" * 70, flush=True)

    t0 = time.time()
    executed = 0
    for idx, (algo, seed) in enumerate(plan, 1):
        tag = _tag(algo, seed)
        out_json = os.path.join(EAF_DIR, tag + ".json")
        if os.path.exists(out_json):
            print(f"[{idx}/{total}] skip {tag} (already done)", flush=True)
            continue

        print(f"[{idx}/{total}] running {tag} ...", flush=True)
        m.Config.random_seed = seed
        # representation is constant across runs, so the cached backend is reused;
        # run() reseeds python+numpy RNG from Config.random_seed each call.
        try:
            snaps, start_pop, problem, runtime = m.run(algo)
            m.save_run_data(snaps, start_pop, problem, runtime,
                            algorithm_name=algo, tag=tag, out_dir=EAF_DIR)
            _write_front_csv(out_json)
            if SAVE_PLOTS:
                m.plot_all_fronts(snaps, start_pop,
                                  out_path=os.path.join(EAF_DIR, tag + ".png"),
                                  algorithm_name=algo)
            _rebuild_consolidated()
            executed += 1
            elapsed = time.time() - t0
            per = elapsed / executed
            remaining = per * (total - idx)
            print(f"    done in {runtime:.1f}s | elapsed {elapsed/60:.1f} min "
                  f"| ~{remaining/60:.1f} min left ({per:.1f}s/run)", flush=True)
        except Exception as e:
            with open(os.path.join(EAF_DIR, "eaf_errors.log"), "a") as f:
                f.write(f"{tag}: {e}\n{traceback.format_exc()}\n\n")
            print(f"    FAILED {tag}: {e}  (logged to eaf/eaf_errors.log, continuing)",
                  flush=True)

    _restore_config(snap0)
    _rebuild_consolidated()
    print("=" * 70)
    print(f"EAF batch complete: {executed} new run(s) this session. "
          f"Total wall time {(time.time()-t0)/60:.1f} min.")
    print(f"Consolidated tables + README in {EAF_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
