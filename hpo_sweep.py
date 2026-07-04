#!/usr/bin/env python3
"""
hpo_sweep.py  --  full-factorial grid sweep over  pop_size x latent_mutation_sigma
for one algorithm + the MoLeR representation, scored by hypervolume.

Why a homegrown grid (not irace/Optuna): two parameters, a deliberately small
grid, every cell evaluated -- the racing/surrogate machinery of a tuning package
buys nothing here and a transparent grid is easier to defend and gives a clean
HV heatmap.

DESIGN (from the calibration runs):
  * COMMON RANDOM NUMBERS: the SAME seed set is used in every cell, so the
    comparison between cells is paired and most of the ~5% seed-noise cancels.
  * Fixed BUDGET (total objective calls) for every cell, regardless of pop_size,
    so larger populations simply trade generations for breadth -- a fair compare.
  * Hypervolume via molecule_moea._hv2d (fixed reference -3.0, 0.0), identical to
    your runs.

RECOMMENDED WORKFLOW (coarse -> fine -> validate), driven by editing the block
below and re-running (results are resumable, and each BUDGET writes its own file):
  1. COARSE: wide geometric grid, ~5 common seeds, a SEARCH budget (e.g. 1500).
  2. FINE:   narrow POP_SIZES/SIGMAS around the best coarse cell (overlap it),
             re-run -- new cells are added, finished ones skipped.
  3. VALIDATE: re-run just the winning cell(s) at the FULL report budget (e.g.
             3000) with a HELD-OUT seed set (e.g. 41..45) -- confirms the choice
             wasn't overfit to the tuning seeds.  A different BUDGET / seed set
             lands in a separate CSV, so nothing collides.

Run in the moler env:   python hpo_sweep.py
Resumable: re-running skips any (pop_size, sigma, seed) already in the CSV.

NOTE on accounting: seeding does not count toward BUDGET in this project (its
standard convention), so larger populations get marginally more "free" seed
evaluations -- consistent with every other run you report, but worth stating.
"""
import os
import csv
import math
import statistics

import molecule_moea as m
import moler_backend  # noqa: F401  registers the moler backend (no TF until used)


# ======================================================================
# EDIT HERE
# ======================================================================
REPRESENTATION        = "moler"
ALGORITHM             = "nsga2"            # sweep one algorithm at a time

POP_SIZES             = [5, 10, 25]      # geometric-ish, brackets current 50
SIGMAS                = [0.125, 0.25, 0.5]   # geometric x2 around current 0.5
SEEDS                 = [31, 32, 33, 34, 35]   # COMMON across all cells

BUDGET                = 1000               # SEARCH budget; validate winner at 3000
POP_SIZE_NOTE         = "fixed total calls per cell"

USE_BINDING_FILTER    = False
SELECTIVITY_MODE      = "model"
MOLER_MODEL_DIR       = "~/moler_model"

MAKE_HEATMAP          = True               # needs matplotlib; skipped if absent
OUT_DIR               = "hpo"
# ======================================================================


_CFG_ATTRS = ("representation", "algorithm", "pop_size", "budget", "print_every",
              "random_seed", "stop_mode", "use_binding_filter", "selectivity_mode",
              "moler_model_dir", "latent_mutation_sigma")


def _snapshot_config():
    return {a: getattr(m.Config, a) for a in _CFG_ATTRS if hasattr(m.Config, a)}


def _restore_config(snap):
    for a, v in snap.items():
        setattr(m.Config, a, v)
    m._BACKEND = None              # drop the swept-sigma backend; rebuild on demand


def _fmt_sig(s):
    return f"{s:g}"


def _apply_common():
    m.Config.representation     = REPRESENTATION
    m.Config.stop_mode          = "budget"
    m.Config.use_binding_filter = USE_BINDING_FILTER
    m.Config.selectivity_mode   = SELECTIVITY_MODE
    m.Config.budget             = BUDGET
    m.Config.print_every        = BUDGET          # quiet: only the final front
    if hasattr(m.Config, "moler_model_dir"):
        m.Config.moler_model_dir = MOLER_MODEL_DIR


def _front_stats(front):
    hv = m._hv2d(front)
    sels = [s for s, q, _ in front if s is not None]
    quals = [q for s, q, _ in front if q is not None]
    return (hv, len(front),
            max(sels) if sels else float("nan"),
            max(quals) if quals else float("nan"))


def _present_keys(path):
    """Set of (pop, sigma, seed) already in the CSV, as formatted strings."""
    keys = set()
    if not os.path.exists(path):
        return keys
    try:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                keys.add((r["pop_size"], r["sigma"], r["seed"]))
    except Exception:
        pass
    return keys


def _read_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    try:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    except Exception:
        pass
    return rows


# ------------------------------------------------------------------ sweep
def run_sweep(out_dir):
    path = os.path.join(out_dir, f"hpo_{REPRESENTATION}_{ALGORITHM}_b{BUDGET}.csv")
    done = _present_keys(path)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["pop_size", "sigma", "seed", "hypervolume", "n_front",
                        "best_selectivity", "best_quality", "runtime_seconds"])
        for pop in POP_SIZES:
            for sig in SIGMAS:
                # set the cell's sigma ONCE and force a backend rebuild so the new
                # sigma actually takes effect (backend() won't rebuild on its own).
                _apply_common()
                m.Config.algorithm            = ALGORITHM
                m.Config.pop_size             = pop
                m.Config.latent_mutation_sigma = sig
                m._BACKEND = None
                cell = f"pop{pop}/sigma{_fmt_sig(sig)}"
                print(f"\n{'='*64}\nCELL {cell}\n{'='*64}")
                for seed in SEEDS:
                    key = (str(pop), _fmt_sig(sig), str(seed))
                    if key in done:
                        print(f"[{cell}] seed {seed} already done -- skipping.")
                        continue
                    m.Config.random_seed = seed
                    print(f"[{cell}] seed {seed}: running to budget {BUDGET} ...")
                    try:
                        _, _, problem, runtime = m.run(ALGORITHM)
                    except Exception as e:
                        print(f"[{cell}] seed {seed} FAILED: {e!r}")
                        continue
                    hv, nf, bs, bq = _front_stats(m.current_pareto_front(problem))
                    w.writerow([pop, _fmt_sig(sig), seed, hv, nf,
                                round(bs, 4), round(bq, 4), round(runtime, 2)])
                    fh.flush()
                    print(f"[{cell}] seed {seed}: HV={hv:.5f}  front={nf}  "
                          f"sel={bs:.2f}  ({m.fmt_hms(runtime)})")
                summarize(out_dir, path)            # refresh after every cell
    print(f"\n[sweep] raw results: {path}")
    return path


# -------------------------------------------------------------- aggregate
def _aggregate(path):
    """(pop, sigma) -> dict of aggregated stats, from the raw CSV."""
    cells = {}
    for r in _read_rows(path):
        k = (int(r["pop_size"]), float(r["sigma"]))
        cells.setdefault(k, {"hv": [], "sel": []})
        try:
            cells[k]["hv"].append(float(r["hypervolume"]))
            cells[k]["sel"].append(float(r["best_selectivity"]))
        except Exception:
            pass
    agg = {}
    for k, d in cells.items():
        hv = d["hv"]
        if not hv:
            continue
        agg[k] = {
            "n": len(hv),
            "hv_mean": statistics.mean(hv),
            "hv_std": statistics.stdev(hv) if len(hv) > 1 else 0.0,
            "hv_median": statistics.median(hv),
            "sel_mean": statistics.mean(d["sel"]) if d["sel"] else float("nan"),
        }
    return agg


def summarize(out_dir, raw_path):
    agg = _aggregate(raw_path)
    if not agg:
        return
    base = f"hpo_{REPRESENTATION}_{ALGORITHM}_b{BUDGET}"
    # summary CSV (heatmap-ready), sorted by mean HV
    csv_path = os.path.join(out_dir, base + "_summary.csv")
    ordered = sorted(agg.items(), key=lambda kv: kv[1]["hv_mean"], reverse=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pop_size", "sigma", "n_seeds", "hv_mean", "hv_std",
                    "hv_median", "best_sel_mean"])
        for (pop, sig), s in sorted(ordered, key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow([pop, _fmt_sig(sig), s["n"], round(s["hv_mean"], 5),
                        round(s["hv_std"], 5), round(s["hv_median"], 5),
                        round(s["sel_mean"], 4)])
    # txt summary with ranking + caveats
    (bp, bsig), best = ordered[0]
    lines = ["=" * 64,
             f"HPO SWEEP SUMMARY  ({REPRESENTATION} / {ALGORITHM}, budget {BUDGET})",
             "=" * 64,
             f"grid: pop_size {POP_SIZES}  x  sigma {SIGMAS}   "
             f"({len(SEEDS)} common seeds {SEEDS})",
             "",
             "top cells by mean hypervolume:"]
    for (pop, sig), s in ordered[:5]:
        lines.append(f"  pop={pop:<4} sigma={_fmt_sig(sig):<5}  "
                     f"HV {s['hv_mean']:.4f} +/- {s['hv_std']:.4f}  "
                     f"(median {s['hv_median']:.4f}, n={s['n']}, "
                     f"mean best-sel {s['sel_mean']:.2f})")
    lines += ["",
              f"best mean: pop={bp}, sigma={_fmt_sig(bsig)}  "
              f"(HV {best['hv_mean']:.4f})",
              "",
              "CAVEATS before trusting the winner:",
              " * seed noise here is ~5% of HV (~0.2 abs); cells within that of each",
              "   other are tied -- treat the result as a REGION, not a single cell.",
              " * confirm the winner on HELD-OUT seeds at the full report budget",
              "   before quoting any improvement (re-run with new SEEDS + BUDGET=3000).",
              " * if the best cell sits on a grid EDGE, extend the grid that way.",
              " * paired test across the common seeds (Wilcoxon signed-rank) is the",
              "   right significance check, not a two-sample t-test."]
    with open(os.path.join(out_dir, base + "_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    if MAKE_HEATMAP:
        _heatmap(out_dir, base, agg)


def _heatmap(out_dir, base, agg):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"[heatmap] skipped (matplotlib unavailable: {e!r})")
        return
    pops = sorted({k[0] for k in agg})
    sigs = sorted({k[1] for k in agg})
    grid = np.full((len(pops), len(sigs)), np.nan)
    for (pop, sig), s in agg.items():
        grid[pops.index(pop), sigs.index(sig)] = s["hv_mean"]
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(sigs), 1.6 + 1.0 * len(pops)))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(sigs))); ax.set_xticklabels([_fmt_sig(s) for s in sigs])
    ax.set_yticks(range(len(pops))); ax.set_yticklabels(pops)
    ax.set_xlabel("latent_mutation_sigma"); ax.set_ylabel("pop_size")
    ax.set_title(f"mean HV  ({ALGORITHM}, budget {BUDGET}, n={len(SEEDS)} seeds)")
    for i in range(len(pops)):
        for j in range(len(sigs)):
            if not math.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        color="w", fontsize=9)
    fig.colorbar(im, ax=ax, label="mean hypervolume")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, base + "_heatmap.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = OUT_DIR if os.path.isabs(OUT_DIR) else os.path.join(script_dir, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    n_cells = len(POP_SIZES) * len(SIGMAS)
    total = n_cells * len(SEEDS) * BUDGET
    print(f"HPO plan: {n_cells} cells x {len(SEEDS)} seeds x {BUDGET} budget "
          f"= ~{total} objective calls.")
    print(f"At ~0.5s/call (MoLeR, observed) that's ~{total*0.5/3600:.1f}h.\n")

    snap = _snapshot_config()
    try:
        run_sweep(out_dir)
    finally:
        _restore_config(snap)
    print(f"\nAll HPO output in: {out_dir}")


if __name__ == "__main__":
    main()
