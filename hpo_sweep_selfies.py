#!/usr/bin/env python3
"""
hpo_sweep_selfies.py  --  detailed grid sweep over  pop_size x mutations-per-offspring
for ALL THREE algorithms, SELFIES representation, scored by hypervolume.

Second axis -- why "mutations per offspring" (K):
  SELFIES has no latent_mutation_sigma; its in-run mutation applies ONE
  random_mutation per offspring (SelfiesBackend.mutate).  The honest analog of
  MoLeR's sigma (mutation STEP SIZE = how far the child moves from the parent) is
  how many token edits we apply, so we sweep K = number of sequential
  random_mutation calls.  K=1 is exactly the current behaviour.  This is done with
  a small, reversible monkeypatch of SelfiesBackend.mutate -- molecule_moea.py is
  not modified on disk.  (Mutation PROBABILITY stays at its default 0.9.)

Budget -- SELFIES is ~30x cheaper per call than MoLeR (no neural decode), so all
three algorithms + a 4x4 grid + 5 common seeds fit comfortably under 2 h at a
search budget of 1200.  A startup timing probe measures the real per-call cost
and prints a projected total, warning if it would exceed TIME_BUDGET_H, so you
can trim before committing.  Validate the winning region at a larger budget later.

COMMON RANDOM NUMBERS: the same seed set in every cell (and across algorithms),
so comparisons are paired and most seed noise cancels.  Fixed BUDGET per cell
regardless of pop_size = a fair compare.  Hypervolume via molecule_moea._hv2d
(fixed reference -3.0, 0.0), identical to your runs.

Run in the selfies env:   python hpo_sweep_selfies.py
Resumable: re-running skips any (pop_size, K, seed) already in each algo's CSV.
"""
import os
import csv
import io
import time
import math
import contextlib
import statistics

import molecule_moea as m


# ======================================================================
# EDIT HERE
# ======================================================================
REPRESENTATION     = "selfies"
ALGORITHMS         = ["nsga2", "sms_emoa", "moead"]

POP_SIZES          = [20, 40, 80, 160]     # geometric x2
K_MUTATIONS        = [1, 2, 3, 4]          # edits per offspring (the "step size")
SEEDS              = list(range(31, 46))   # 15 common seeds: SELFIES is cheap and
                                           # noisy (CV ~8-13%), so 5 was too few

BUDGET             = 1200                  # search budget; run the SELFIES budget
                                           # knee first (tuning_diagnostics.py with
                                           # REPRESENTATION='selfies') -- it was
                                           # never calibrated, and may sit too low
USE_BINDING_FILTER = False
SELECTIVITY_MODE   = "model"

TIME_BUDGET_H      = 2.0                    # warn if the probe projects beyond this
PER_CALL_GUESS_S   = 0.02                  # only for the pre-probe estimate
MAKE_HEATMAP       = True
OUT_DIR            = "hpo_selfies"
# ======================================================================


_K = [1]   # live mutations-per-offspring, read by the patched mutate each call


def _run_quiet(algo):
    """Run the EA with run()'s own stdout (the per-run settings dump and the
    budget/runtime banners) suppressed, so 240+ runs don't clog the terminal.
    Exceptions still propagate; we print our own one-line status per seed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return m.run(algo)


def _install_mutation_patch():
    """Replace SelfiesBackend.mutate with one that applies _K[0] sequential edits.
    Returns the original so it can be restored.  K=1 reproduces the original."""
    orig = m.SelfiesBackend.mutate

    def _mutate_k(self, genotype, accept=None):
        g = genotype
        for _ in range(max(1, _K[0])):
            g = m.random_mutation(g)          # uses Config.op_weights by default
        return g

    m.SelfiesBackend.mutate = _mutate_k
    return orig


_CFG_ATTRS = ("representation", "algorithm", "pop_size", "budget", "print_every",
              "random_seed", "stop_mode", "use_binding_filter", "selectivity_mode")


def _snapshot_config():
    return {a: getattr(m.Config, a) for a in _CFG_ATTRS if hasattr(m.Config, a)}


def _restore_config(snap):
    for a, v in snap.items():
        setattr(m.Config, a, v)
    m._BACKEND = None


def _apply_common():
    m.Config.representation     = REPRESENTATION
    m.Config.stop_mode          = "budget"
    m.Config.use_binding_filter = USE_BINDING_FILTER
    m.Config.selectivity_mode   = SELECTIVITY_MODE
    m.Config.budget             = BUDGET
    m.Config.print_every        = BUDGET          # quiet: only the final front


def _front_stats(front):
    hv = m._hv2d(front)
    sels = [s for s, q, _ in front if s is not None]
    quals = [q for s, q, _ in front if q is not None]
    return (hv, len(front),
            max(sels) if sels else float("nan"),
            max(quals) if quals else float("nan"))


def _present_keys(path):
    keys = set()
    if os.path.exists(path):
        try:
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    keys.add((r["pop_size"], r["K"], r["seed"]))
        except Exception:
            pass
    return keys


def _read_rows(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))
    except Exception:
        return []


# ------------------------------------------------------------------ sweep
def run_sweep(out_dir, algo):
    path = os.path.join(out_dir, f"hpo_selfies_{algo}_b{BUDGET}.csv")
    done = _present_keys(path)
    new = not os.path.exists(path)
    print(f"\n{'#'*64}\n# {algo}  ->  {path}\n{'#'*64}")
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["pop_size", "K", "seed", "hypervolume", "n_front",
                        "best_selectivity", "best_quality", "runtime_seconds"])
        for pop in POP_SIZES:
            for k in K_MUTATIONS:
                _apply_common()
                m.Config.algorithm = algo
                m.Config.pop_size  = pop
                _K[0] = k                          # live; patched mutate reads it
                cell = f"pop{pop}/K{k}"
                print(f"\n=== CELL {cell} [{algo}] ===")
                for seed in SEEDS:
                    key = (str(pop), str(k), str(seed))
                    if key in done:
                        print(f"[{cell}] seed {seed} already done -- skipping.")
                        continue
                    m.Config.random_seed = seed
                    try:
                        _, _, problem, runtime = _run_quiet(algo)
                    except Exception as e:
                        print(f"[{cell}] seed {seed} FAILED: {e!r}")
                        continue
                    hv, nf, bs, bq = _front_stats(m.current_pareto_front(problem))
                    w.writerow([pop, k, seed, hv, nf, round(bs, 4), round(bq, 4),
                                round(runtime, 2)])
                    fh.flush()
                    print(f"[{cell}] seed {seed}: HV={hv:.5f} front={nf} "
                          f"sel={bs:.2f} ({m.fmt_hms(runtime)})")
                summarize(out_dir, algo, path)     # refresh after each cell
    print(f"[{algo}] raw results: {path}")


# -------------------------------------------------------------- aggregate
def _aggregate(path):
    cells = {}
    for r in _read_rows(path):
        key = (int(r["pop_size"]), int(r["K"]))
        cells.setdefault(key, {"hv": [], "sel": []})
        try:
            cells[key]["hv"].append(float(r["hypervolume"]))
            cells[key]["sel"].append(float(r["best_selectivity"]))
        except Exception:
            pass
    agg = {}
    for key, d in cells.items():
        if d["hv"]:
            agg[key] = {"n": len(d["hv"]),
                        "hv_mean": statistics.mean(d["hv"]),
                        "hv_std": statistics.stdev(d["hv"]) if len(d["hv"]) > 1 else 0.0,
                        "hv_median": statistics.median(d["hv"]),
                        "sel_mean": statistics.mean(d["sel"]) if d["sel"] else float("nan")}
    return agg


def summarize(out_dir, algo, raw_path):
    agg = _aggregate(raw_path)
    if not agg:
        return
    base = f"hpo_selfies_{algo}_b{BUDGET}"
    ordered = sorted(agg.items(), key=lambda kv: kv[1]["hv_mean"], reverse=True)
    with open(os.path.join(out_dir, base + "_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pop_size", "K", "n_seeds", "hv_mean", "hv_std",
                    "hv_median", "best_sel_mean"])
        for (pop, k), s in sorted(ordered, key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow([pop, k, s["n"], round(s["hv_mean"], 5), round(s["hv_std"], 5),
                        round(s["hv_median"], 5), round(s["sel_mean"], 4)])
    (bp, bk), best = ordered[0]
    lines = ["=" * 64,
             f"HPO SWEEP SUMMARY  (selfies / {algo}, budget {BUDGET})", "=" * 64,
             f"grid: pop_size {POP_SIZES}  x  K {K_MUTATIONS}   "
             f"({len(SEEDS)} common seeds {SEEDS})",
             "", "top cells by mean hypervolume:"]
    for (pop, k), s in ordered[:5]:
        lines.append(f"  pop={pop:<4} K={k}  HV {s['hv_mean']:.4f} +/- {s['hv_std']:.4f}"
                     f"  (median {s['hv_median']:.4f}, n={s['n']}, "
                     f"mean best-sel {s['sel_mean']:.2f})")
    lines += ["", f"best mean: pop={bp}, K={bk}  (HV {best['hv_mean']:.4f})", "",
              "CAVEATS: treat the result as a REGION (cells within ~1 std are tied);",
              "confirm the winner on held-out seeds at a larger budget; if the best",
              "cell is on a grid edge, extend the grid; use a paired Wilcoxon test."]
    with open(os.path.join(out_dir, base + "_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if MAKE_HEATMAP:
        _heatmap(out_dir, base, algo, agg)


def _heatmap(out_dir, base, algo, agg):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"[heatmap] skipped (matplotlib unavailable: {e!r})")
        return
    pops = sorted({key[0] for key in agg})
    ks = sorted({key[1] for key in agg})
    grid = np.full((len(pops), len(ks)), np.nan)
    for (pop, k), s in agg.items():
        grid[pops.index(pop), ks.index(k)] = s["hv_mean"]
    fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(ks), 1.6 + 0.9 * len(pops)))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
    ax.set_yticks(range(len(pops))); ax.set_yticklabels(pops)
    ax.set_xlabel("K  (mutations per offspring)"); ax.set_ylabel("pop_size")
    ax.set_title(f"mean HV  (selfies / {algo}, budget {BUDGET}, n={len(SEEDS)})")
    for i in range(len(pops)):
        for j in range(len(ks)):
            if not math.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        color="w", fontsize=9)
    fig.colorbar(im, ax=ax, label="mean hypervolume")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, base + "_heatmap.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def _probe_per_call(out_dir):
    """One short unrecorded run to measure real per-call cost, then project total."""
    try:
        _apply_common()
        m.Config.algorithm   = ALGORITHMS[0]
        m.Config.pop_size    = 50
        m.Config.budget      = min(200, BUDGET)
        m.Config.print_every = m.Config.budget
        m.Config.random_seed = SEEDS[0]
        _K[0] = 1
        t0 = time.time()
        _, _, problem, _ = _run_quiet(ALGORITHMS[0])
        per = (time.time() - t0) / max(1, getattr(problem, "n_calls", m.Config.budget))
    except Exception as e:
        print(f"[probe] skipped ({e!r}); using guess {PER_CALL_GUESS_S}s/call.")
        per = PER_CALL_GUESS_S
    total_calls = len(ALGORITHMS) * len(POP_SIZES) * len(K_MUTATIONS) * len(SEEDS) * BUDGET
    hrs = total_calls * per / 3600
    print(f"[probe] measured ~{per*1000:.1f} ms/call -> projected total "
          f"~{hrs:.2f} h for {total_calls} calls.")
    if hrs > TIME_BUDGET_H:
        print(f"[probe] WARNING: projection exceeds TIME_BUDGET_H={TIME_BUDGET_H} h. "
              f"Trim SEEDS / BUDGET / grid, or Ctrl-C now. (Resumable either way.)")
    return per


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = OUT_DIR if os.path.isabs(OUT_DIR) else os.path.join(script_dir, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    snap = _snapshot_config()
    m.Config.representation = REPRESENTATION
    m._BACKEND = None                          # build the selfies backend fresh
    orig_mutate = _install_mutation_patch()
    try:
        _probe_per_call(out_dir)
        for algo in ALGORITHMS:
            run_sweep(out_dir, algo)
    finally:
        m.SelfiesBackend.mutate = orig_mutate  # undo the monkeypatch
        _restore_config(snap)
    print(f"\nAll SELFIES HPO output in: {out_dir}")


if __name__ == "__main__":
    main()
