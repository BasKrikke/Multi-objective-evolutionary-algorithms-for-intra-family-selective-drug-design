# Multi-Objective Evolutionary Design of Subtype-Selective GPCR Ligands

This project uses multi-objective evolutionary algorithms to design drug-like molecules that are
selective for one receptor over a closely related member of the same family. The reference problem
is selectivity for the adenosine **A1** receptor over the **A2A** receptor. Each candidate molecule is
scored on two competing objectives, a predicted **A1-over-A2A selectivity window** and a **medicinal-quality**
score, and the search returns a Pareto front of trade-offs rather than a single molecule.

The optimisation core is built on top of the [`mol_opt`](https://github.com/wenhao-gao/mol_opt) /
PMO molecular-optimization framework, which supplies the generative baselines and the SMILES/SELFIES
variational autoencoder. The evolutionary search, the two objectives, the pluggable molecule
representations, and all analysis code are added on top of it.

---

## Dependencies

**Core pipeline** (evolutionary search + objectives, i.e. `molecule_moea.py` and `selectivity_model.py`):

| Package | Purpose |
|---|---|
| Python 3.8–3.10 | interpreter |
| `numpy`, `pandas` | numerics and data handling |
| `rdkit` | cheminformatics, descriptors, fingerprints, QED, structural filters (also provides the `sascorer` synthetic-accessibility scorer under `Contrib/SA_Score`) |
| `selfies` (>= 2.0) | robust string representation and its mutation operators |
| `pymoo` (>= 0.6) | NSGA-II, SMS-EMOA and MOEA/D implementations |
| `xgboost` | the selectivity-window regressor |
| `scikit-learn` | scaffold-grouped cross-validation and metrics |
| `matplotlib` | Pareto-front and analysis plots |

**Representation backends** (only needed for the representation you actually use):

| Package | Needed for |
|---|---|
| `molecule-generation` (MoLeR) + `tensorflow` | the `moler` latent representation (requires a trained MoLeR checkpoint) |
| `torch` (PyTorch) | the `mol_opt` SMILES-VAE latent representation and the `mol_opt` baselines |

**`mol_opt` framework** (see `requirements.txt`, needed for the baselines and the SMILES VAE):
`botorch`, `gpytorch`, `joblib`, `networkx`, `PyTDC`, `PyYAML`, `scipy`, `tensorboardX`, `tqdm`.

**Optional** (only for the docking objective and the binding validation):

| Tool | Purpose |
|---|---|
| AutoDock Vina (+ Meeko / Open Babel) | the alternative docking-based selectivity objective and the optional binding filter |
| Boltz-2 | independent docking validation of the final molecules |

Install the Python packages with, for example:

```bash
pip install numpy pandas rdkit selfies "pymoo>=0.6" xgboost scikit-learn matplotlib
pip install -r requirements.txt          # mol_opt framework packages
# optional backends:
pip install molecule-generation tensorflow      # MoLeR
pip install torch                                # SMILES-VAE / mol_opt baselines
```

---

## Installation

```bash
git clone <repository-url>
cd <repository>
pip install -r requirements.txt
pip install numpy pandas rdkit selfies "pymoo>=0.6" xgboost scikit-learn matplotlib
```

No compilation step is required. The evolutionary search runs on CPU. Only the latent
representations (MoLeR, SMILES-VAE) benefit from a GPU, and only for decoding.

---

## Repository layout

| File | Role |
|---|---|
| `molecule_moea.py` | main script. Defines the objectives, the pymoo problem, the operators, the three algorithms, the optimisation loop, and the output/plotting code. Running it performs one optimisation run. |
| `selectivity_model.py` | trains and serves objective 1 (the selectivity-window model). |
| `representation.py` | the pluggable representation backends (SELFIES, MoLeR, SMILES-VAE) behind a shared interface. |
| `docking_selectivity.py` | the alternative docking-based selectivity objective (AutoDock Vina on both receptors). |
| `binding_filter.py` | optional AutoDock Vina gate that penalises predicted non-binders. |
| `model.py`, `train.py`, `trainer.py`, `config.py`, `bo.py` | the SMILES variational autoencoder and Bayesian-optimization baseline inherited from `mol_opt`. |
| `run.py`, `run.sh`, `make_run_prod*.sh`, `tune.sh` | the `mol_opt` benchmark harness (baselines and hyper-parameter sweeps). |
| `prepare_a1_receptor.py`, `*.cif`, `*.fasta` | receptor structures and preparation for the docking mode. |
| `requirements.txt`, `setup.py` | dependency and package metadata. |

Data files are described in the [Data](#data) section.

---

## How it works

### The problem

The search is expressed as a two-objective pymoo `ElementwiseProblem` (`SelectivityQEDProblem`).
For every candidate, the active representation backend decodes a genotype into a molecule (a SMILES
string), which is then scored on both objectives. Because pymoo minimises, the problem returns the
**negated** objective values.

A cache maps each distinct SMILES to its `(selectivity, quality)` pair. A molecule is scored only
once, so the budget counts genuine model evaluations, and the cache doubles as a complete archive of
every molecule the run ever produced.

### Objective 1: selectivity

Objective 1 is a predicted **A1-over-A2A selectivity window**, served by `selectivity_model.py`.
Following the approach of Burggraaff et al. (2020), a single XGBoost regressor is trained directly on
the *difference* in measured affinity between the two receptors, rather than modelling each receptor
separately and subtracting. Inputs are a small set of physicochemical descriptors together with
2048-bit **FCFP6** fingerprints (RDKit Morgan fingerprints of radius three with feature invariants).
The model is trained with scaffold-grouped cross-validation (`GroupKFold` on Murcko scaffolds) so
that near-duplicates do not leak between folds, and it is saved to `selectivity_window_model.json`.
At search time, `predict_selectivity(smiles)` returns the window, which the algorithms maximise. If
the training data file is absent, a clearly labelled synthetic dataset is used so the pipeline still
runs.

An alternative objective is available by setting `selectivity_mode = "docking"`, in which
`docking_selectivity.py` defines the window as the difference in AutoDock Vina affinities on the two
receptors. This mode is far noisier and is provided mainly for experimentation.

### Objective 2: medicinal quality

Objective 2 is a single medicinal-quality score in `[0, 1]`, computed by `quality_score()` entirely
with RDKit:

```
quality = QED**0.6 * SA_norm**0.4 * brenk_penalty**n_alerts * esol_factor * fsp3_factor
```

The two core terms, QED (drug-likeness) and a normalised synthetic-accessibility score
`SA_norm = (10 - SA) / 9`, form a weighted geometric mean, so a molecule must be good on both and
cannot rescue one with the other. Three bounded factors then shape the score without ever driving it
to zero on their own: a Brenk structural-alert penalty (`0.9` per matched alert), an ESOL (Delaney)
aqueous-solubility band, and a fraction-of-sp3-carbons band that rewards three-dimensional character.
Molecules RDKit cannot parse score `0`.

### Representations and operators

The algorithm never touches molecules directly. It talks to the active backend (set by
`Config.representation`), which supplies sampling, mutation, and crossover, so the same algorithm runs
unchanged on any encoding.

* **`selfies`** — the genotype is a SELFIES string. A mutation applies one of five edits, chosen at
  random with fixed probabilities:
  * *replace / insert / delete* — change, add, or remove one token;
  * *fragment* — splice in a complete drug-like group (benzene, a carboxylic acid, a piperazine, and
    so on) drawn from a weighted library, so these otherwise rare motifs appear more often;
  * *split* — cut the token string in two and keep one half at random, roughly halving the molecule
    so the search can escape when individuals grow long and stall.
  Crossover is a single-point exchange of token strings. Every edit is only accepted if its decoded
  molecule passes the structural filter, retrying up to a fixed number of times before returning the
  parent unchanged.
* **`moler`** — the genotype is a continuous latent vector of the MoLeR graph generative model. A
  mutation adds Gaussian noise (`latent_mutation_sigma = 0.5`), crossover interpolates between two
  latent vectors, and the result is decoded back to a molecule, retrying up to `latent_max_tries`
  times for an acceptable decode. Requires a trained MoLeR checkpoint.
* **`mol_opt`** — the same latent operators applied to the SMILES variational autoencoder inherited
  from `mol_opt` (`model.py`, checkpoint `smiles_vae_config.pt` + `smiles_vae_vocab.txt`).
* **`mol_opt_memetic`** — latent search with occasional local SELFIES edits.

### Filtering of invalid structures

SELFIES guarantees only *syntactic* validity, and the latent decoders guarantee nothing, so every
generated molecule passes through `is_acceptable_mol()` before entering the population. It rejects
molecules that RDKit cannot parse, that fall outside `min_heavy`–`max_heavy` heavy atoms, that contain
elements outside `{C, N, O, F, P, S, Cl, Br, I}`, or that carry a formal charge (nitro being an
explicit exception). It also removes chemically implausible groups the generators tend to
over-produce: hypervalent sulfur that is not a clean sulfoxide/sulfone/sulfonamide, rings outside
`ring_min_size`–`ring_max_size`, and strained ring alkenes such as cyclopropene. Because the operators
only emit molecules that pass this filter, invalid structures are discarded at generation time rather
than after scoring.

An optional binding filter (`use_binding_filter`) additionally assigns the worst possible value on
both objectives to molecules a docking gate predicts will not bind, so they are dominated off the
front.

### Starting population

Both representations grow their population from the same trivial seed molecule, `seed_smiles`
(pentane by default). `build_starting_population()` applies between `seed_mutations_min` and
`seed_mutations_max` random mutations to the seed to create a candidate pool of `seed_pool_size`
molecules, screens them, and selects the initial `pop_size` individuals. Seeding does not consume the
optimisation budget by default, so all algorithms start from an equivalent population.

### Algorithms and the optimisation loop

`make_algorithm()` builds one of three pymoo multi-objective algorithms, all driven by the same
representation-specific operators (`MolSampling`, `MolMutation`, `MolCrossover`):

* **NSGA-II** — dominance ranking plus crowding distance;
* **SMS-EMOA** — steady-state selection by hypervolume contribution;
* **MOEA/D** — decomposition into scalar subproblems along Das–Dennis reference directions
  (`moead_n_neighbors`, `moead_prob_neighbor_mating`).

`run()` seeds the random-number generators, sets up the algorithm with `NoTermination`, and drives an
explicit `ask` / `evaluate` / `tell` loop until either the budget of objective-function calls is
reached or a target front is hit. It records the Pareto front at every `print_every` calls, tracking a
2-D hypervolume against a fixed reference point (`(-3.0, 0.0)`), and returns the snapshots, the
starting population, the problem (with its full archive), and the wall-clock runtime.

### Outputs

Running `molecule_moea.py` writes two paired files into a `runs/` folder, named by a tag that encodes
the key settings (`<representation>_<algorithm>_<mode>_b<budget>_p<pop>[_bf]_<timestamp>`):

* **`<tag>.json`** — a self-contained record of the run: metadata (algorithm, runtime, call count,
  hypervolume reference), a full snapshot of `Config`, the seeds and starting population, the Pareto
  front and its hypervolume at every checkpoint, the final front, and an archive of every distinct
  molecule evaluated with both objective values.
* **`<tag>.png`** — every recorded Pareto front on one chart, coloured by how many calls had been made
  when it was recorded, with the starting population marked separately.

---

## Configuration

All experiment settings live in the `Config` class at the top of `molecule_moea.py`. The most
important parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `algorithm` | `"sms_emoa"` | `"nsga2"`, `"sms_emoa"`, or `"moead"` |
| `representation` | `"mol_opt"` | `"selfies"`, `"moler"`, `"mol_opt"`, `"mol_opt_memetic"` |
| `selectivity_mode` | `"model"` | `"model"` (QSAR) or `"docking"` |
| `use_binding_filter` | `True` | enable the AutoDock Vina binding gate |
| `stop_mode` / `budget` | `"budget"` / `1000` | stop after this many objective-function calls |
| `target` | `{selectivity: 2.0, quality: 0.5}` | early-stop target when `stop_mode = "target"` |
| `pop_size` | `50` | population size |
| `seed_smiles` | `"CCCCC"` | starting molecule |
| `seed_pool_size` | `100` | screened candidate pool for the starting population |
| `random_seed` | `27` | reproducibility seed |
| `quality_w_qed` / `quality_w_sa` | `0.6` / `0.4` | weights in the quality geometric mean |
| `min_heavy` / `max_heavy` | `2` / `50` | allowed molecule size |
| `ring_min_size` / `ring_max_size` | `3` / `10` | allowed ring sizes |
| `latent_mutation_sigma` | `0.5` | Gaussian step size for latent mutations |
| `print_every` | `100` | record the front every N calls |

---

## Running an optimisation

A single run uses the current `Config`:

```bash
python molecule_moea.py
```

To sweep the algorithms and representations, edit `Config` between runs, or call `run(name)` directly
from a small harness, since it accepts an algorithm name and returns everything needed to store the
result:

```python
import molecule_moea as m

for representation in ("selfies", "moler"):
    m.Config.representation = representation
    for algorithm in ("nsga2", "sms_emoa", "moead"):
        for seed in range(30):
            m.Config.random_seed = seed
            snaps, start_pop, problem, runtime = m.run(algorithm)
            tag = m.run_tag(algorithm)
            m.save_run_data(snaps, start_pop, problem, runtime,
                            algorithm_name=algorithm, tag=tag)
            m.plot_all_fronts(snaps, start_pop, algorithm_name=algorithm)
```

Each combination is repeated over many seeds because the algorithms are stochastic and are compared
across runs, not from any single outcome.

---

## Training the selectivity model

Objective 1 needs the trained model file `selectivity_window_model.json`. To produce it, place the
A1/A2A dual-affinity dataset at the path given by `DATA_PATH` in `selectivity_model.py` (a
tab-separated file with the SMILES and the two affinity columns), then run:

```bash
python selectivity_model.py
```

This trains the XGBoost regressor, prints a scaffold-grouped cross-validation check, and saves the
model. The main search then loads it automatically. If no dataset is present, the script falls back to
a labelled synthetic dataset so the rest of the pipeline still runs end to end.

---

## Representation backends

* **MoLeR (`moler`)** — install `molecule-generation` and provide a trained MoLeR checkpoint; the
  backend loads it on start-up and fails fast if it is missing.
* **SMILES-VAE (`mol_opt`)** — uses `model.py` with the checkpoint `smiles_vae_config.pt` and vocabulary
  `smiles_vae_vocab.txt`. Paths can be set through `molopt_model_path` / `molopt_vocab_path`, or left to
  auto-discovery.
* **SELFIES (`selfies`)** — needs no model or checkpoint.

---

## Experiments and analysis

The stored `runs/*.json` files are the input to the analysis. Two experimental setups are used:

* **Algorithm comparison** — the cheap SELFIES representation is run many times per algorithm at a
  large budget, to compare NSGA-II, SMS-EMOA and MOEA/D.
* **Representation comparison** — a smaller, matched budget is used for both SELFIES and MoLeR,
  because the MoLeR decoder makes every evaluation far more expensive.

Performance is summarised two ways. The **final hypervolume** of each run, against a fixed reference
point, gives a single scalar per run (plotted as per-algorithm distributions). The **empirical
attainment function** is then used to show *where* along the front each method performs well: pairwise
difference plots between algorithms, and between the two representations, reveal which region of the
front each one wins in the most runs. Hyper-parameter sweeps produce the `hpo_*` summaries and
heatmaps, and the `diag_*` files hold per-run diagnostics.

Final candidate molecules are additionally validated by docking with AutoDock Vina and Boltz-2, and
compared against the known A1/A2A binders from the selectivity-model training set.

---

## Data

| File | Contents |
|---|---|
| `13321_2020_438_MOESM*.tsv` | Burggraaff et al. (2020) supplementary data: A1/A2A affinities used to train the selectivity model. Point `DATA_PATH` at the relevant file (or rename it accordingly). |
| `selectivity_window_model.json` | the trained selectivity-window model (produced by `selectivity_model.py`). |
| `smiles_vae_config.pt`, `smiles_vae_vocab.txt` | the SMILES-VAE checkpoint and vocabulary. |
| `zinc.tab`, `zinc_csv.gz` | ZINC molecules used for VAE training and seed screening. |
| `2ydv_updated.cif`, `9EBH.cif`, `*.fasta` | adenosine-receptor structures and sequences for the docking mode (`prepare_a1_receptor.py` prepares them). |

---

## Notes and limitations

* The selectivity model is receptor-specific: a new model must be trained for each new receptor pair.
* Predictions far outside the training distribution are unreliable. The highest selectivity value
  supported by measured data is recorded, and anything beyond it is treated as extrapolation rather
  than a trustworthy score.
* The docking-based selectivity objective was explored but is dominated by the high variance of the
  underlying affinity predictions; the QSAR model is the default for this reason.
