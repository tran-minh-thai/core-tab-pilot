# CoRE-Tab Phase 0 Pilot

Code for a feasibility pilot on **context-dependent explanations of tabular foundation
models**. It measures two things:

- **Explanation stability.** How much a TabPFN SHAP explanation of a fixed query moves when
  the in-context training set `C` is resampled, and whether that movement can be separated
  from two rival causes: instability of the *prediction* itself, and the explainer's own
  sampling noise.
- **Surrogate fidelity.** How faithfully a W-Araucana local rule surrogate reproduces
  `f(.;C)` in the neighbourhood of a query, and whether the feature weighting helps.

A **G0 gate** turns both into an explicit pass/fail decision against thresholds fixed in
`config.py` before any results were seen. These thresholds are feasibility marks, not
effect sizes.

## Repository layout

```
config.py                 frozen constants and thresholds; PRESET selects the run scope
src/
  data.py                 OpenML-CC18 selection, loading, train/test split, standardisation
  models.py               in-context model wrappers: TabPFN (weights pinned in config), plus a sklearn stand-in
  explainers.py           the three official tabpfn-extensions SHAP adapters, and a self-contained Shapley sampler
  context.py              context-set resampling operators
  surrogate.py            reference reimplementation of W-Araucana, plus an unweighted control
  waraucana_orig.py       the W-Araucana implementation used for reported results
  metrics.py              Kendall's W, top-k Jaccard, cosine dispersion, fidelity, complexity
  stats.py                mean/std, bootstrap CI, Wilcoxon signed-rank
  gate.py                 G0 gate evaluation
  pilot_core.py           shared core, so the smoke test and the real run share one code path
  runs.py                 loads per-seed result files without mixing in ablation files
scripts/
  smoke_test.py           runs on scikit-learn alone; checks the pipeline end to end
  lock_datasets.py        freezes the dataset list (run once)
  run_pilot_a.py          explanation stability
  run_pilot_b.py          surrogate fidelity
  evaluate_gate.py        aggregates across seeds and evaluates the gate
  diagnose.py             checks whether the controls are meaningful rather than trivial
  feasibility_pro.py      projects cost and signal before committing to a larger run
  cost_estimate.py        order-of-magnitude cost of the Phase 1 design options
tests/                    pytest suite (python -m pytest tests)
tools/
  run_manifest.py         writes the provenance manifest for a run
run_on_colab.ipynb        end-to-end notebook for a Colab GPU session
results/                  reportable numbers, from the designated measurement machine only
results-probe/            exploratory numbers; never cited
results-invariant/        machine-independent artifacts (dataset ids and similar)
```

### The three result directories

They are separate directories, not one directory with a flag column, because a column can
be filtered and a filter can be forgotten.

| | `results-probe/` | `results/` | `results-invariant/` |
|---|---|---|---|
| produced on | any machine | the measurement machine only | any machine |
| contains timings | no | yes | no |
| used for | deciding whether a full run is worth it | every reported number | claims stated as counts |

`config.RESULTS_DIR` is **derived from `PRESET`**, so a probe run cannot write into the
reportable tree even by accident.

## Requirements

Python 3.12, 3.13 or 3.14 (the pinned numpy, scipy and shapiq have no wheels outside that
range). Development uses 3.14.

The smoke test needs only `numpy`, `scipy` and `scikit-learn`. The full runs additionally
need `tabpfn`, `tabpfn-extensions[interpretability]`, `shapiq`, `openml`, `imbalanced-learn`
and `lime`, and a CUDA GPU is strongly recommended.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### CUDA GPU

Install `torch` from the PyTorch CUDA 13.0 index **before** `requirements.txt`. On Windows the
`torch` wheel on PyPI is CPU-only, so installing it from PyPI gives a run that never touches
the GPU and still produces numbers. `torch==2.14.0` is published for CUDA 13.0 only
(`cu130`), which also covers Blackwell cards such as the RTX 50 series; `nvidia-smi` must
report CUDA Version 13.0 or newer.

```bash
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

The last line must print `True`, the GPU name, and an architecture list that contains the
card's compute capability (for example `sm_120` on an RTX 50 series card).

Every version in `requirements.txt` is pinned exactly and must equal `config.ENV`;
`tests/test_environment.py` fails otherwise. `torch` is the one exception, because its build
depends on the machine's CUDA runtime; the run manifest records the version that ran.

### Model and explainer choices

- **TabPFN weights** are selected explicitly: `config.TABPFN_MODEL_VERSION` and
  `config.TABPFN_CHECKPOINT`. The package default is never used, and a run refuses to start
  if the version resolves to a different checkpoint.
- **Shapley feature removal** is `config.SHAP_REMOVAL`, one of the three official
  `tabpfn-extensions` adapters: `impute` (default; KV cache applies), `recontextualize`
  (re-fits TabPFN per coalition; much slower) or `inf` (masked features set to `+inf`).
  Approximator and imputer are the adapters' defaults. For `recontextualize` the whole
  context is passed as `x_test`: without it shapiq keeps only the first 80% of `C` as the
  context and re-fits the caller's model on it.

### Tests

```bash
python -m pytest tests
```

### TabPFN access token

TabPFN gates its weights behind a licence, and **each weights version has its own licence**
(v3.5: `tabpfn-3-5-license-v1.0`, non-commercial). The token is the API key of a Prior Labs
account; tabpfn uses it to check that the licence of the requested version was accepted.

- On a machine with a browser, the first `fit` opens <https://ux.priorlabs.ai> for login and
  licence acceptance, then caches the key in `~/.cache/tabpfn/auth_token`.
- On a machine without a browser: log in at <https://ux.priorlabs.ai>, accept the licence on
  the Licenses tab, copy the API key from the account page and export it:

```bash
export TABPFN_TOKEN=...      # Windows PowerShell: $env:TABPFN_TOKEN = "..."
```

A key that was valid for an earlier version still has to accept the newer version's
licence. The HuggingFace repositories holding the weights are not gated, so no HuggingFace
account is needed.

Never commit the token. If the licence server is unreliable, download the weights and set
`TABPFN_MODEL_CACHE_DIR` to their location to avoid the network call.

## Data

Datasets are fetched from **OpenML-CC18** by the `openml` package, so there is nothing to
download by hand. The selection rule is fixed: binary classification tasks with
`n <= 3000` and `d <= 50`, taken in ascending dataset id order, first 10.

`scripts/lock_datasets.py` resolves that rule once and writes the ids to
`results-invariant/locked_datasets.json`. Every later run reads that file, so the dataset
set cannot drift between runs. The file is committed, which means a fresh clone reproduces
the same selection even if OpenML's contents change.

## Running

### One command per round

A round (a fixed list of runs with pre-declared stop rules) is run end to end by

```bash
python -m scripts.run_round m2-duplication-check m2-resampling-check m2-rq1   # --dry-run: plan only
```

It installs the pinned requirements, checks the GPU, runs the tests, then for each round runs
its commands, applies its stop rules, and commits and pushes **only** its result directories;
any other change in the working tree stops it before committing. A round whose manifest is
already in the upstream branch is skipped (`--rerun` runs it again), so the same command can be
repeated after a disconnect. A round that stops after its commands started has its files moved
to `<results dir>/stopped/<round>-<time>/` with the reason and pushed; results already in the
repository are left as they were. It ends with `DONE: <round> PUSHED <commit>; ...` or
`STOP: <reason>`. On Colab, `run_on_colab.ipynb` holds the two cells needed: get the code, run
the rounds. Rounds are defined in `scripts/run_round.py`:

| round | what it measures | output |
|---|---|---|
| `m1-precision-check` | whether TabPFN scores a row the same whatever else shares the predict call, under fp16 autocast and float32 (repeat, call size, companions) and what that does to exact Shapley rankings | `results-probe/batch_invariance.json` |
| `m2-rq1-signal` | a probe: checks on credit-g that TabPFN keeps the declared column types, then RQ1 on diabetes and blood-transfusion for the first seed, to see the size of the effect before the campaign's hypotheses are registered | `results-probe/typing_check.json`, `results-probe/rq1_M<M>_nq<Nq>/` |
| `m2-rq1` | the RQ1 campaign on the measurement GPU, in goes of 30 minutes pushed after each, for up to 10 hours per session; the last line says `CONTINUE` until `COMPLETE.json` exists, and the same command continues | `results/rq1_M<M>_nq<Nq>/` |
| `m1-probes` | fit and explanation times of TabPFN; whether a batch of rows is scored exactly as the same rows one by one | `results-probe/timing_probe_*` |
| `m3-rq2-signal` | a probe: RQ2 on diabetes and credit-g for the first seed (pipeline on TabPFN, time, share of evaluation sets holding both labels) | `results-probe/rq2_nq<Nq>/` |
| `m3-rq2` | the RQ2 campaign on the measurement GPU, in goes of 30 minutes like `m2-rq1` | `results/rq2_nq<Nq>/` |
| `m2-duplication-check-nofp` | the duplication check with TabPFN's fingerprint column turned off, after recording the inference configuration TabPFN resolves for v3.5 | `results-probe/duplication_check_nofp.json`, `results-probe/tabpfn_resolved_config.json` |
| `m2-duplication-check` | whether TabPFN depends on its context only through the distribution of the context rows: the first reference-size context of every locked dataset against its rows reordered, every row repeated, half the rows repeated, and another context (not a stop rule) | `results-probe/duplication_check.json` |
| `m2-resampling-check` | whether stratified sampling without replacement at half the pool gives the same between-context variability of exact Shapley rankings as the stratified bootstrap at the full pool (blood-transfusion, diabetes; 20 seeds, 20 queries, M = 10), on the locked tables with the RQ1 loader, on the measurement GPU. Its first run (round `m1-resampling-check`, earlier loader and tables) stays in `results-probe/` | `results/resampling_check_*` |

### RQ2

`python -m scripts.run_rq2` explains every RQ1 query with W-Araucana without weights (V1), with
local weights (V2, `src/waraucana.py`: the method as its manuscript describes it, categorical
columns by mismatch, F1-scored weights, a one-label neighbourhood extended until the missing label
has m rows) and LIME (`lime` defaults), under four contexts of each (dataset, seed): RQ1's first
context of each size level and its second context of the reference size. Each explanation is
scored on the same held-out rows, the test rows nearest the query. One chunk per (dataset, seed,
context), resumable, into `results/rq2_nq<Nq>/` on the measurement GPU (`--probe` for the probe tree).
`python -m scripts.analyze_rq2` recomputes fidelity on the held-out rows, at the query and on the
fitting rows, the fidelity transfer between contexts (checking on every record that the change of
fidelity equals delta (2a - 1) and that delta does not exceed the margin bound), the correlation of
V2's weights with RQ1's |phi| on the same context, and the registered tests
(`src/rq2_hypotheses.py`), into `results-invariant/rq2_analysis/`.

### RQ1

`python -m scripts.run_rq1` runs every chunk (dataset, seed, condition) of the plan set in
`config.py` (`RQ1_*`): three size levels drawn without replacement (the reference level is also
the resampling scenario), two class-ratio levels at the reference size, a stratified bootstrap of
the full pool on the datasets in `RQ1_BOOTSTRAP_DATASETS`, and, on datasets whose Shapley values
are approximated, an explainer-noise condition (K = M runs at one fixed context). All conditions of
a seed explain the same queries. One TabPFN fit per context explains every query; with at most
`RQ1_EXACT_MAX_D` features the Shapley values are exact, and at the reference size the terms of the
baseline decomposition (`src/rq1.py`, `decompose`) are recorded too (`RQ1_CROSS_TERMS`).
`python -m scripts.rq1_cost` projects the GPU hours of the plan from the timing probes.
Each chunk is a JSONL file plus a `.done.json` holding the checksums of the file, the dataset table
and the code. Repeating the command resumes; chunks from other data or other code are refused.

### Individual steps


Verify the pipeline first. This needs no GPU and no token:

```bash
python -m scripts.smoke_test
```

Then, in order:

```bash
# 1. measure real per-query cost and extrapolate before committing to anything
python -m scripts.timing_probe --n 800 --d 30 --k 5
python -m scripts.timing_probe --shap-removal recontextualize --k 1   # cost of another paradigm

# 2. freeze the dataset list (once; refuses to overwrite an existing list)
python -m scripts.lock_datasets

# 3. run each pilot; each run writes its own provenance manifest first
python -m scripts.run_pilot_a --locked results-invariant/locked_datasets.json
python -m scripts.run_pilot_b --locked results-invariant/locked_datasets.json

# 4. aggregate across seeds and evaluate the gate
python -m scripts.evaluate_gate

# 5. check that the controls are meaningful, not trivially satisfied
python -m scripts.diagnose

# 6. project cost and signal before scaling up
python -m scripts.feasibility_pro --gpu-speedup 2.5 --usd-per-hour 1.2 --budget-usd 150
```

Start with the shortest run, not the longest: a fault in the artifact-writing path costs
three minutes to find after `timing_probe` and three hours after a full pilot.

### Ablations

```bash
# weights computed on a global rather than a local neighbourhood
python -m scripts.run_pilot_b --locked results-invariant/locked_datasets.json \
    --weight-scope global --tag _globalw

# permutation importance scored against true labels instead of model predictions
python -m scripts.run_pilot_b --locked results-invariant/locked_datasets.json \
    --label-source ground_truth --tag _gtlabel

# standardisation disabled
python -m scripts.run_pilot_b --locked results-invariant/locked_datasets.json \
    --no-standardize --tag _noscale
```

`--tag` changes the output filename so an ablation never overwrites the main run.

### Reduced runs

`--n-queries`, `--seeds` and `--max-datasets` cut the scope below the configuration. They
exist for validating the plumbing; the scripts print a warning saying the run is not
reportable. Use `--seeds` alone to run the frozen configuration one seed at a time, which
does not trigger the warning.

## Output files

| file | contents |
|------|----------|
| `results-invariant/locked_datasets.json` | the frozen dataset ids and the rule that produced them |
| `<results dir>/timing_probe_<paradigm>_<precision>_n<n>_d<d>.json` | measured seconds per query for each pilot, with the SHAP paradigm, inference precision, approximator and TabPFN weights; `reportable` is false under the probe preset. `results-probe/timing_probe.json` is the Phase 0 file, kept as a record |
| `<results dir>/pilot_a_<seed>.json` | per dataset: `instability` (1 - Kendall's W), `top5_jaccard`, `cosine_dispersion`, `pred_instability`, `pred_prob_std`, `query_confidence`, `explainer_instability`, `explainer_top5_jaccard` |
| `<results dir>/pilot_b<tag>_<seed>.json` | per dataset: `by_frac` (fidelity, rule complexity and query counts for the weighted and unweighted variants at each \|C\|), `fidelity` at \|C\|=100% with its `n_queries` and `n_degenerate` (single-class neighbourhoods, excluded from the median), `sec_per_query` |
| `<results dir>/g0_report.json` | per-dataset aggregates across seeds plus every gate verdict |
| `<results dir>/run_meta_<label>.json` | commit, working-tree state, code hash, library versions, TabPFN weights (version, checkpoint, sha256 when present), SHAP paradigm, GPU, machine, input checksums |

Reading the key quantities: `instability` is `1 - Kendall's W` across the resampled
contexts, so higher means the explanation moved more. It is only evidence of a context
effect when it clearly exceeds **both** `pred_instability` and `explainer_instability`;
if it is comparable to either, the signal is confounded.

## Parameters

Everything that affects a result lives in `config.py`. Changing any of these invalidates
comparisons with earlier runs.

### Scope, selected by `PRESET`

| parameter | `probe` | `confirmatory` | meaning |
|---|---|---|---|
| `SEEDS` | `[11]` | `[11,22,33,44,55]` | one full run per seed |
| `N_QUERIES` | 15 | 100 | queries explained per dataset |
| `M_RESAMPLES` | 10 | 30 | context sets drawn per query |
| `SHAP_MAX_BUDGET` | 2048 | 2048 | shapiq evaluation budget |
| `N_PERM_REPEATS` | 3 | 5 | permutation_importance repeats |
| `N_NEIGHBORHOOD` | 300 | 500 | ceiling on the broad weighting neighbourhood |
| `K_EXPLAINER` | 8 | 15 | explainer runs at fixed context, for the noise control |
| `CTRL_N_QUERIES` | 10 | 20 | queries used by that control |
| `RESULTS_DIR` | `results-probe` | `results` | derived, not set by hand |

### Fixed under both presets

| parameter | value | meaning |
|---|---|---|
| `CONTEXT_FRACTIONS` | `[0.25, 0.50, 1.00]` | \|C\| as a fraction of the training pool |
| `CONTEXT_STRATIFIED` | `True` | preserve class proportions when subsampling |
| `SWEEP_CONTEXT_A` | `False` | also sweep \|C\| in Pilot A; multiplies its cost |
| `QUERY_MODE` | `"random"` | `"boundary"` selects queries nearest the decision boundary |
| `CC18_MAX_SAMPLES` | 3000 | dataset selection: maximum rows |
| `CC18_MAX_FEATURES` | 50 | dataset selection: maximum features |
| `CC18_BINARY_ONLY` | `True` | dataset selection: binary targets only |
| `N_DATASETS_PILOT_A` | 10 | datasets used for stability |
| `N_DATASETS_PILOT_B` | 3 | datasets used for fidelity |
| `TOP_K` | 5 | k for top-k Jaccard |
| `NEIGHBORHOOD_FRAC` | 0.05 | surrogate neighbourhood, as a fraction of the pool |
| `SURROGATE_MAX_DEPTH` | 5 | maximum surrogate tree depth |
| `SURROGATE_TOP_K` | 5 | surrogate features reported per explanation |
| `USE_SMOTE` | `False` | SMOTE is off in Phase 0 |
| `LOCAL_NBHD_FRAC` | 0.25 | broad weighting neighbourhood = 25% of \|C\| |
| `LOCAL_NBHD_MIN` | 50 | floor on that neighbourhood |
| `WEIGHT_SCOPE` | `"local"` | `"global"` sets k = \|C\| (ablation) |
| `WA_LABEL_SOURCE` | `"model"` | `"ground_truth"` scores against true labels (ablation) |
| `STANDARDIZE` | `True` | StandardScaler, fit on train only |
| `BOOTSTRAP_N` | 1000 | bootstrap resamples |
| `CI_LEVEL` | 0.95 | confidence level |
| `G0_REPRO_TOL` | 0.02 | accuracy tolerance for the reproduction check |
| `G0_A_MIN_DATASETS` | 7 | of 10 must pass the stability gate |
| `G0_A_MIN_MARGIN_OVER_PRED` | 0.15 | required margin over prediction instability |
| `G0_A_MARGIN_OVER_EXPL` | 0.10 | required margin over explainer noise |
| `G0_A_MAX_TOP5_JACCARD` | 0.80 | the top-5 feature set must actually move |
| `G0_A_MIN_INSTABILITY` | 0.30 | retained as a diagnostic; not a gate condition |
| `G0_B_MIN_DATASETS` | 2 | of 3 must pass the fidelity gate |
| `G0_B_MIN_FIDELITY` | 0.80 | required median local fidelity |
| `G0_B_TIME_BUDGET_SEC` | 60 | seconds per query; re-measure per GPU |

Two constants are not free choices. `LOCAL_NBHD_FRAC` makes the weighting neighbourhood a
fraction of `|C|`: with a constant size it covered 20-100% of the smaller CC18 datasets,
which makes the "local" permutation importance global. `STANDARDIZE` matters because
without it the raw feature scales dominate the weighted distance and the weights have no
effect.

## Reproducibility

Deterministic outputs (attributions, rankings, counts, fidelity) are fixed by the tuple
*(commit, data, seed, library versions)* and do not depend on the machine. Timings do
depend on the machine, so those come only from the designated measurement machine and are
reported with its specification.

Code reaches a measurement machine through `git pull`, never through a file-sync folder,
so that the commit recorded in each manifest is the commit that actually ran. Run
`tools/run_manifest.py --require-clean` to refuse to start from a modified working tree.

## Prior work

The local rule surrogate builds on the Araucana XAI approach; the weighted variant used
here is this project's extension of it. TabPFN and its shapiq integration are the work of
their respective authors and are used as published.

## Licence

MIT. See [LICENSE](LICENSE).
