"""
Frozen constants for the Phase 0 pilot.

Do NOT edit these values after looking at results. Every change must be recorded,
with its reason, in the project's change log before it is used for a reported run.
"""
from __future__ import annotations

# ===== PRESET SWITCH (change ONE line to switch mode) =====
#   "probe"        -> free-tier GPU: exploratory only (pipeline check + signal direction).
#                     Numbers produced under this preset are NOT reportable.
#   "confirmatory" -> dedicated GPU: the configuration used for reported numbers.
# The G0 gate thresholds are IDENTICAL under both presets; only the budget changes.
PRESET = "probe"

_PRESETS = {
    # SHAP budget stays 2048 in BOTH presets: measurement showed Pilot A is roughly
    # budget-independent (2.475 s @512 vs 2.627 s @2048, i.e. overhead-bound), so
    # lowering the budget does NOT speed it up. Keep 2048 for full attribution quality.
    # "probe" is the cheap diagnostic (about one 2.5 h free-tier session). It only has to
    # answer (a) is explainer noise much smaller than context instability? and (b) does the
    # decoupling hold across the 10 datasets? Neither needs many seeds or queries.
    "probe":        {"SEEDS": [11],                 "N_QUERIES": 15,  "M_RESAMPLES": 10,
                     "SHAP_MAX_BUDGET": 2048, "N_PERM_REPEATS": 3, "N_NEIGHBORHOOD": 300,
                     "K_EXPLAINER": 8,  "CTRL_N_QUERIES": 10},
    "confirmatory": {"SEEDS": [11, 22, 33, 44, 55], "N_QUERIES": 100, "M_RESAMPLES": 30,
                     "SHAP_MAX_BUDGET": 2048, "N_PERM_REPEATS": 5, "N_NEIGHBORHOOD": 500,
                     "K_EXPLAINER": 15, "CTRL_N_QUERIES": 20},
}
assert PRESET in _PRESETS, f"unknown PRESET: {PRESET}"
_P = _PRESETS[PRESET]

SEEDS           = _P["SEEDS"]            # random seeds, one full run per seed
N_QUERIES       = _P["N_QUERIES"]        # Nq: query instances explained per dataset
M_RESAMPLES     = _P["M_RESAMPLES"]      # M: independent context sets drawn per query
SHAP_MAX_BUDGET = _P["SHAP_MAX_BUDGET"]  # shapiq evaluation budget (overhead-bound; keep 2048)
N_PERM_REPEATS  = _P["N_PERM_REPEATS"]   # permutation_importance repeats for the local weights
N_NEIGHBORHOOD  = _P["N_NEIGHBORHOOD"]   # ceiling on the broad weighting neighbourhood
K_EXPLAINER     = _P["K_EXPLAINER"]      # explainer runs at a FIXED context (explainer-noise control)

CTRL_N_QUERIES  = _P["CTRL_N_QUERIES"]   # queries used by the fixed-context control (cheaper than Nq)

# ---- Where artifacts are written; derived from PRESET so it cannot be forgotten ----
# Probe numbers and reportable numbers must never land in the same tree. The directory is
# derived here rather than passed by hand, so a probe run physically cannot write into the
# reportable tree. results-invariant/ holds quantities that do not depend on the machine
# (dataset ids, counts) and may be produced anywhere.
RESULTS_DIR = "results-probe" if PRESET == "probe" else "results"
INVARIANT_DIR = "results-invariant"

CONTEXT_FRACTIONS = [0.25, 0.50, 1.00]     # |C| as a fraction of the training pool
CONTEXT_STRATIFIED = True                  # preserve class proportions when subsampling
SWEEP_CONTEXT_A = False                    # sweep |C| in Pilot A too. True => cost x len(FRACTIONS)
QUERY_MODE = "random"                      # "random" | "boundary" (queries near the decision boundary)

# ---- OpenML-CC18 selection rule; the resulting list is locked once and reused ----
CC18_MAX_SAMPLES = 3000
CC18_MAX_FEATURES = 50
CC18_BINARY_ONLY = True
N_DATASETS_PILOT_A = 10                     # 10 datasets for Pilot A
N_DATASETS_PILOT_B = 3                      # first 3 of the locked list for Pilot B

# ---- Metrics ----
TOP_K = 5                                   # k for top-k Jaccard

# ---- W-Araucana surrogate; values match the original implementation's config ----
# N_NEIGHBORHOOD (CEILING on the BROAD neighbourhood) comes from the preset above.
NEIGHBORHOOD_FRAC = 0.05                    # SURROGATE neighbourhood, as a fraction of the pool
SURROGATE_MAX_DEPTH = 5
SURROGATE_TOP_K = 5                         # top-k surrogate features reported per explanation
USE_SMOTE = False                           # off in Phase 0 (V1/V2 variants only, not V3/V4)
# N_PERM_REPEATS also comes from the preset above.

# ---- Local weighting neighbourhood ----
# The BROAD neighbourhood used to compute the weights must be a FRACTION of |C|, not a
# constant: k = clip(LOCAL_NBHD_FRAC*|C|, LOCAL_NBHD_MIN, N_NEIGHBORHOOD). With a constant
# k=300 on the small CC18 datasets, k covered 20-100% of |C|, which makes the "local"
# permutation importance effectively GLOBAL and cancels what the weighting is meant to add.
LOCAL_NBHD_FRAC = 0.25                      # broad neighbourhood = 25% of |C|
LOCAL_NBHD_MIN = 50                         # floor (permutation_importance needs enough rows)
WEIGHT_SCOPE = "local"                      # ABLATION: 'local' | 'global' (global => k = |C|)
WA_LABEL_SOURCE = "model"                   # ABLATION: 'model' (true-to-model) | 'ground_truth'
STANDARDIZE = True                          # StandardScaler, as in the original implementation.
                                            #   Without it raw feature scales dominate the
                                            #   weighted distance. Fit on TRAIN only (no leakage).

# ---- Statistics ----
BOOTSTRAP_N = 1000
CI_LEVEL = 0.95

# ---- G0 gate thresholds: FEASIBILITY marks, not reportable effect sizes ----
G0_REPRO_TOL = 0.02                         # distillation tree must match within +/-2% accuracy

G0_A_MIN_DATASETS = 7                       # of 10 datasets must pass
# G0-A is framed around DECOUPLING. The earlier absolute threshold of 0.30 was dropped: it was
# arbitrary and happened to sit right on the mode of the observed effect.
G0_A_MIN_MARGIN_OVER_PRED = 0.15            # context instability - PREDICTION instability
G0_A_MARGIN_OVER_EXPL = 0.10                # context instability - EXPLAINER noise
G0_A_MAX_TOP5_JACCARD = 0.80               # median top-5 Jaccard <= 0.80 (feature set really moves)
G0_A_MIN_INSTABILITY = 0.30                 # DEPRECATED as a gate condition; kept as a diagnostic

G0_B_MIN_DATASETS = 2                       # of 3 pilot datasets must pass
G0_B_MIN_FIDELITY = 0.80                    # median local fidelity >= 0.80
G0_B_TIME_BUDGET_SEC = 60                   # seconds per query; re-measure on the target GPU

# ---- Environment of the Phase 0 probe run, kept as a record; it cannot be reinstalled ----
# The weights version and the tabpfn-extensions version were never recorded, and
# requirements.txt was unpinned at the time, so a fresh install does not reproduce it.
PHASE0_ENV = {
    "tabpfn": "8.1.0",
    "shapiq": "1.6.0",
    "scikit_learn": "1.6.1",
    "python": "3.12.13",
    "gpu": "Tesla T4",
    "os": "Linux",
    "tabpfn_extensions": None,       # not recorded
    "tabpfn_weights": None,          # not recorded
    "note": "Timings recorded before the KV cache was enabled.",
}

# =====================================================================================
# Phase 1
# =====================================================================================

# ---- Pinned library versions; must match requirements.txt (checked by tests) ----
# torch is not pinned because its build depends on the CUDA runtime of the machine; the
# manifest records the version that actually ran.
ENV = {
    "tabpfn": "9.0.0",
    "tabpfn-extensions": "0.6.3",
    "shapiq": "1.7.0",
    "scikit-learn": "1.9.1",
    "numpy": "2.5.3",
    "scipy": "1.18.1",
    "pandas": "3.0.6",
    "lightgbm": "4.7.0",
    "xgboost": "3.4.1",
    "openml": "0.15.1",
    "imbalanced-learn": "0.14.2",
    "lime": "0.2.0.1",
    "tqdm": "4.70.1",
    "pytest": "9.1.1",
}

# ---- TabPFN weights: always selected explicitly, never left to the package default ----
# The package default changes between releases (v3.5 under tabpfn 9.0.0). Naming both the
# version and the checkpoint file turns a silent change of weights into a hard error.
TABPFN_MODEL_VERSION = "v3.5"
TABPFN_CHECKPOINT = "tabpfn-v3.5-20260909.safetensors"

# ---- TabPFN inference precision ----
# The package default ("auto") runs fp16 autocast on a GPU. TabPFN's architecture lets a test row
# attend to training rows only, so its score cannot depend on the other rows of a call; but the
# fp16 rounding does depend on the shape of the call. On a Colab T4 (2026-09-29) the same 20 rows
# scored together and one by one differed by up to 1.6e-4 under autocast. Exact Shapley values
# and the batched permutation step both assume that grouping rows into calls changes nothing, so
# the model is run in float32, where that assumption is checked again (scripts/batch_invariance).
TABPFN_INFERENCE_PRECISION = "float32"
TABPFN_PRECISION_CHOICES = ("float32", "autocast", "auto")

# ---- Column types are decided once per training pool, never per context ----
# Left alone, TabPFN re-infers which numeric columns are categorical from each context it is
# fitted on (few distinct values in a large enough context). On credit-g, existing_credits has 4
# values in the pool but only 3 in 37% of the quarter-size contexts, so it would be read as a
# category in some contexts and as a number in others: a change of the model that comes from
# the column typing, not from the context. The runner declares every categorical column itself
# (OpenML nominal columns, and numeric columns with at most this many distinct values in the
# training pool) and turns TabPFN's own inference off.
TABPFN_FREEZE_COLUMN_TYPES = True
# TabPFN adds a fingerprint column to its input: a hash of each row, salted with the number of
# cells of the fitted data and counted up for duplicate rows. It is on in TabPFN by default; a
# run with --no-fingerprint turns it off and writes to a separate result root.
TABPFN_FINGERPRINT = True
CATEGORICAL_MAX_UNIQUE_NUMERIC = 3

# ---- Shapley feature-removal paradigm, through the official tabpfn-extensions adapters ----
#   "impute"          get_tabpfn_imputation_explainer: masked features take a fill value
#                     from the background data (adapter default imputer "baseline"); one fit
#                     per context, so the KV cache applies. Main path of the official examples.
#   "recontextualize" get_tabpfn_explainer (Rundel et al. 2024): TabPFN is re-fit on each
#                     coalition's columns; one fit per coalition, no KV cache.
#   "inf"             get_tabpfn_inf_explainer: masked features are set to +inf and handled
#                     by TabPFN as missing; requires PASSTHROUGH_INF on the model.
# Approximator and imputer are left at the adapters' own defaults.
SHAP_REMOVAL = "impute"
SHAP_REMOVAL_CHOICES = ("impute", "recontextualize", "inf")

# ---- RQ1: stability of explanations across context sets (scripts/run_rq1.py) ----
# Levels confirmed by the supervisor on 2026-09-30; every level is part of the chunk file name.
RQ1_SIZE_LEVELS = (0.25, 0.5, 0.8)       # |C| / pool; stratified, drawn without replacement
RQ1_REFERENCE_SIZE = 0.5                 # the resampling scenario is the variation at this size
RQ1_CLASS_RATIO_LEVELS = (0.5, 0.25)     # minority share times this, at |C| = reference size
RQ1_SEEDS = (11, 22, 33)                 # one train/test split, query set and context draw each
RQ1_N_QUERIES = 30
RQ1_M = 10                               # contexts per level, and explainer runs K = M
RQ1_EXACT_MAX_D = 10                     # exact Shapley values up to 2^10 coalitions per query
# Cost option chosen by the supervisor on 2026-09-30 (python -m scripts.rq1_cost projects it). The 13-feature
# dataset is explained approximately, with the explainer-noise condition; the terms of the
# baseline decomposition are recorded at the reference size only.
RQ1_CROSS_TERMS = "reference"            # "all" | "reference" | "none"
# Bootstrap at the full pool, drawn with the same queries as the size levels, on these datasets:
# it changes the membership, the number of distinct rows and adds repeated rows all at once.
RQ1_BOOTSTRAP_DATASETS = (37, 1464)
RQ1_DECOMP_DATASETS = (15, 37, 1480, 1464)  # exact Shapley (d <= RQ1_EXACT_MAX_D): decomposition beyond the reference
# Where the RQ1 campaign writes: the reportable tree (supervisor, 2026-09-30). A probe run of the
# same plan (run_rq1 --probe) and any stand-in model write to the probe tree instead.
RQ1_RESULTS_DIR = "results"
# The measurement machine of this project: the supervisor's Windows PC (decided 2026-10-07). Its
# environment is copied here from the MEASUREMENT_MACHINE.json that `python -m tools.machine_info
# --write` writes on it (fields: gpu, torch, cuda, python, nvidia_driver). Until then the dict is
# empty and every run into the reportable tree is refused; afterwards a run on a machine that
# differs in any field is refused, so one campaign never mixes machines or environments. The
# Colab Tesla T4 runs before 2026-10-07 are preliminary and live in results-probe/colab-t4/.
# Copied on 2026-11-17 from MEASUREMENT_MACHINE.json (host PC-THAI, written 2026-11-16T23:33 UTC);
# tests/test_machine_info.py checks that the two agree.
MEASUREMENT_ENV: dict = {
    "gpu": "NVIDIA GeForce RTX 5060 Ti",
    "torch": "2.14.0+cu130",
    "cuda": "13.0",
    "python": "3.14.7",
    "nvidia_driver": "616.92",
}

# ---- W-Araucana weights: permutation importance from one batched predict call ----
# Same values as sklearn.inspection.permutation_importance (src/batched_permutation.py and its
# tests); valid only while the model scores rows independently of the batch, which
# scripts/timing_probe checks for TabPFN. Set to False to use the sklearn call instead.
WA_BATCHED_PERMUTATION = True

# ---- RQ2: local rule surrogates of TabPFN (design approved by the supervisor on 2026-10-01) ----
# The contexts and queries are those of RQ1: the first context of each size level, plus the
# second context of the reference size (for the fidelity transfer between contexts of one size).
RQ2_SEEDS = RQ1_SEEDS
RQ2_N_QUERIES = RQ1_N_QUERIES
RQ2_SECOND_REFERENCE = True                # also explain under the second reference-size context
RQ2_N_EVAL = 20                            # held-out points: the nearest test rows to the query
RQ2_PERM_REPEATS = 5                       # permutation repeats of the W-Araucana weights
RQ2_BROAD_K_MAX = 500                      # ceiling of the broad neighbourhood (25% of |C|, at least LOCAL_NBHD_MIN)
RQ2_LIME_SAMPLES = 5000                    # lime's default
RQ2_LIME_FEATURES = SURROGATE_TOP_K        # features of a LIME explanation, as W-Araucana's top-k
RQ2_RESULTS_DIR = "results"                # reportable tree, measurement GPU only (as RQ1)
