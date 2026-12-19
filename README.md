# floorDecon

> Chinese tutorial: [README.zh-CN.md](README.zh-CN.md) (same content, for Chinese-speaking users).

Detection-limit criteria, reference-side violation injection and a reporting checklist for
bulk cell-type deconvolution.

The package answers one question: **at what true fraction does a deconvolution estimate stop being
reliably detectable, and which properties of the reference decide that?** It does not perform
deconvolution, and it does not choose a criterion for you. You supply an injection gradient
(known fraction × replicate × estimate) or a reference signature matrix; it returns criterion
values, perturbed references, and checklist scores.

Companion to the manuscript *Detection limits of cell-type deconvolution in low-infiltration
tissues: a measured floor, an analytic boundary, and what actually moves them*. The numbers in that
paper's criterion section, violation ladder and literature-scoring table can be recomputed with this
package plus the archived grid tables.

## Install

Install the versioned probability-calibration release from GitHub:

```bash
pip install "git+https://github.com/EventHorizon114514/Detection-limit-for-cell-type-deconvolution-in-low-infiltration-tissue.git@v0.3.0"
```

Or from a local checkout:

```bash
pip install .          # requires numpy / scipy / pandas
pip install ".[io]"    # adds h5py, for read_h5ad_var
pip install ".[dev]"   # adds pytest
```

`python -m floorDecon ...` and the installed `floorDecon ...` command are equivalent.

## Quick start

### 1. Detection limit from an injection gradient

```python
import numpy as np
from floorDecon import criteria

levels = np.array([0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0])
est = {0.0: np.array([0.004, 0.006, 0.003, 0.005, 0.007]),
       0.1: np.array([0.0004, 0.0005, 0.0006]),
       0.3: np.array([0.0028, 0.0032, 0.0030]),
       1.0: np.array([0.0096, 0.0104, 0.0100]),
       3.0: np.array([0.0295, 0.0305, 0.0300]),
       5.0: np.array([0.0495, 0.0505, 0.0500]),
       7.0: np.array([0.0695, 0.0705, 0.0700]),
      10.0: np.array([0.0995, 0.1005, 0.1000]),
      20.0: np.array([0.199, 0.203, 0.201]),
      40.0: np.array([0.398, 0.402, 0.401])}

thr = criteria.null_threshold(est[0.0])                    # one-sided 95% bound at truth 0
POS = [lv for lv in levels if 0 < lv <= 3.0]              # 0.1, 0.3, 1.0, 3.0
b = criteria.fit_b([est[lv].mean() for lv in POS],         # estimates AT those levels
                   [lv / 100.0 for lv in POS])             # truth as fractions
p_star = criteria.pstar(est[0.0].std(ddof=1), b, n0=len(est[0.0]))   # percent
floor = criteria.sustained_floor({lv: est[lv].mean() for lv in levels}, thr, levels=levels)
```

### 2. Inject a reference-side violation

Every injection function returns `(perturbed_matrix, diagnosis)`.

```python
import numpy as np
from floorDecon import inject

S  = np.load("signature.npy")        # (cell types x genes)
L  = np.load("gene_length_bp.npy")
bg = S.mean(0)                       # tissue mean per gene -> vector of length n_genes

S_amb, i_amb = inject.ambient_contamination(S, epsilon=0.01, background=bg)
S_len, i_len = inject.length_bias(S, L, kappa=0.072, reference="median")
S_mix, i_mix = inject.annotation_column_mix(S, phi=0.10, rng=np.random.default_rng(42))
S_drp, i_drp = inject.gene_dropout(S, frac=0.10, rng=np.random.default_rng(42), mode="zero")
```

### 3. Score a paper against the reporting checklist

```python
from floorDecon import checklist

scores = {"I1": 2, "I2": 1, "I3": 0, "I4": 0, "I5": 0, "I6": None}   # None = not assessable
print(checklist.compliance_index(scores))        # 0-3 scale
```

## API

| Module | Functions |
|---|---|
| `criteria` | `null_threshold`, `pstar`, `fit_b`, `ceiling_to_grid`, `sustained_floor`, `evaluate_gradient` |
| `inject` | `ambient_contamination`, `cell_size_equalize`, `length_bias`, `annotation_column_mix`, `gene_dropout`, `replace_columns`, `blend_genes`, `diagnose`, `LADDER` |
| `checklist` | `ITEMS`, `score_report`, `compliance_index`, `audit` |
| `align` | `infer_id_kind`, `decode_var_group`, `read_h5ad_var`, `build_symbol_ensembl_map`, `to_ensembl`, `common_genes`, `map_labels` |
| `inflation` | `inflation_summarize`, `inflation_table` |

## Rules the package enforces

1. **Units.** `est` and `se0` are fractions; `b` is dimensionless (fit with the truth as fractions,
   about 1 for an unbiased estimator); `pstar()` returns a percentage. Mixing the three shifts
   results by 100x or 10 000x.
2. **Two scales, no comparison.** A grid floor and the continuous `p_star` are different quantities.
   Never use the difference between grid floors as an effect size.
3. **Degeneracy is explicit.** `b <= 0`, `SE0 == 0` or `n0 < 2` give `NaN`, never 0 — a silent 0
   would read as "no detection limit".
4. **Alignment fails loudly.** Identifier kind is inferred first; an empty intersection raises an
   error rather than returning an empty table.
5. **Injection must be provable.** Every injection returns diagnostics (`col_cos_median`,
   `col_cos_min`, `frac_genes_changed`); without them a null result cannot be interpreted.

## Matrix orientation

The package uses **(cell types x genes)**, matching `nnls` (rows = equations, columns = unknowns).
Some pipelines build the transposed matrix; transpose before calling. Passing the wrong orientation
raises an error such as `lengths must have length n_genes`.

## Tests and validation

```bash
python -m pytest floorDecon/tests -q     # 50 tests
python -m floorDecon selftest            # 17 assertion groups
python validation/run_validation.py      # reproduces the manuscript's archived values
```

`run_validation.py` needs no external data: T1 and T3 run against the copies shipped in
`validation/`. T2 (reference dropout) and T4 (injection reproduction) need the archived mixture
caches, which are not in the repository; they are **skipped with a printed reason** unless you pass
`--archive <path to the results archive>`.

What the suite reproduces, stated exactly:

| block | result |
|---|---|
| T1, `p*` on the archived `none` gradient | 468 of 468 groups compared; max relative difference **8.28×10⁻¹³** on the shipped gradient (8.15×10⁻¹³ when `--archive` supplies its own copy) |
| T1, sustained floor | **468 of 468** cells identical |
| T3, checklist index | **10 of 11 rows** recomputed and identical; **the 11th is not assessable by construction** (the single-cell/spatial study we do not score), so it carries no index |
| T4, injection reproduction (with `--archive`) | max relative difference **1.5×10⁻¹¹** across its blocks; verdict PASS |

`python floorDecon/tests/selftest.py` (by path) is **not** supported — the module uses package-relative
imports. Use `python -m floorDecon selftest` or `python -m floorDecon.tests.selftest`.

### Note on repository size

`validation/t4_out/t4_gradient_LSC.csv` is **17.0 MB** (a 224,640-row gradient table). It is committed
deliberately: it is what makes T1 runnable without any external archive. Everything else in the
repository is under 200 KB. If you prefer a lean clone, `git clone --filter=blob:none` works, or
fetch the file from the release assets instead.

## R scripts

`R/R/` holds a numerically equivalent implementation of the criteria, the injections and the
checklist, as **plain scripts — not an R package** (there is no `DESCRIPTION`, `NAMESPACE` or `man/`;
see `R/README.md` for why we publish scripts rather than a package that would fail `R CMD check`).

```r
# from the repository root
source("R/R/criteria.R"); source("R/R/inject.R"); source("R/R/checklist.R")

thr   <- null_threshold(est0)                    # one-sided 95% bound at truth 0
b     <- fit_b(est_pos, pos_fraction)            # truth as fractions
pstar <- pstar(se0, b, n0)                       # percent
floor <- sustained_floor(level_means, thr)       # grid level
```

Cross-language parity is enforced by a test rather than asserted:

```bash
python R/tests/make_parity_data.py     # export inputs + Python's expected values
Rscript R/tests/test-parity.R          # recompute in R and compare (tol 1e-10)
# -> parity: 22 passed, 0 failed / PARITY OK
```

The R side needs `jsonlite`; all injection functions take explicit `pairs` / `mask` arguments so a
result is reproducible without sharing a random seed across languages.

## License

MIT. See `LICENSE`.

## 0.3.0 — probability calibration

New functions `rank_cutoff`, `sustained_probability_boundary`, `few_point_boundary`
and `evaluate_detection` operate on unit fractions and independent calibration/test
donors. Outputs include empirical false-positive rate, candidate LoD/LoQ,
donor-bootstrap intervals and an exact upper confidence bound for the probability
of any positive blank per donor. A finite candidate is not evidence of calibrated
FPR by itself.

CLI example (fold, donor, role=cal/test, level, estimate_cell, target, method):

```
python -m floorDecon probability --gradient predictions.csv --out probability --group-cols target,method
```

Legacy C2 and p* retain their original API. Every calibration and validation donor must provide a known blank, and validation donors must share a complete concentration grid. Cross-fold donor-event bounds are descriptive when reference reuse induces dependence.
The R supplement provides rank cutoff, sustained probability boundary and local
few-point approximation; the full donor-level evaluator and CLI are in Python.
