# 2. Injecting a reference-side violation

**Input**: a signature matrix `S` shaped **(cell types x genes)**, non-negative and finite.

Two things trip people up:

- **Orientation.** `nnls` wants rows = equations, so this package uses types x genes. Transpose if
  your pipeline is the other way round.
- **Return shape.** Every injection returns `(perturbed_matrix, diagnosis)`. Unpacking only the
  matrix leaves you passing a tuple downstream, which fails with
  `inhomogeneous shape after 1 dimensions, detected shape was (2,)`.

```python
import numpy as np
from floorDecon import inject

S  = np.load("signature.npy")      # types x genes
L  = np.load("gene_length_bp.npy") # length = n_genes
bg = S.mean(0)                     # per-gene tissue mean -> vector, not a matrix

S_amb, i_amb = inject.ambient_contamination(S, 0.01, background=bg)
S_len, i_len = inject.length_bias(S, L, kappa=0.072, reference="median")
S_mix, i_mix = inject.annotation_column_mix(S, 0.10, rng=np.random.default_rng(42))
S_drp, i_drp = inject.gene_dropout(S, frac=0.10, rng=np.random.default_rng(42), mode="zero")
S_sz , i_sz  = inject.cell_size_equalize(S, mass=np.array([1.0, 2.0, 0.5, 1.5]))
```

Fix the RNG seed: `annotation_column_mix` and `gene_dropout` are random, and an unseeded null result
cannot be traced.

## Reading the diagnosis

| field | meaning | warning sign |
|---|---|---|
| `col_cos_median` | median column cosine similarity before/after | close to 1 can mean the injection barely did anything |
| `col_cos_min` | same, minimum | median high but min low: a few columns were destroyed |
| `frac_genes_changed` | share of genes touched | 0 means a no-op |
| `max_abs_rel_change` | largest relative change | spots individual extremes being amplified |

A worked example from the manuscript: annotation mixing (V5) leaves the overall ratio at 1.0016,
which looks like "no effect", while 5 of 8 cell types lose a defined `p*` entirely. Aggregate
ratios hide per-type collapse; always check `col_cos_min` and the per-type output.

## Calibrating kappa

`kappa` is not a free knob. Set it from a measured span, then quote the span with the number.

- With a median gene span of 22,706 bp, `kappa = 1` gives a 1.3e11-fold weight span between the 1st
  and 99th percentile of gene length. No measurement supports that.
- Measure the per-gene nucleus-to-bulk ratio span in paired libraries instead (6.37-fold in the
  manuscript) and solve for the equivalent `kappa` (0.072, giving a 6.31-fold weight span).
- Values of 0.25 and 1 are useful only as upper dose points; label them as such.

## Violation map

| id | violation | function |
|---|---|---|
| V2 | ambient RNA | `ambient_contamination` |
| V3 | cell size / RNA content | `cell_size_equalize` |
| V4 | gene length (3' decay) | `length_bias` |
| V5 | annotation mixing | `annotation_column_mix` |
| V6 | missing reference genes | `gene_dropout` |
| V7 | wrong tissue (column swap) | `replace_columns` |
| V8 | cross-modality gene blend | `blend_genes` |

Donor leakage is not a reference-side injection; it is implemented by the mixing design itself.
For any injection you build by hand, `inject.diagnose(S_old, S_new, name=...)` returns the same
diagnostic fields.
