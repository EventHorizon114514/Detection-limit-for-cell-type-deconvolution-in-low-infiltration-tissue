# 1. Detection limit from an injection gradient

**Input**: a table of replicates per true fraction, including a true-zero row. The criterion's
threshold comes from that zero row — the value the solver reports when the target is absent — so
without it nothing can be computed.

```python
import numpy as np
from floorDecon import criteria

levels = np.array([0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0])
est = {lv: np.array([...]) for lv in levels}          # fractions, one array per level

thr = criteria.null_threshold(est[0.0])               # mean0 + t(0.95, n0-1) * SE0 / sqrt(n0)
POS = [lv for lv in levels if 0 < lv <= 3.0]           # 0.1, 0.3, 1.0, 3.0
b = criteria.fit_b([est[lv].mean() for lv in POS],      # estimates AT those levels
                   [lv / 100.0 for lv in POS])          # truth as FRACTIONS
p_star = criteria.pstar(est[0.0].std(ddof=1), b, n0=len(est[0.0]))   # percent
floor = criteria.sustained_floor({lv: est[lv].mean() for lv in levels}, thr, levels=levels)
```

## Unit chain

| quantity | unit | note |
|---|---|---|
| `est`, `se0` | fraction | 0.03, not 3 |
| `b` | dimensionless | fit with truth as fractions; about 1 for an unbiased solver |
| `p_star` | percent | returned by `pstar()` |
| `floor`, `ceiling_to_grid` | grid level (percent) | rounded up to the nearest grid step |

Feed percentages into `fit_b` and `b` becomes 100x too small, so `p_star` becomes 100x too large.
The symptom is easy to spot: **`b` far from 1**. With the example data above, fractions give
`b = 1.0095` and `p* = 0.334 %`; percentages give `b = 0.0101` and `p* = 33.4 %`.

Note also which *estimate* you pair with which truth: index levels by their own value
(`est[0.1]`), never by `int(round(truth * 100))` — with truth in fractions that expression collapses
0.001 and 0.003 onto level 0 and silently fits the zero level against a non-zero truth.

## Grid versus continuous

`sustained_floor` returns a grid level (0.1, 0.3, 1, 3, 5, 7, 10, 20, 40). Adjacent steps differ by
factors of up to 20, so differences between grid floors are not effect sizes. Use `p_star` for any
comparison, and report it with an interval.

## Degenerate cells are NaN, never 0

`pstar()` returns `NaN` when `b <= 0`, `SE0 == 0`, or `n0 < 2`. A silent 0 reads as "no detection
limit" and corrupts every downstream average. In the manuscript's grid, 152 of 468 cells (32.5 %)
have `SE0 == 0`; they are flagged and dropped from paired comparisons, not treated as zero.
