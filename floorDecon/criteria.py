"""floorDecon.criteria -- pure functions implementing the detection-limit criteria.

C2 threshold       thr   = mean(estimates at truth 0) + t(0.95, n0-1) * SE0
continuous bound   p*    = t(0.95, n0-1) * SE0 / b    b = OLS slope of positive-level est on truth
grid floor         floor = smallest grid level g with p* <= g
sustained criterion floor_sustained = lowest level l such that l and every higher level exceed thr

Units: se0 and est share one unit (usually a fraction 0-1); p* is returned as a percentage.
Degeneracy: b <= 0 or n0 < 2 gives p* = NaN and is flagged in evaluate_gradient;
          ceiling_to_grid maps NaN to the largest grid level (the gridded form of
          "bound not measurable", not "the floor equals the maximum").
"""
import numpy as np
import pandas as pd
from scipy import stats

GRID_DEFAULT = (0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0)
ALPHA_DEFAULT = 0.95


def t_quantile(n0, alpha=ALPHA_DEFAULT):
    """One-sided alpha t quantile; n0 = number of replicates at truth 0."""
    if n0 < 2:
        return np.nan
    return float(stats.t.ppf(alpha, n0 - 1))


def null_threshold(est_at_zero, alpha=ALPHA_DEFAULT):
    """One-sided upper bound on the mean of the null distribution."""
    x = np.asarray(est_at_zero, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(x.mean() + t_quantile(len(x), alpha) * x.std(ddof=1) / np.sqrt(len(x)))


def fit_b(est_pos, truth_pos):
    """Gain b = OLS slope of positive-level estimates on the true fraction (intercept included).

    Returns NaN if there are fewer than 3 points, any non-finite value, or zero variance in truth.
    """
    e = np.asarray(est_pos, dtype=float)
    t = np.asarray(truth_pos, dtype=float)
    if len(e) < 3 or not (np.isfinite(e).all() and np.isfinite(t).all()) or np.ptp(t) <= 0:
        return float("nan")
    X = np.column_stack([np.ones(len(e)), t])
    beta, *_ = np.linalg.lstsq(X, e, rcond=None)
    return float(beta[1])


def pstar(se0, b, n0, alpha=ALPHA_DEFAULT, to_percent=True):
    """Continuous detection bound p_star; NaN when b <= 0 or n0 < 2 (never read it as 0)."""
    if not np.isfinite(se0) or not np.isfinite(b) or b <= 0 or n0 < 2:
        return float("nan")
    v = t_quantile(n0, alpha) * float(se0) / float(b)
    return float(v * 100.0) if to_percent else float(v)


def ceiling_to_grid(p, grid=GRID_DEFAULT):
    """Round the continuous bound up to a grid level."""
    g = np.asarray(sorted(grid), dtype=float)
    if p is None or not np.isfinite(p):
        return float(g.max())
    for v in g:
        if p <= v:
            return float(v)
    return float(g.max())


def sustained_floor(level_means, threshold, levels=None):
    """Sustained criterion: lowest level l whose own and all higher existing means exceed threshold."""
    if not np.isfinite(threshold):
        return float("nan")
    ks = sorted(level_means.keys()) if levels is None else sorted(levels)
    ks = [k for k in ks if k in level_means]
    for i, l in enumerate(ks):
        if l <= 0:
            continue
        tail = [q for q in ks[i:] if q in level_means]
        if tail and all(level_means[q] > threshold for q in tail):
            return float(l)
    return float("nan")


def evaluate_gradient(df, level_col="level_pct", est_col="frac_est",
                      truth_col="p_nuc", group_cols=("donor", "method", "ct"),
                      grid=GRID_DEFAULT, alpha=ALPHA_DEFAULT):
    """Compute p*, both floor variants and degeneracy flags for every group.

    Parameters
    ----
    df        : long table, one row per (group x level x replicate) estimate
    level_col : true-fraction column (percent, including level 0)
    est_col   : estimate column (same unit as the truth)
    truth_col : true fraction used to fit b (usually p_nuc); b = NaN if absent
    group_cols: grouping columns

    Returned columns: group_cols + n0 / mean0 / se0 / thr / b / p_star / floor_grid /
            floor_sustained / flag_b_nonpositive / flag_se0_zero / flag_low_reps
    """
    group_cols = list(group_cols)
    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_cols, key))
        z = g[g[level_col] == 0]
        rec["n0"] = int(len(z))
        rec["mean0"] = float(z[est_col].mean()) if len(z) else float("nan")
        rec["se0"] = (float(z[est_col].std(ddof=1) / np.sqrt(len(z)))
                      if len(z) >= 2 else float("nan"))
        rec["thr"] = null_threshold(z[est_col].values, alpha)
        pos = g[g[level_col] > 0]
        rec["b"] = float("nan")
        if truth_col in pos.columns:
            rec["b"] = fit_b(pos[est_col].to_numpy(float), pos[truth_col].to_numpy(float))
        rec["p_star"] = pstar(rec["se0"], rec["b"], rec["n0"], alpha)
        rec["floor_grid"] = ceiling_to_grid(rec["p_star"], grid)
        rec["floor_sustained"] = sustained_floor(
            g.groupby(level_col)[est_col].mean().to_dict(), rec["thr"])
        rec["flag_b_nonpositive"] = bool(not np.isfinite(rec["b"]) or rec["b"] <= 0)
        rec["flag_se0_zero"] = bool(np.isfinite(rec["se0"]) and rec["se0"] == 0)
        rec["flag_low_reps"] = bool(rec["n0"] < 2)
        rows.append(rec)
    return pd.DataFrame(rows)
