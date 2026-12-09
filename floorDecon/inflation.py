"""floorDecon.inflation -- inflation table for violation injection (delta summary).

Paired comparison of per-cell p* / floor between a "violation" and a "baseline" condition.
A cell is defined by the group columns; delta = log(p*_violation) - log(p*_baseline).

Hard rule: deltas from different baselines (e.g. 6 types in a common gene space vs 8 types in
the full gene space) must not be compared across pairs; statistics are computed within one pair.
"""
import numpy as np
import pandas as pd
from scipy import stats


def summarize(base_df, var_df, key, base_ps="p_star", base_fl=None,
              var_ps="p_star", var_fl=None, min_n=6):
    """Paired summary of the delta for one (base, variant) pair.

    Input: two DataFrames, both with the key columns and a p_star column (floor column optional).
    Returns: dict(n, delta_mean, delta_median, p_star_ratio_med, raised_frac,
              floor_up, floor_same, wilcoxon_p)
    """
    key = list(key)
    b = base_df.set_index(key)
    v = var_df.set_index(key)
    J = pd.DataFrame({"b_ps": b[base_ps], "c_ps": v[var_ps]})
    if base_fl and var_fl and base_fl in b.columns and var_fl in v.columns:
        J["b_fl"] = b[base_fl]
        J["c_fl"] = v[var_fl]
    J = J.dropna(subset=["b_ps", "c_ps"])
    J = J[(J.b_ps > 0) & (J.c_ps > 0)]
    if len(J) < min_n:
        return dict(n=int(len(J)), note="fewer than %d comparable cells; no statistics" % min_n)
    d = np.log(J.c_ps.values) - np.log(J.b_ps.values)
    w = stats.wilcoxon(d) if np.any(d != 0) else None
    out = dict(n=int(len(J)), delta_mean=float(d.mean()), delta_median=float(np.median(d)),
               p_star_ratio_med=float(np.median(J.c_ps.values / J.b_ps.values)),
               raised_frac=float((d > 0).mean()),
               wilcoxon_p=float(w.pvalue) if w is not None else float("nan"))
    if "b_fl" in J.columns:
        fld = J.c_fl.values - J.b_fl.values
        out.update(floor_up=float(np.nanmean(fld > 0)),
                   floor_same=float(np.nanmean(fld == 0)))
    return out


def table(pairs):
    """pairs: [(label, dict_from_summarize), ...] -> DataFrame (for printing / writing)."""
    return pd.DataFrame([dict(label=lbl, **d) for lbl, d in pairs])
