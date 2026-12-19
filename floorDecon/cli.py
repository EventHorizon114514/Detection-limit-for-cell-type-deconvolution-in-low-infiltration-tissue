"""floorDecon command-line entry point.

  python -m floorDecon floor     --gradient grad.csv --out floor.csv
  python -m floorDecon checklist --table scores.csv --out scored.csv
  python -m floorDecon checklist --json one.json
  python -m floorDecon selftest
  python -m floorDecon verify    --gradient grad.csv        # recompute p* and verify
"""
import argparse
import json

import numpy as np
import pandas as pd

from .criteria import (GRID_DEFAULT, evaluate_gradient, pstar, t_quantile,
                       ceiling_to_grid, sustained_floor)
from .checklist import ITEMS, compliance_index, score_report


def _cmd_floor(a):
    df = pd.read_csv(a.gradient)
    if a.only_target_eq_ct:
        if not {a.target_col, a.ct_col} <= set(df.columns):
            raise SystemExit("--only-target-eq-ct requires both %s and %s" % (a.target_col, a.ct_col))
        df = df[df[a.target_col] == df[a.ct_col]]
    out = evaluate_gradient(df, level_col=a.level_col, est_col=a.est_col,
                            truth_col=a.truth_col,
                            group_cols=tuple(a.group_cols.split(",")),
                            grid=tuple(a.grid) if a.grid else GRID_DEFAULT,
                            alpha=a.alpha)
    out.to_csv(a.out, index=False)
    n_deg = int((out.flag_b_nonpositive | out.flag_low_reps).sum())
    print("wrote %s: %d groups, of which %d have b<=0 or too few replicates (p* set to NaN)"
          % (a.out, len(out), n_deg))
    print("note: floor_grid and p_star are different scales; do not compare their magnitudes.")


def _cmd_checklist(a):
    if a.json:
        sc = json.load(open(a.json, encoding="utf-8"))
        print(json.dumps(score_report(sc, ref=a.json), ensure_ascii=False, indent=2))
        return
    d = pd.read_csv(a.table)
    colmap = {}
    for k in ITEMS:
        cand = [c for c in d.columns if c.startswith(k + "_") or c == k]
        if cand:
            colmap[k] = cand[0]
    if not colmap:
        raise SystemExit("no I1_/I2_... columns found in the table")
    rows = []
    for _, r in d.iterrows():
        sc = {k: r[colmap[k]] if k in colmap else None for k in ITEMS}
        rep = score_report(sc, ref=str(r[a.ref_col]) if a.ref_col in d.columns else "")
        rep.pop("items")
        rows.append(rep)
    out = pd.DataFrame(rows)
    if a.out:
        out.to_csv(a.out, index=False)
    print(out[[c for c in ("ref", "n_assessable", "compliance_index_0_3")
               if c in out.columns]].to_string(index=False))


def _cmd_verify(a):
    """Check whether p* equals t*se0/b in the table (relative error); report the maximum."""
    d = pd.read_csv(a.gradient)
    if not {"se0", "b", "n0", "p_star"} <= set(d.columns):
        raise SystemExit("verify needs se0 / b / n0 / p_star columns")
    rec = np.array([pstar(s, b, n, a.alpha) for s, b, n in
                    zip(d.se0, d.b, d.n0)], dtype=float)
    ok = np.isfinite(rec) & np.isfinite(d.p_star.values)
    rel = np.abs(rec[ok] - d.p_star.values[ok]) / np.maximum(np.abs(d.p_star.values[ok]), 1e-300)
    print("compared %d rows; max relative error %.3e; median %.3e"
          % (int(ok.sum()), float(rel.max()) if ok.any() else float("nan"),
             float(np.median(rel)) if ok.any() else float("nan")))
    return 0 if ok.any() and rel.max() < 1e-9 else 1


def _cmd_selftest(a):
    from .tests.selftest import run
    return run()


def _cmd_probability(a):
    from .probability import evaluate_detection
    df = pd.read_csv(a.gradient)
    required = {"role", "fold", "donor", "level", a.est_col}
    if not required <= set(df.columns):
        raise SystemExit(f"probability requires {sorted(required)}")
    df = df.rename(columns={a.est_col:"estimate"})
    if not set(df.role) <= {"cal","test"}:
        raise SystemExit("role must be cal or test")
    keys = a.group_cols.split(",") if a.group_cols else []
    groups = df.groupby(keys, dropna=False) if keys else [((), df)]
    summary, curves, thresholds = [], [], []
    for key, g in groups:
        if not isinstance(key, tuple):
            key=(key,)
        meta=dict(zip(keys,key))
        result=evaluate_detection(g[g.role=="cal"],g[g.role=="test"],alpha=a.alpha,
            power=a.power,abs_tol=a.abs_tol,rel_tol=a.rel_tol,policy=a.policy,bootstrap=a.bootstrap)
        curve=result.pop("curves")
        cutoff=result.pop("thresholds")
        summary.append({**meta,**result})
        if len(curve):
            curves.append(curve.assign(**meta))
        thresholds.append(cutoff.assign(**meta))
    pd.DataFrame(summary).to_csv(a.out+"-summary.csv",index=False)
    (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame()).to_csv(a.out+"-curves.csv",index=False)
    pd.concat(thresholds,ignore_index=True).to_csv(a.out+"-thresholds.csv",index=False)
    print(f"wrote {len(summary)} groups to {a.out}-summary.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="floorDecon")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("floor", help="gradient table -> per-group p* / floor")
    f.add_argument("--gradient", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--level-col", default="level_pct")
    f.add_argument("--est-col", default="frac_est")
    f.add_argument("--truth-col", default="p_nuc")
    f.add_argument("--group-cols", default="donor,method,ct")
    f.add_argument("--grid", nargs="*", type=float, default=None)
    f.add_argument("--alpha", type=float, default=0.95)
    f.add_argument("--only-target-eq-ct", action="store_true",
                   help="keep only mixtures with target == ct (the per-type convention)")
    f.add_argument("--target-col", default="target")
    f.add_argument("--ct-col", default="ct")
    f.set_defaults(func=_cmd_floor)

    c = sub.add_parser("checklist", help="score a paper against the reporting checklist")
    c.add_argument("--table", default=None)
    c.add_argument("--json", default=None)
    c.add_argument("--out", default=None)
    c.add_argument("--ref-col", default="ref")
    c.set_defaults(func=_cmd_checklist)

    v = sub.add_parser("verify", help="verify p* = t*se0/b")
    v.add_argument("--gradient", required=True)
    v.add_argument("--alpha", type=float, default=0.95)
    v.set_defaults(func=_cmd_verify)

    s = sub.add_parser("selftest", help="built-in self-test")
    s.set_defaults(func=_cmd_selftest)

    q = sub.add_parser("probability", help="independent calibration/test probability evaluation")
    q.add_argument("--gradient", required=True)
    q.add_argument("--out", required=True, help="output file prefix")
    q.add_argument("--group-cols", default="target,method")
    q.add_argument("--est-col", default="estimate_cell")
    q.add_argument("--alpha", type=float, default=.05)
    q.add_argument("--power", type=float, default=.90)
    q.add_argument("--abs-tol", type=float, default=.001)
    q.add_argument("--rel-tol", type=float, default=.25)
    q.add_argument("--policy", choices=["pooled","donor_rank_max"], default="pooled")
    q.add_argument("--bootstrap", type=int, default=500)
    q.set_defaults(func=_cmd_probability)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
