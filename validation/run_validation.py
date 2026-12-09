# -*- coding: utf-8 -*-
"""Toolkit validation: T1 (criteria), T2 (reference dropout), T3 (checklist), T4 (injection).

Each test compares the toolkit against **values archived with the manuscript**, not against the
toolkit's own output — otherwise it would only prove self-consistency.

Running from a fresh clone:

    python validation/run_validation.py
        T1 and T3 run against the copies shipped in validation/ (no external data needed).
        T2 and T4 need the archived mixture caches, which are not in the repository; they are
        skipped with a printed reason. Pass --archive <path to the results archive> to run them.

    python validation/run_validation.py --archive /path/to/archive
        All four blocks run.

    python validation/run_validation.py --skip-t4        # skip the ~2.5 min solver re-run

中文：工具包验收。T1/T3 用仓库内附带的副本即可运行；T2/T4 需要存档中的混合矩阵缓存，
不在仓库内，缺省跳过并打印原因。给定 --archive 时四块全跑。
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from floorDecon import evaluate_gradient, compliance_index   # noqa: E402

ITEMS = ("I1", "I2", "I3", "I4", "I5", "I6")

# In-repository copies (present in a clone). 仓库内副本。
REPO_GRADIENT = os.path.join(HERE, "t4_out", "t4_gradient_LSC.csv")
REPO_PSTAR = os.path.join(HERE, "t4_out", "t4_pstar_cells.csv")
REPO_CHECKLIST = os.path.join(HERE, "toolkit_checklist.csv")            # 已发布的指数
REPO_CHECKLIST_ITEMS = os.path.join(HERE, "toolkit_checklist_items.csv")  # 逐项分数（T3 由此重算）

# Archive-relative locations (only when --archive is given). 仅当给出 --archive 时使用。
ARC_GRADIENT = os.path.join("32_E3_violations_2026-12-05", "e3_gradient_LSC_none.csv")
ARC_PSTAR = os.path.join("32_E3_violations_2026-12-05", "e3_pstar_cells.csv")
ARC_CHECKLIST = os.path.join("01_数据表", "reporting_checklist_scores.csv")
ARC_CHECKLIST_ITEMS = ARC_CHECKLIST   # 存档里逐项与指数同一张表


def first_existing(*cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def read_gradient(path):
    """Read a gradient table and normalise the violation column to ``viol``.

    不同归档用不同列名记录条件（``viol`` 或 ``cond``）；统一成 ``viol`` 再筛选。
    """
    d = pd.read_csv(path)
    if "viol" in d.columns:
        return d
    if "cond" in d.columns:
        return d.rename(columns={"cond": "viol"})
    raise SystemExit("no violation column ('viol' or 'cond') in %s" % path)


def t1_pstar(gradient_path, pstar_path):
    """T1: recompute p* and the sustained floor on the archived 'none' gradient, cell by cell."""
    d = read_gradient(gradient_path)
    d = d[(d.viol == "none") & (d.target.astype(str) == d.ct.astype(str))]
    out = evaluate_gradient(d, level_col="level_pct", est_col="frac_est",
                            truth_col="p_nuc", group_cols=("donor", "method", "ct"))
    a = read_gradient(pstar_path)
    a = a[a.viol == "none"]
    J = out.merge(a, on=["donor", "method", "ct"], suffixes=("_tool", "_arc"), how="inner")
    both = J[np.isfinite(J.p_star_tool) & np.isfinite(J.p_star_arc)].copy()
    rel = np.abs(both.p_star_tool - both.p_star_arc) / np.abs(both.p_star_arc)
    fl = J[np.isfinite(J.floor_sustained) & np.isfinite(J.floor)]
    identical = int((fl.floor_sustained == fl.floor).sum())
    res = dict(n_groups_compared=int(len(both)),
               n_groups_toolkit=int(len(out)), n_groups_archive=int(len(a)),
               pstar_max_abs_rel_diff=float(rel.max()),
               pstar_median_abs_rel_diff=float(rel.median()),
               floor_identical=identical, floor_compared=int(len(fl)))
    print("T1 criteria: %d groups (toolkit %d / archive %d)"
          % (res["n_groups_compared"], res["n_groups_toolkit"], res["n_groups_archive"]))
    print("   p* max relative difference = %.3e, median = %.3e"
          % (res["pstar_max_abs_rel_diff"], res["pstar_median_abs_rel_diff"]))
    print("   sustained floor identical = %d/%d" % (identical, len(fl)))
    return res


def t3_checklist(items_path, index_path):
    """T3: recompute the 0-3 index from the per-item scores and compare with the published index.

    从逐项分数重算指数，再与已发布的指数逐行比对。不可评估项（NaN）不进分母，
    这与稿件 §3.13 的计分法一致——所以"11 行"里必有 1 行因构造而不可评估。
    """
    d = pd.read_csv(items_path)
    rows = []
    for r in d.itertuples(index=False):
        sc = {k: (None if not np.isfinite(getattr(r, k)) else float(getattr(r, k)))
              for k in ITEMS}
        rows.append(dict(ref=r.ref, tool=compliance_index(sc)))
    R = pd.DataFrame(rows)
    idx = pd.read_csv(index_path)[["ref", "compliance_index_0_3"]]
    R = R.merge(idx, on="ref", how="left").rename(columns={"compliance_index_0_3": "arc"})
    both = R[np.isfinite(R.tool) & np.isfinite(R.arc)]
    nan_rows = int((~np.isfinite(R.arc)).sum())
    diff = float(np.abs(both.tool - both.arc).max()) if len(both) else float("nan")
    res = dict(checklist_rows=int(len(R)), checklist_identical=int(len(both)),
               checklist_nan_rows=nan_rows, checklist_max_abs_diff=diff)
    print("T3 checklist: %d rows, %d recomputed and identical, %d not assessable by "
          "construction, max abs diff = %.3e" % (len(R), len(both), nan_rows, diff))
    return res


def t2_reference_missing(archive):
    """T2: reproduce the archived drop-one-type floor shift (needs the archived caches)."""
    p = subprocess.run([sys.executable, os.path.join(HERE, "t2_reference_missing.py"),
                        "--archive", archive], capture_output=True, text=True)
    print(p.stdout.strip() or p.stderr.strip())
    out = {}
    fp = os.path.join(HERE, "t2_summary.json")
    if os.path.exists(fp):
        out = json.load(open(fp, encoding="utf-8"))
    out["t2_rc"] = int(p.returncode)
    return out


def t4_inject(archive):
    """T4: bit-for-bit reproduction of the archived V6 injection (needs the caches, ~2.5 min)."""
    p = subprocess.run([sys.executable,
                        os.path.join(HERE, "t4_inject_reproduction.py"),
                        "--archive", archive], capture_output=True, text=True)
    print(p.stdout.strip() or p.stderr.strip())
    out = {}
    fp = os.path.join(HERE, "t4_summary.json")
    if os.path.exists(fp):
        out = json.load(open(fp, encoding="utf-8"))
    out["t4_rc"] = int(p.returncode)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Validate floorDecon against the values archived with the manuscript.")
    ap.add_argument("--archive", default="",
                    help="path to the results archive (enables T2 and T4)")
    ap.add_argument("--gradient", default="", help="gradient table for T1")
    ap.add_argument("--pstar", default="", help="archived p* table for T1")
    ap.add_argument("--checklist", default="", help="archived checklist scores for T3")
    ap.add_argument("--skip-t2", action="store_true")
    ap.add_argument("--skip-t4", action="store_true")
    a = ap.parse_args()

    archive = a.archive or ""
    arc_ok = bool(archive) and os.path.isdir(archive)

    grad = first_existing(a.gradient,
                          os.path.join(archive, ARC_GRADIENT) if arc_ok else None,
                          REPO_GRADIENT)
    ps = first_existing(a.pstar,
                        os.path.join(archive, ARC_PSTAR) if arc_ok else None,
                        REPO_PSTAR)
    chk = first_existing(a.checklist,
                         os.path.join(archive, ARC_CHECKLIST) if arc_ok else None,
                         REPO_CHECKLIST)
    items = first_existing(a.checklist and os.path.join(os.path.dirname(a.checklist),
                                                        "toolkit_checklist_items.csv"),
                           REPO_CHECKLIST_ITEMS)
    if not (grad and ps and chk):
        raise SystemExit("cannot locate validation inputs; pass --archive or "
                         "--gradient/--pstar/--checklist")

    def rel(p):
        try:
            return os.path.relpath(p, os.path.dirname(HERE))
        except ValueError:
            return p

    res = dict(reference_gradient=rel(grad), reference_pstar=rel(ps),
               reference_checklist=rel(chk),
               note=("T1/T3 use the copies shipped in validation/; T2/T4 need the archived "
                     "mixture caches and are skipped unless --archive is given."))
    print("inputs:\n  %s\n  %s\n  %s\n" % (rel(grad), rel(ps), rel(chk)))

    res.update(t1_pstar(grad, ps))
    res.update(t3_checklist(items, chk))

    skipped = []
    if a.skip_t2 or not arc_ok:
        skipped.append("T2")
        res["t2_rc"] = 0
        if not a.skip_t2:
            print("T2 skipped: needs the archived drop-one caches; pass --archive <path>")
    else:
        res.update(t2_reference_missing(archive))

    if a.skip_t4 or not arc_ok:
        skipped.append("T4")
        res["t4_rc"] = 0
        if not a.skip_t4:
            print("T4 skipped: needs the archived mixture caches; pass --archive <path>")
    else:
        res.update(t4_inject(archive))

    from floorDecon.tests.selftest import run as selfrun
    assert selfrun() == 0
    res["selftest_assertion_groups"] = 17
    res["skipped_blocks"] = skipped

    with open(os.path.join(HERE, "validation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\nwrote validation_summary.json")

    ok = (res["pstar_max_abs_rel_diff"] < 1e-9
          and res["floor_identical"] == res["floor_compared"]
          and res["checklist_max_abs_diff"] == 0.0
          and res.get("t2_rc", 0) == 0
          and res.get("t4_rc", 0) == 0)
    print("overall: %s%s" % ("PASS" if ok else "FAIL",
                             ("  (skipped: %s)" % ", ".join(skipped)) if skipped else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
