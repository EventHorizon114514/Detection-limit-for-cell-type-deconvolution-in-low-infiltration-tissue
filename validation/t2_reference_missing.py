# -*- coding: utf-8 -*-
"""T2 验收：参考缺失（剔除 1 个类型）时下限均值必须从 1.3781 升到 1.6422。

对照口径（正文 §3.32 / 补充材料 S1）：
  LSC，剔除 1 个类型 × 8 组合 → 8 × 7 目标 × 2 设计 × 4 算法 = 448 格
  下限用持续判据（C2），按 (target, design, method) 分组、供体合并
  均值 base -> drop：1.3781 -> 1.6422；配对 Wilcoxon p = 7.809179e-09

用法： python t2_reference_missing.py [--archive <结果存档根>] [--tol 1e-3]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from floorDecon import evaluate_gradient          # noqa: E402

EXP_BASE = 1.3781     # 验收值（正文 §3.32）
EXP_DROP = 1.6422
EXP_P = 7.809179e-09


def floors(grad_path):
    d = pd.read_csv(grad_path)
    d = d[d.target == d.ct]
    out = evaluate_gradient(d, group_cols=("target", "design", "method"))
    return out[["target", "design", "method", "floor_sustained"]].rename(
        columns={"floor_sustained": "floor"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    root = a.archive or os.path.abspath(os.path.join(HERE, "..", ".."))
    base_fp = os.path.join(root, "17_LSC_dropone_2026-12-03", "drop_none",
                           "gradient_LSC_base.csv")
    drops = sorted(glob.glob(os.path.join(root, "17_LSC_dropone_2026-12-03",
                                          "drop_*", "gradient_LSC_base.csv")))
    drops = [p for p in drops if os.path.basename(os.path.dirname(p)) != "drop_none"]
    if not os.path.exists(base_fp) or len(drops) != 8:
        print("SKIP：找不到 base 或 drop 不足 8 个（base=%s, drops=%d）"
              % (os.path.exists(base_fp), len(drops)))
        return 2
    b = floors(base_fp).set_index(["target", "design", "method"])
    rows = []
    for p in drops:
        v = floors(p).set_index(["target", "design", "method"])
        J = b.join(v, how="inner", lsuffix="_b", rsuffix="_d").dropna()
        rows.append(J)
    A = pd.concat(rows)
    n = len(A)
    mb = float(A.floor_b.mean())
    md = float(A.floor_d.mean())
    w = stats.wilcoxon(A.floor_d.values, A.floor_b.values)
    ok_b = abs(mb - EXP_BASE) <= a.tol
    ok_d = abs(md - EXP_DROP) <= a.tol
    ok_n = n == 448
    print("T2 参考缺失：%d 格（应为 448）" % n)
    print("  下限均值 base = %.4f（验收 %.4f，差 %+.4f）%s"
          % (mb, EXP_BASE, mb - EXP_BASE, "OK" if ok_b else "FAIL"))
    print("  下限均值 drop = %.4f（验收 %.4f，差 %+.4f）%s"
          % (md, EXP_DROP, md - EXP_DROP, "OK" if ok_d else "FAIL"))
    print("  配对 Wilcoxon p = %.6e（存档 %.6e）" % (w.pvalue, EXP_P))
    print("  升高格占比 = %.4f" % float((A.floor_d > A.floor_b).mean()))
    return 0 if (ok_b and ok_d and ok_n) else 1


if __name__ == "__main__":
    raise SystemExit(main())
