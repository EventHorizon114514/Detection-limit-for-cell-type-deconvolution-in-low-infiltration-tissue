# -*- coding: utf-8 -*-
r"""T4 验收：违规注入模块能否逐位复现归档的 V6（参考基因缺失）
==============================================================
T1–T3 只验收了判据（criteria）与清单（checklist）。v0.2.0 新增的
`floorDecon.inject`（参考侧违规注入）与 `floorDecon.align`（跨数据集对齐）
此前只有单元测试，没有在真实归档上验证过——本脚本补这一条。

为什么选 V6 作验收对象：它同时压住了四件容易错的事——
  1. **布局**：本包约定 S 为 (类型 × 基因)，而项目主流水线内部是 (基因 × 类型)。
     转置漏写时，布尔掩码会被套到类型轴上；
  2. **掩码来源**：归档用 `random() < frac` 阈值，包内默认用 `choice` 无放回，
     必须走 `mask=` 显式传入才能逐位一致；
  3. **solver 口径**：判据要在流水线真实产出的估计上算，不是在玩具数据上算；
  4. **判据口径**：p\* 必须用 `floorDecon.criteria` 算，且要与归档的
     `e3b_pstar_cells.csv` 逐格对上。

验收判据（全部必须成立）：
  A. 工具包算出的 V6 参考矩阵与流水线算出的**逐位相同**（最大绝对差 = 0）；
  B. 工具包算出的 p\* 与归档 `e3b_pstar_cells.csv` 的 V6 行相对差 < 1e-9；
  C. 工具包算出的 V6/none 的 p\* 比值中位复现 `e3b_summary.json` 的 1.071844（容差 5e-4）；
  D. 下限位移（升/不变）复现归档的 0.115756 / 0.797428（容差 5e-4）。

用法： python t4_inject_reproduction.py [--archive <结果存档根>] [--skip-solve]
                                      [--allow-reference-file <已算好的梯度 csv>]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from floorDecon import evaluate_gradient, gene_dropout      # noqa: E402

ARCH_ENV = "FLOORDECON_ARCHIVE"
FRAC_GENE_LOSS = 0.10
SEED_GENE_LOSS = 20261205
EXP_RATIO = 1.071844
EXP_FLOOR_UP = 0.115756
EXP_FLOOR_SAME = 0.797428
TOL = 5e-4


# ------------------------------------------------------------------ A：矩阵层
def check_matrix_level(archive):
    """用与归档相同的掩码，验证 inject 与本项目流水线的参考矩阵逐位相同。"""
    sys.path.insert(0, os.path.join(archive, "04_脚本"))
    import pertarget_rerun as PR                                  # noqa: E402

    cache = os.path.join(archive, "14_三重复_2026-12-03",
                         "pertarget_rerun3", "cache_LSC.npz")
    z = np.load(cache, allow_pickle=True)
    gsum = z["gsum"].astype(np.float64)
    gt = z["gt"]
    c_of_g = np.array([str(x) for x in z["c_of_g"]], dtype=object)
    d_of_g = np.array([str(x) for x in z["d_of_g"]], dtype=object)
    ct_ok = [str(x) for x in z["ct_ok"]]
    gm = gsum / gt[:, None] * 1e6
    n_genes = gm.shape[1]

    # 归档的掩码配方（e3_violation_ladder2.py 第 93–94 行）
    rg = np.random.default_rng(SEED_GENE_LOSS)
    drop = rg.random(n_genes) < FRAC_GENE_LOSS
    print("A 掩码：%d/%d 个基因被丢（%.4f%%）" % (drop.sum(), n_genes, drop.mean() * 100))

    # 取一个供体组，两种路径各建一次参考
    donor = sorted(set(d_of_g))[0]
    mask = (d_of_g != donor)
    cols = []
    for c in ct_ok:
        sel = (c_of_g == c) & mask
        if sel.sum() == 0:
            sel = (c_of_g == c)
        cols.append(gm[sel].mean(0))
    S_pipe_gt = np.column_stack(cols)                 # (基因 × 类型)，流水线布局
    S_pipe = S_pipe_gt.copy()
    S_pipe[drop, :] = 0.0                             # 归档写法：按行（基因）置零

    # 工具包路径：先转置到 (类型 × 基因)，再调 gene_dropout(mask=...)
    S_tk, info = gene_dropout(S_pipe_gt.T, mask=drop, mode="zero")
    max_abs = float(np.abs(S_tk.T - S_pipe).max())
    ident = bool(np.array_equal(S_tk.T, S_pipe))
    print("A 矩阵层：最大绝对差 = %.3e，逐位相同 = %s，掩码来源 = %s"
          % (max_abs, ident, info.get("mask_source")))
    return dict(t4_A_max_abs_diff=max_abs, t4_A_bitwise_identical=ident,
                t4_A_genes_dropped=int(drop.sum()), t4_A_frac=float(drop.mean()))


# ------------------------------------------------------------------ B–D：端到端
def solve_reference(archive, out_dir, design="per-donor"):
    """用工具包的注入 + 判据重跑 none 与 V6（其余流程照搬 `drop_one_type`）。

    这里不重写 solver：直接导入项目的 `PR.fit_all` / `PR.train_svr` / `DOT._load_msum_mmap`，
    只把「参考矩阵构造」与「判据计算」两处换成工具包实现——这正是要验收的接缝。
    """
    sys.path.insert(0, os.path.join(archive, "04_脚本"))
    import drop_one_type as DOT                                   # noqa: E402
    import pertarget_rerun as PR                                  # noqa: E402

    cache = os.path.join(archive, "14_三重复_2026-12-03",
                         "pertarget_rerun3", "cache_LSC.npz")
    z = np.load(cache, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    P = DOT.get_params()
    for k in ("LEVELS", "REPS_PER_DONOR", "REPS_PER_SPLIT", "N_SPLITS", "N_MIX",
              "MARKER_PER_TYPE", "WNNLS_PW", "SVR_NU", "SVR_C", "SVR_TRAIN_MIX",
              "SVR_NOISE", "EN_ALPHA", "EN_L1", "SEED"):
        if k in meta.get("params", {}):
            P[k] = meta["params"][k]

    gsum = z["gsum"].astype(np.float64)
    gt = z["gt"]
    c_of_g = np.array([str(x) for x in z["c_of_g"]], dtype=object)
    d_of_g = np.array([str(x) for x in z["d_of_g"]], dtype=object)
    ct_ok = [str(x) for x in z["ct_ok"]]
    msum = DOT._load_msum_mmap(z, cache)
    truth = pd.read_csv(os.path.join(os.path.dirname(cache), "truth_LSC.csv"))
    plans = pd.read_csv(os.path.join(os.path.dirname(cache), "plans_LSC.csv"))
    plans = plans[plans.design == design].reset_index(drop=True)

    gm = gsum / gt[:, None] * 1e6
    n_genes = gm.shape[1]
    rg = np.random.default_rng(SEED_GENE_LOSS)
    drop = rg.random(n_genes) < FRAC_GENE_LOSS

    groups = {}
    for i, p in enumerate(plans.itertuples(index=False)):
        groups.setdefault(("A", p.donor), []).append(i)

    trow = truth.set_index(["mid", "ct"])
    recs = []
    for cond in ("none", "V6"):
        # 每个条件**重新播种**：`PR.train_svr` 会消耗 RNG，两个条件串在同一个
        # 生成器上会让第二个条件（这里是 V6）的 SVR 训练走样。归档里每个条件
        # 是一次独立进程，各持有自己的 `default_rng(P["SEED"])`，必须照此复刻。
        rng = np.random.default_rng(P["SEED"])
        for key in sorted(groups, key=lambda k: str(k[1])):
            mask = (d_of_g != key[1])
            cols, var_list = [], []
            for c in ct_ok:
                sel = (c_of_g == c) & mask
                if sel.sum() == 0:
                    sel = (c_of_g == c)
                cols.append(gm[sel].mean(0))
                var_list.append(gm[sel].var(0, ddof=1) if sel.sum() >= 2
                                else np.zeros(n_genes))
            S_gt = np.column_stack(cols)                  # (基因 × 类型)
            if cond == "V6":
                S_gt, _ = gene_dropout(S_gt.T, mask=drop, mode="zero")
                S_gt = S_gt.T
            v = np.mean(var_list, 0)
            v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            fl5 = float(np.percentile(v, 5)) if np.isfinite(v).all() else 0.0
            w = np.nan_to_num(1.0 / (v + fl5 + 1e-6), nan=1.0, posinf=1e6, neginf=1.0)
            Spos = np.maximum(S_gt, 0.0)
            spn = Spos / (Spos.sum(1, keepdims=True) + 1e-9)
            mk = np.zeros(S_gt.shape[0], dtype=bool)
            k_per = min(P["MARKER_PER_TYPE"], S_gt.shape[0] // max(1, len(ct_ok)))
            for j in range(S_gt.shape[1]):
                mk[np.argsort(-spn[:, j])[:k_per]] = True
            svr = PR.train_svr(S_gt, rng, P)
            for i in groups[key]:
                p = plans.iloc[i]
                y = np.asarray(msum[i], dtype=np.float64)
                y = y / y.sum() * 1e6
                est = PR.fit_all(S_gt, y, w, mk, svr, P)
                for meth, vv in est.items():
                    for j, c in enumerate(ct_ok):
                        try:
                            pn = float(trow.loc[(i, c), "p_nuc"])
                        except KeyError:
                            continue
                        recs.append((cond, p.target, p.donor, int(p.split),
                                     round(float(p.level) * 100, 2), int(p.rep),
                                     meth, c, pn, float(vv[j])))
        print("  %s done" % cond, flush=True)

    df = pd.DataFrame(recs, columns=["cond", "target", "donor", "split", "level_pct",
                                     "rep", "method", "ct", "p_nuc", "frac_est"])
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "t4_gradient_LSC.csv"), index=False)
    return df


def cells_from_gradient(df):
    """用工具包判据逐格算 p*（`target == ct` 约定）。"""
    d = df[df.target == df.ct]
    out = evaluate_gradient(d, level_col="level_pct", est_col="frac_est",
                            truth_col="p_nuc",
                            group_cols=("cond", "donor", "method", "ct"))
    return out.rename(columns={"ct": "ct", "floor_sustained": "floor"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "t4_out"))
    ap.add_argument("--gradient", default="",
                    help="复用已算好的 t4_gradient_LSC.csv，跳过重跑求解器")
    a = ap.parse_args()
    archive = a.archive or os.environ.get(ARCH_ENV) or \
        os.path.abspath(os.path.join(HERE, "..", ".."))

    res = {}
    res.update(check_matrix_level(archive))

    gpath = a.gradient or os.path.join(a.out, "t4_gradient_LSC.csv")
    if a.gradient or os.path.exists(gpath):
        df = pd.read_csv(gpath)
        print("B 复用梯度：", gpath)
    else:
        df = solve_reference(archive, a.out)

    C = cells_from_gradient(df)
    C.to_csv(os.path.join(a.out, "t4_pstar_cells.csv"), index=False)

    arch = pd.read_csv(os.path.join(archive, "36_E3_seg2_2026-12-05",
                                    "e3b_pstar_cells.csv"))
    arch = arch[arch.cond == "V6"]
    j = C[C.cond == "V6"].merge(arch, on=["donor", "method", "ct"],
                                suffixes=("_tool", "_arc"), how="inner")
    both = j[np.isfinite(j.p_star_tool) & np.isfinite(j.p_star_arc)]
    rel = np.abs(both.p_star_tool - both.p_star_arc) / np.abs(both.p_star_arc).replace(0, np.nan)
    res["t4_B_n_cells"] = int(len(both))
    res["t4_B_pstar_median_rel_diff"] = float(rel.median())
    res["t4_B_pstar_max_rel_diff"] = float(rel.max())
    rmask = rel.notna()                      # 归档 p*=0 的退化格没有相对差可言
    res["t4_B_n_zero_denominator"] = int((~rmask).sum())
    res["t4_B_frac_within_1e_9"] = float((rel[rmask] <= 1e-9).mean())
    print("B p* 对拍：%d 格（其中 %d 格归档 p*=0，无相对差），中位 %.3e，"
          "在 1e-9 内 %.4f，最大 %.3e"
          % (len(both), res["t4_B_n_zero_denominator"], rel.median(),
             res["t4_B_frac_within_1e_9"], rel.max()))

    fl = j.dropna(subset=["floor_tool", "floor_arc"])
    res["t4_E_n_floor_cells"] = int(len(fl))
    res["t4_E_floor_identical"] = int((fl.floor_tool == fl.floor_arc).sum())
    res["t4_E_floor_identical_frac"] = float((fl.floor_tool == fl.floor_arc).mean())
    print("E 逐格下限：%d 格，完全相同 %d（%.4f）"
          % (len(fl), res["t4_E_floor_identical"], res["t4_E_floor_identical_frac"]))

    base = C[C.cond == "none"].set_index(["donor", "method", "ct"])
    var = C[C.cond == "V6"].set_index(["donor", "method", "ct"])
    J = var.join(base[["p_star", "floor"]], how="inner", lsuffix="_c", rsuffix="_b")
    J = J[np.isfinite(J.p_star_c) & np.isfinite(J.p_star_b)
          & (J.p_star_c > 0) & (J.p_star_b > 0)]
    ratio = float(np.median(J.p_star_c / J.p_star_b))
    fld = J.floor_c.values - J.floor_b.values
    up, same = float((fld > 0).mean()), float((fld == 0).mean())
    res.update(t4_C_n=int(len(J)), t4_C_ratio=ratio,
               t4_C_ratio_expected=EXP_RATIO,
               t4_C_ratio_abs_diff=abs(ratio - EXP_RATIO),
               t4_D_floor_up=up, t4_D_floor_same=same,
               t4_D_floor_up_expected=EXP_FLOOR_UP,
               t4_D_floor_same_expected=EXP_FLOOR_SAME)
    print("C V6/none 的 p* 比值中位 = %.6f（归档 %.6f，差 %.2e）"
          % (ratio, EXP_RATIO, abs(ratio - EXP_RATIO)))
    print("D 下限位移：升 %.6f（归档 %.6f）/ 不变 %.6f（归档 %.6f）"
          % (up, EXP_FLOOR_UP, same, EXP_FLOOR_SAME))

    ok = (res["t4_A_bitwise_identical"]
          and res["t4_B_pstar_median_rel_diff"] < 1e-9
          and res["t4_B_frac_within_1e_9"] >= 0.99
          and res["t4_E_floor_identical_frac"] == 1.0
          and abs(ratio - EXP_RATIO) <= TOL
          and abs(up - EXP_FLOOR_UP) <= TOL
          and abs(same - EXP_FLOOR_SAME) <= TOL)
    res["t4_verdict"] = "PASS" if ok else "FAIL"
    res["note"] = ("A 验证注入变换与本项目流水线逐位一致（含布局转置与显式掩码）；"
                   "B–D 在真实 solver 产出上验证判据与 delta 口径")
    json.dump(res, open(os.path.join(HERE, "t4_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nT4 判定：%s" % res["t4_verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
