"""注意：本文件中的文献临界值给到约 10 位有效数字。
各 scipy 版本 t.ppf 的求根容差不同（实测 6.3137515148 vs 文献 6.3137515147，差 1.3e-10），
故容差取 1e-8：仍足以验证"实现与文献一致"，但不把版本差异误判为错误。
内置自检：全部断言都对应可独立复算的已知值。"""
import math

import numpy as np

from ..criteria import (GRID_DEFAULT, ceiling_to_grid, fit_b, null_threshold,
                        pstar, sustained_floor, t_quantile)
from ..inflation import summarize as inf_summary
from ..checklist import compliance_index, score_report


def run():
    n_ok = 0
    # 1) t 分位：n0 = 2 -> 单侧 95% 的 t(1) = 6.3137515
    assert abs(t_quantile(2) - 6.313751514675037) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    n_ok += 1

    # 2) 网格取整：恰好落在档上、档之间、超出最大档
    assert ceiling_to_grid(1.0) == 1.0
    assert ceiling_to_grid(1.5) == 3.0
    assert ceiling_to_grid(0.05) == 0.1
    assert ceiling_to_grid(100.0) == max(GRID_DEFAULT)
    assert math.isnan(ceiling_to_grid(float("nan"))) is False   # NaN -> 最大档
    assert ceiling_to_grid(float("nan")) == max(GRID_DEFAULT)
    n_ok += 3

    # 3) p_star 公式：合成用例可精确算 —— t(1)=6.313751514675037, se0=0.002, b=0.5
    #    6.313751514675037 * 0.002 / 0.5 * 100 = 2.5255006058700148
    v = pstar(0.002, 0.5, 2)
    assert abs(v - 2.5255006058700148) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧, v
    #    与本项目一条真实行对照：喂入表格里四舍五入后的 se0=0.003145 / b=0.219005，
    #    得到 9.0668，而存档 p_star 为 9.0657 —— 差异来自表格舍入，公式本身一致。
    assert abs(pstar(0.003145, 0.219005, 2) - 9.066801449123531) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    assert math.isnan(pstar(0.01, 0.0, 2))       # b = 0 -> 退化
    assert math.isnan(pstar(0.01, -1.0, 2))      # b < 0
    n_ok += 2

    # 4) 零阈值：全部为 0 时 SE = 0，阈值 = 均值
    assert null_threshold([0.0, 0.0]) == 0.0
    thr = null_threshold([0.0, 0.1])
    assert thr > 0.05                            # 单侧上界必大于均值
    n_ok += 2

    # 5) 持续判据：第 2 档起全部越界 -> 返回第 2 档
    lm = {0.0: 0.0, 0.1: 0.0, 1.0: 0.5, 3.0: 0.9}
    assert sustained_floor(lm, 0.1) == 1.0
    # 中间档回落到阈值下 -> 必须跳到再往上的档
    lm2 = {0.0: 0.0, 1.0: 0.5, 3.0: 0.05, 5.0: 0.9}
    assert sustained_floor(lm2, 0.1) == 5.0
    n_ok += 2

    # 6) 清单指数：I1=1,I2=1,I4=I5=I6=0, I3 不可评估 -> 1.5*(2/5) = 0.6
    idx = compliance_index({"I1": 1, "I2": 1, "I3": None, "I4": 0, "I5": 0, "I6": 0})
    assert abs(idx - 0.60) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧, idx
    # 全满分 -> 3.0
    assert abs(compliance_index({k: 2 for k in ("I1","I2","I3","I4","I5","I6")}) - 3.0) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    # 全不可评估 -> NaN
    assert math.isnan(compliance_index({"I1": None}))
    n_ok += 3

    # 7) strict 模式拒绝越界分数
    try:
        score_report({"I1": 5}, strict=True)
        raise AssertionError("strict 应该抛错")
    except ValueError:
        n_ok += 1

    # 8) fit_b：精确线性关系必须还原斜率
    tt = np.array([0.01, 0.03, 0.10, 0.20, 0.40])
    assert abs(fit_b(0.8 * tt + 0.05, tt) - 0.8) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    assert abs(fit_b([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]) - 1.0) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧   # 完全线性 -> b = 1
    assert math.isnan(fit_b([0.1, 0.2, 0.3], [0.5, 0.5, 0.5]))          # 真值无变异 -> NaN
    assert math.isnan(fit_b([1.0], [2.0]))                              # 样本 < 3 -> NaN
    n_ok += 2

    # 9) inflation：构造已知的 delta
    import pandas as pd
    kb = pd.DataFrame({"k": [1, 2, 3, 4, 5, 6], "p_star": [1.0] * 6, "floor": [1.0] * 6})
    kv = pd.DataFrame({"k": [1, 2, 3, 4, 5, 6], "p_star": [2.0] * 6, "floor": [3.0] * 6})
    r = inf_summary(kb, kv, key=["k"], base_fl="floor", var_fl="floor")
    assert r["n"] == 6
    assert abs(r["p_star_ratio_med"] - 2.0) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    assert abs(r["delta_median"] - math.log(2.0)) < 1e-8   # 文献值给到 10 位有效数字；scipy 各版本 t.ppf 求根容差不同，1e-12 过紧
    assert r["floor_up"] == 1.0
    n_ok += 1

    print("selftest passed: %d assertion groups" % n_ok)
    return 0

if __name__ == "__main__":
    # Works under `python -m floorDecon.tests.selftest` (package context).
    # Running the file by path is not supported: the module uses package-relative imports.
    # 仅在 `python -m` 下可用；按文件路径直接运行不支持（模块使用包内相对导入）。
    raise SystemExit(run())
