"""判据函数的回归测试（对应原 selftest 的断言组 1–5、8）。"""
import math

# 容差说明：期望值由文献 t 临界值 6.313751514675037 推出；
# 各 scipy 版本 t.ppf 求根容差不同（实测 6.313751514800932，差 1.26e-10），
# 故 abs 取 1e-8——仍能验证公式，但不把版本差异判成错误。

import numpy as np
import pytest

from floorDecon.criteria import (GRID_DEFAULT, ceiling_to_grid, evaluate_gradient,
                                fit_b, null_threshold, pstar, sustained_floor,
                                t_quantile)


def test_t_quantile_matches_published_value():
    # 单侧 95%、n0 = 2 的 t 分位
    assert t_quantile(2) == pytest.approx(6.313751514675037, abs=1e-8)
    # n0 < 2 时不可估，返回 NaN 而不是 inf
    assert math.isnan(t_quantile(1))


@pytest.mark.parametrize("p,expected", [
    (1.0, 1.0),      # 恰在档上
    (1.5, 3.0),      # 档之间向上取
    (0.05, 0.1),     # 低于最小档
    (100.0, 40.0),   # 超出最大档 -> 网格最大值
])
def test_ceiling_to_grid(p, expected):
    assert ceiling_to_grid(p) == expected


def test_ceiling_to_grid_nan_is_max_not_zero():
    """NaN 表示"边界不可测"，网格化后取最大档——绝不能当 0 读。"""
    assert ceiling_to_grid(float("nan")) == max(GRID_DEFAULT)


def test_pstar_exact_formula():
    # 6.313751514675037 * 0.002 / 0.5 * 100
    assert pstar(0.002, 0.5, 2) == pytest.approx(2.5255006058700148, abs=1e-8)
    # 与本项目存档表某行一致的舍入后输入
    assert pstar(0.003145, 0.219005, 2) == pytest.approx(9.066801449123531, abs=1e-8)


@pytest.mark.parametrize("se0,b,n0", [(0.01, 0.0, 2), (0.01, -1.0, 2), (0.01, 1.0, 1)])
def test_pstar_degenerate_is_nan_not_zero(se0, b, n0):
    """退化必须显式为 NaN；静默返回 0 会被当成"下限为零"，是本项目 V5 的坑。"""
    assert math.isnan(pstar(se0, b, n0))


def test_null_threshold():
    assert null_threshold([0.0, 0.0]) == 0.0
    assert null_threshold([0.0, 0.1]) > 0.05        # 单侧上界必大于均值
    assert math.isnan(null_threshold([0.1]))        # 少于 2 次重复


def test_sustained_floor():
    assert sustained_floor({0.0: 0.0, 0.1: 0.0, 1.0: 0.5, 3.0: 0.9}, 0.1) == 1.0
    # 中间档回落到阈值下 -> 必须继续往上找
    assert sustained_floor({0.0: 0.0, 1.0: 0.5, 3.0: 0.05, 5.0: 0.9}, 0.1) == 5.0
    # 永不持续越界 -> NaN
    assert math.isnan(sustained_floor({0.0: 0.0, 1.0: 0.5, 3.0: 0.05}, 0.1))


def test_fit_b():
    tt = np.array([0.01, 0.03, 0.10, 0.20, 0.40])
    assert fit_b(0.8 * tt + 0.05, tt) == pytest.approx(0.8, abs=1e-8)
    assert fit_b([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]) == pytest.approx(1.0, abs=1e-8)
    assert math.isnan(fit_b([0.1, 0.2, 0.3], [0.5, 0.5, 0.5]))   # 真值无变异
    assert math.isnan(fit_b([1.0], [2.0]))                        # 样本 < 3
    assert math.isnan(fit_b([0.1, 0.2, np.nan], [0.1, 0.2, 0.3]))  # 非有限值


def test_evaluate_gradient_end_to_end():
    """构造一条已知斜率的梯度，逐列核对 p* 与两种下限。"""
    import pandas as pd
    rows = []
    rng = np.random.default_rng(7)
    for ct in ("A", "B"):
        for level in (0.0, 0.1, 0.3, 1.0, 3.0, 5.0):
            for rep in range(3):
                # 零档抖动 5e-4（相当于真实数据里 se0 的量级），正档严格线性
                est = 0.002 if level == 0 else 0.002 + 0.5 * level / 100.0
                est += rng.normal(0, 5e-4) if level == 0 else 0.0
                rows.append(dict(donor="d1", method="m", ct=ct,
                                 level_pct=level, frac_est=est, p_nuc=level / 100.0))
    out = evaluate_gradient(pd.DataFrame(rows))
    assert len(out) == 2
    assert (out.n0 == 3).all()
    assert (out.b > 0.4).all() and (out.b < 0.6).all()
    # 零档抖动 5e-4、b≈0.5、t(0.95,2)=2.92 -> p* 落在零点几个百分点的量级
    assert out.p_star.between(0.01, 5.0).all(), out.p_star.tolist()
    assert set(out.floor_grid) <= set(GRID_DEFAULT)
    assert not out.flag_b_nonpositive.any()
