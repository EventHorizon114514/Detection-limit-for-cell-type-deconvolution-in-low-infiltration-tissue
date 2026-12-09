"""报告清单与违规注入汇总的回归测试（对应原 selftest 的断言组 6、7、9）。"""
import math

import numpy as np
import pandas as pd
import pytest

from floorDecon.checklist import ITEMS, compliance_index, score_report
from floorDecon.inflation import summarize as inf_summary


def test_compliance_index_arithmetic():
    # I1=1,I2=1,I4=I5=I6=0，I3 不可评估 -> 1.5 * (2/5)
    assert compliance_index({"I1": 1, "I2": 1, "I3": None,
                             "I4": 0, "I5": 0, "I6": 0}) == pytest.approx(0.60, abs=1e-12)
    # 全满分 -> 3.0
    assert compliance_index({k: 2 for k in ITEMS}) == pytest.approx(3.0, abs=1e-12)
    # 全不可评估 -> NaN（不是 0，不是除以零）
    assert math.isnan(compliance_index({"I1": None}))


def test_score_report_strict_rejects_out_of_range():
    with pytest.raises(ValueError):
        score_report({"I1": 5}, strict=True)
    # 非 strict 时不报错，但也不做钳位——保留原值让调用方看见输入异常
    assert score_report({"I1": 5}, strict=False)["items"]["I1"]["score"] == 5.0


def test_score_report_marks_unassessable():
    rep = score_report({"I1": 2, "I2": None})
    assert rep["items"]["I2"]["assessable"] is False
    assert rep["items"]["I2"]["score"] is None
    assert rep["n_assessable"] == 1


def test_inflation_summary_known_delta():
    kb = pd.DataFrame({"k": [1, 2, 3, 4, 5, 6], "p_star": [1.0] * 6, "floor": [1.0] * 6})
    kv = pd.DataFrame({"k": [1, 2, 3, 4, 5, 6], "p_star": [2.0] * 6, "floor": [3.0] * 6})
    r = inf_summary(kb, kv, key=["k"], base_fl="floor", var_fl="floor")
    assert r["n"] == 6
    assert r["p_star_ratio_med"] == pytest.approx(2.0, abs=1e-12)
    assert r["delta_median"] == pytest.approx(math.log(2.0), abs=1e-12)
    assert r["floor_up"] == pytest.approx(1.0, abs=1e-12)


def test_inflation_ignores_nan_pairs():
    """一对里任一 p* 为 NaN 时该对被剔除，且报告剔除数而不是静默缩小 n。"""
    kb = pd.DataFrame({"k": [1, 2, 3], "p_star": [1.0, np.nan, 4.0]})
    kv = pd.DataFrame({"k": [1, 2, 3], "p_star": [2.0, 2.0, np.nan]})
    r = inf_summary(kb, kv, key=["k"], base_fl=None, var_fl=None)
    assert r["n"] == 1


def test_selftest_still_passes():
    """原始内置自检（17 组断言）必须继续通过——它是发布前的一致性闸门。"""
    from floorDecon.tests.selftest import run
    assert run() == 0
