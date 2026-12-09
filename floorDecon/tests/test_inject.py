"""参考侧违规注入变换的回归测试（V2–V8）。

重点是两条纪律：
  1. 注入必须**可证明生效**（diagnose 给出位移量），否则阴性结果不可解释；
  2. 注入参数为"无操作值"时必须严格等于输入（phi=0、kappa=0、omega=0、epsilon=0），
     这是把"效应"与"口径"分开的前提。
"""
import numpy as np
import pytest

from floorDecon.inject import (LADDER, ambient_contamination, annotation_column_mix,
                              blend_genes, cell_size_equalize, diagnose,
                              gene_dropout, length_bias, replace_columns)

S = np.array([[10.0, 20.0, 30.0, 40.0],
              [40.0, 30.0, 20.0, 10.0],
              [25.0, 25.0, 25.0, 25.0]])


def test_injection_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ambient_contamination(np.array([[1.0, -1.0]]), 0.1)      # 负值
    with pytest.raises(ValueError):
        ambient_contamination(np.array([[np.nan, 1.0]]), 0.1)    # 非有限
    with pytest.raises(ValueError):
        ambient_contamination(S, 1.0)                            # epsilon 越界
    with pytest.raises(ValueError):
        length_bias(S, np.array([1.0, 2.0]), kappa=1.0)          # 长度数不对
    with pytest.raises(ValueError):
        gene_dropout(S, 1.0)                                     # frac 越界


# ------------------------------------------------------------ V2
def test_ambient_zero_is_identity_and_grows_with_epsilon():
    out0, info0 = ambient_contamination(S, 0.0)
    assert np.array_equal(out0, S)
    assert info0["col_cos_median"] == pytest.approx(1.0, abs=1e-12)
    out5, info5 = ambient_contamination(S, 0.05)
    assert info5["col_cos_median"] < 1.0
    # 背景取组织均值时，第三列本身就是均值 -> 完全不动
    assert np.allclose(out5[2], S[2])


def test_ambient_custom_background():
    bg = np.zeros(S.shape[1])
    out, _ = ambient_contamination(S, 0.5, background=bg)
    assert np.allclose(out, 0.5 * S)


# ------------------------------------------------------------ V3
def test_cell_size_equalize_is_not_identity_and_uses_global_rescale():
    """逐列还原列和会让变换退化为恒等（除法与乘法抵消），必须用全局常数。"""
    mass = np.array([1.0, 2.0, 4.0])
    out, info = cell_size_equalize(S, mass)
    assert not np.allclose(out, S)                     # 确实改变了参考
    assert info["mass_ratio"] == pytest.approx(4.0, abs=1e-12)
    assert info["col_cos_median"] < 1.0                # 方向被改变
    # 全局重标定：整体量级不变（列和的中位数守恒）
    assert np.median(out.sum(1)) == pytest.approx(np.median(S.sum(1)), rel=1e-12)
    assert info["global_rescale"] == pytest.approx(2.0, abs=1e-12)


def test_cell_size_equalize_uniform_mass_is_identity():
    out, _ = cell_size_equalize(S, np.array([3.0, 3.0, 3.0]))
    assert np.allclose(out, S)


# ------------------------------------------------------------ V4
def test_length_bias_kappa_zero_is_identity():
    out, _ = length_bias(S, np.array([500.0, 1000.0, 2000.0, 4000.0]), kappa=0.0)
    assert np.allclose(out, S)


def test_length_bias_direction():
    """kappa > 0 必须压低长基因（第 3、4 列相对缩小）。"""
    L = np.array([500.0, 1000.0, 2000.0, 4000.0])
    out, info = length_bias(S, L, kappa=1.0)
    ratio = out[0] / S[0]
    assert ratio[0] > ratio[1] > ratio[2] > ratio[3]
    # 中位长度为基准 -> 中位列的缩放比恰为 1 附近
    assert info["scale_range"][0] < 1.0 < info["scale_range"][1]


# ------------------------------------------------------------ V5
def test_annotation_mix_phi_zero_is_identity_and_phi_one_swaps():
    pairs = {0: 1, 1: 2, 2: 1}
    out0, _ = annotation_column_mix(S, 0.0, pairs=pairs)
    assert np.allclose(out0, S)
    out1, _ = annotation_column_mix(S, 1.0, pairs=pairs)
    assert np.allclose(out1[0], S[1]) and np.allclose(out1[1], S[2])


def test_annotation_mix_rejects_self_mapping():
    with pytest.raises(ValueError):
        annotation_column_mix(S, 0.1, pairs={0: 0})


def test_annotation_mix_random_pairs_have_no_fixed_point():
    """默认随机置换不能有不动点，否则那几列 phi 完全无效。"""
    _, info = annotation_column_mix(S, 0.1, rng=np.random.default_rng(1))
    assert all(k != v for k, v in info["pairs"].items())
    assert info["n_cols_changed"] == S.shape[0]


# ------------------------------------------------------------ V6
def test_gene_dropout_zero_mode_shares_mask():
    out, info = gene_dropout(S, 0.5, rng=np.random.default_rng(0), mode="zero")
    zero_cols = (out == 0).all(0)
    assert zero_cols.sum() == info["n_genes_dropped"] == 2
    # 共掩码：被丢的基因在**所有**列上同时为 0，未丢的列一个都不为 0
    assert ((out[:, zero_cols] == 0).all())
    assert (out[:, ~zero_cols] > 0).all()


def test_gene_dropout_column_mode_is_per_column():
    out, info = gene_dropout(S, 0.5, rng=np.random.default_rng(0), mode="column")
    # 每列各自丢 2 个 -> 不一定落在同一列上
    assert ((out == 0).sum(0) <= 3).all()
    assert info["n_zeroed_cells"] == 6


def test_gene_dropout_rejects_bad_mode():
    with pytest.raises(ValueError):
        gene_dropout(S, 0.1, mode="rows")


# ------------------------------------------------------------ V7
def test_replace_columns():
    alt = S * 3.0
    out, info = replace_columns(S, alt, {0: 2})
    assert np.allclose(out[0], S[2] * 3.0)
    assert np.allclose(out[1:], S[1:])            # 未映射列原样保留
    assert info["n_cols_replaced"] == 1


def test_replace_columns_requires_same_gene_space():
    with pytest.raises(ValueError):
        replace_columns(S, S[:, :2], {0: 0})


# ------------------------------------------------------------ V8
def test_blend_genes():
    alt = S * 2.0
    mask = np.array([True, False, False, True])
    out, info = blend_genes(S, alt, mask, 1.0)
    assert np.allclose(out[:, mask], S[:, mask] * 2.0)
    assert np.allclose(out[:, ~mask], S[:, ~mask])
    assert info["n_genes_in_mask"] == 2
    out0, _ = blend_genes(S, alt, mask, 0.0)
    assert np.allclose(out0, S)


# ------------------------------------------------------------ 诊断
def test_diagnose_flags_ineffective_injection():
    """无操作时 col_cos_median = 1、frac_genes_changed = 0，用来当场识别"注入没生效"。"""
    d = diagnose(S, S.copy(), "noop")
    assert d["col_cos_median"] == pytest.approx(1.0, abs=1e-12)
    assert d["frac_genes_changed"] == 0.0


def test_ladder_covers_all_eight():
    assert set(LADDER) == {"V%d" % i for i in range(1, 9)}
    for k, v in LADDER.items():
        if v["fn"] is not None:
            assert callable(globals().get(v["fn"])) or v["fn"] in (
                "ambient_contamination", "cell_size_equalize", "length_bias",
                "annotation_column_mix", "gene_dropout", "replace_columns",
                "blend_genes")


def test_gene_dropout_explicit_mask_is_deterministic():
    """mask= 路径必须绕开随机数，便于与归档运行逐位对拍。"""
    m = np.array([True, False, True, False])
    out1, i1 = gene_dropout(S, mask=m)
    out2, i2 = gene_dropout(S, mask=m, rng=np.random.default_rng(999))  # rng 应被忽略
    assert np.array_equal(out1, out2)
    assert i1["mask_source"] == "caller-supplied" and i1["n_genes_dropped"] == 2
    assert np.all(out1[:, m] == 0) and np.all(out1[:, ~m] > 0)


def test_gene_dropout_requires_frac_or_mask():
    with pytest.raises(ValueError):
        gene_dropout(S)


def test_gene_dropout_mask_length_mismatch_raises():
    """掩码长度按**基因**（列）算。布局搞错时这里必须报错，不能静默错位。"""
    with pytest.raises(ValueError):
        gene_dropout(S, mask=np.array([True, False, True]))      # 3 != 4
