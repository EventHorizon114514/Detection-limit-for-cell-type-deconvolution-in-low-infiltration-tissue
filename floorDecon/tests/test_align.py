"""跨数据集 ID / 类型标签对齐的回归测试。

这些用例对应本项目实际踩过的两个静默失败：
  1. Ensembl 与 symbol 直接取交集得到 0 个基因；
  2. h5ad 的 var 列是 categorical 组，直接切片拿到的是整数 codes。
"""
import numpy as np
import pytest

from floorDecon.align import (build_symbol_ensembl_map, common_genes,
                              decode_var_group, infer_id_kind, map_labels,
                              to_ensembl)


def test_infer_id_kind():
    assert infer_id_kind(["ENSG00000123456", "ENSG00000234567"]) == "ensembl"
    assert infer_id_kind(["ENSG00000123456.5"]) == "ensembl"       # 带版本号
    assert infer_id_kind(["GFAP", "MBP", "CD68"]) == "symbol"
    assert infer_id_kind(["GFAP", "ENSG00000123456"]) == "mixed"
    with pytest.raises(ValueError):
        infer_id_kind([])


class _FakeGroup:
    """最小化的 categorical 组替身，只暴露 categories / codes / keys()。"""

    def __init__(self, cats, codes):
        self._d = {"categories": np.array(cats), "codes": np.array(codes)}

    def keys(self):
        return self._d.keys()

    def __contains__(self, k):
        return k in self._d

    def __getitem__(self, k):
        return self._d[k]


def test_decode_var_group_categorical():
    g = _FakeGroup([b"GFAP", b"MBP", b"CD68"], [0, 2, 1])
    assert decode_var_group(g) == ["GFAP", "CD68", "MBP"]


def test_decode_var_group_rejects_missing_code():
    """codes 含 -1（缺失）时必须抛错——静默映射到 categories[-1] 会错位。"""
    g = _FakeGroup([b"GFAP", b"MBP"], [0, -1])
    with pytest.raises(ValueError):
        decode_var_group(g)


def test_decode_var_group_plain_array():
    assert decode_var_group(np.array([b"GFAP", b"MBP"])) == ["GFAP", "MBP"]
    assert decode_var_group(np.array(["GFAP", "MBP"])) == ["GFAP", "MBP"]


def test_build_symbol_ensembl_map_reports_ambiguity():
    m = build_symbol_ensembl_map(
        ["ENSG00000000001", "ENSG00000000002", "ENSG00000000003"],
        ["GFAP", "GFAP", "MBP"])
    assert m["map"]["GFAP"] == "ENSG00000000001"
    assert m["ambiguous"] == {"GFAP": ["ENSG00000000001", "ENSG00000000002"]}
    assert m["n_symbols"] == 2 and m["n_ids"] == 3


def test_to_ensembl_drops_ambiguous_by_default():
    sym2ens = build_symbol_ensembl_map(
        ["ENSG00000000001", "ENSG00000000002", "ENSG00000000003"],
        ["GFAP", "GFAP", "MBP"])
    out, info = to_ensembl(["GFAP", "MBP", "UNKNOWN"], sym2ens=sym2ens)
    assert out == ["ENSG00000000003"]
    assert info["n_ambiguous_dropped"] == 1 and info["n_unmapped"] == 1
    # 显式要求保留时才取第一个，且这一选择依赖输入顺序
    out2, _ = to_ensembl(["GFAP"], sym2ens=sym2ens, on_ambiguous="first")
    assert out2 == ["ENSG00000000001"]


def test_common_genes_preserves_first_order_and_index():
    a = ["g3", "g1", "g2"]
    b = ["g2", "g3", "g9"]
    r = common_genes([a, b])
    assert r["genes"] == ["g3", "g2"]
    assert list(a[i] for i in r["index"][0]) == ["g3", "g2"]
    assert list(b[i] for i in r["index"][1]) == ["g3", "g2"]
    assert r["n_common"] == 2 and r["n_each"] == [3, 3]


def test_common_genes_empty_raises_with_hint():
    """两套体系没对齐时交集为空——必须当场抛错，而不是返回空表继续跑。"""
    with pytest.raises(ValueError) as ei:
        common_genes([["ENSG00000123456"], ["GFAP"]])
    assert "标识体系" in str(ei.value)


def test_map_labels_strict():
    mapping = {"Excitatory neuron": "Excitatory  Neuron"}
    out, info = map_labels(["Excitatory neuron", "Microglia"], mapping,
                           require_all=False)
    assert out == ["Excitatory  Neuron", "Microglia"]
    assert info["missing"] == ["Microglia"]
    with pytest.raises(KeyError):
        map_labels(["Microglia"], mapping, require_all=True)
