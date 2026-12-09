"""floorDecon.align —— 跨数据集基因 ID 与类型标签对齐。

为什么单独成模块
----------------
本项目踩过两个只有在对齐层才会暴露的坑，二者都会**静默**给出错误结果：

1. 两套缓存的基因标识体系不同（腰髓用 Ensembl ID，前额叶用 gene symbol），
   直接取交集得到 **0 个基因**，而下游去卷积仍会跑通并返回一组看似正常的比例。
2. ``.h5ad`` 的 ``var/id``、``var/common_name`` 是 **categorical 组**
   （``categories`` + ``codes``），不是字符串数组。直接切片得到的是整数编码，
   用它做映射会把基因名换成数字。

因此对齐必须显式三步：**判定标识体系 → 建立映射并报告歧义 → 取交集并给出索引**，
每一步都把歧义与丢失量落在返回值里，不允许静默。

约定
----
- 基因标识只识别两种：``"ensembl"``（``ENSG...``）与 ``"symbol"``（其余）。
- ``symbol -> ensembl`` 映射默认**一对多**，必须报告 ``ambiguous``；取 ``first`` 会让
  结果依赖输入顺序，因此默认策略是 ``drop_ambiguous``。
- 只依赖 numpy；读 ``.h5ad`` 时才需要 h5py（惰性导入）。
"""
from __future__ import annotations

import re

import numpy as np

ENSEMBL_RE = re.compile(r"^ENS[A-Z]*G\d{6,}(\.\d+)?$")
__all__ = [
    "infer_id_kind", "decode_var_group", "read_h5ad_var", "build_symbol_ensembl_map",
    "to_ensembl", "common_genes", "map_labels",
]


# --------------------------------------------------------------- 标识体系
def infer_id_kind(genes):
    """判定一组基因标识属于哪套体系。

    返回 ``"ensembl"`` / ``"symbol"`` / ``"mixed"``。混合体系必须显式处理，
    因为它说明上游把两套数据拼在了一起。
    """
    g = [str(x) for x in genes if x is not None]
    if not g:
        raise ValueError("empty gene list; cannot infer the identifier system")
    n = sum(1 for x in g if ENSEMBL_RE.match(x))
    if n == len(g):
        return "ensembl"
    if n == 0:
        return "symbol"
    return "mixed"


# --------------------------------------------------------------- h5ad var
def decode_var_group(group, prefer_values=True):
    """把 h5ad 的 ``var/<col>`` 解码成字符串列表。

    ``group`` 可以是 h5py.Group（categorical）、bytes 数组或 str 数组。
    categorical 组按 ``categories[codes]`` 展开；``prefer_values`` 为真且组内有
    ``values`` 时优先用它。

    注意：本函数**故意不做** ``str(x)`` 的静默转换——上游若给的是整数 codes，
    调用方会拿到数字串，这是应当被发现的错误而不是被掩盖的。
    """
    if hasattr(group, "keys"):                      # h5py.Group
        keys = set(group.keys())
        if prefer_values and "values" in keys:
            return _dec(group["values"][:])
        if "categories" in keys and "codes" in keys:
            cats = _dec(group["categories"][:])
            codes = np.asarray(group["codes"][:])
            if codes.min(initial=0) < 0:
                raise ValueError("codes contain -1 (missing); handle missing values explicitly before aligning")
            return [cats[c] for c in codes]
        raise ValueError("unrecognised var group, keys=%r" % sorted(keys))
    return _dec(group)


def _dec(a):
    return [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in a]


def read_h5ad_var(path, keys=("id", "common_name")):
    """从 ``.h5ad`` 读 ``var/<key>`` 若干列，返回 ``{key: [str, ...]}``。

    需要 h5py。缺列时抛 ``KeyError`` 并列出可用列，避免"读到了 None 还在往下跑"。
    """
    try:
        import h5py
    except ImportError as e:                        # pragma: no cover
        raise ImportError("read_h5ad_var requires h5py: pip install h5py") from e
    out = {}
    with h5py.File(path, "r") as f:
        if "var" not in f:
            raise KeyError("%s has no var group" % path)
        avail = sorted(f["var"].keys())
        for k in keys:
            if k not in f["var"]:
                raise KeyError("var/%s not found; available columns: %r" % (k, avail))
            out[k] = decode_var_group(f["var"][k])
    return out


# --------------------------------------------------------------- 映射
def build_symbol_ensembl_map(ensembl_ids, symbols):
    """由同一 record 的两列建立 ``symbol -> ensembl`` 映射。

    返回 ``dict(map, ambiguous=..., n_symbols=..., n_ids=...)``，其中 ``ambiguous``
    是「一个 symbol 对应多个 ensembl」的清单。一对多是真实存在的（同一基因的
    transcript 级重复），必须让调用方看见。
    """
    if len(ensembl_ids) != len(symbols):
        raise ValueError("column lengths differ: %d vs %d" % (len(ensembl_ids), len(symbols)))
    d = {}
    for e, s in zip(ensembl_ids, symbols):
        d.setdefault(str(s), []).append(str(e))
    amb = {k: sorted(set(v)) for k, v in d.items() if len(set(v)) > 1}
    return dict(map={k: sorted(set(v))[0] for k, v in d.items()},
                ambiguous=amb, n_symbols=len(d),
                n_ids=len({str(e) for e in ensembl_ids}))


def to_ensembl(genes, kind=None, sym2ens=None, on_ambiguous="drop"):
    """把一组基因标识统一到 Ensembl。

    返回 ``(out_genes, info)``；``info`` 含 ``n_in / n_out / n_unmapped /
    n_ambiguous_dropped / kind_in``。``on_ambiguous`` 取 ``"drop"``（默认）或 ``"first"``；
    选 ``"first"`` 时结果依赖输入顺序，不建议在会写进论文的分析里使用。
    """
    g = [str(x) for x in genes]
    kind = kind or infer_id_kind(g)
    if kind == "ensembl":
        return g, dict(n_in=len(g), n_out=len(g), n_unmapped=0,
                       n_ambiguous_dropped=0, kind_in="ensembl")
    if kind != "symbol":
        raise ValueError("identifier system is %r; split it manually before aligning" % kind)
    if sym2ens is None:
        raise ValueError("symbol -> ensembl alignment requires a sym2ens mapping")
    amap = sym2ens["map"] if isinstance(sym2ens, dict) and "map" in sym2ens else sym2ens
    amb = set((sym2ens.get("ambiguous") or {}).keys()) if isinstance(sym2ens, dict) else set()
    out, unmapped, dropped = [], 0, 0
    for s in g:
        if on_ambiguous == "drop" and s in amb:
            dropped += 1
            continue
        e = amap.get(s)
        if e is None:
            unmapped += 1
            continue
        out.append(e)
    return out, dict(n_in=len(g), n_out=len(out), n_unmapped=unmapped,
                     n_ambiguous_dropped=dropped, kind_in="symbol")


# --------------------------------------------------------------- 交集
def common_genes(gene_lists, kinds=None, sym2ens=None):
    """多套基因列表取交集，返回有序公共列表与各套的索引。

    返回 ``dict(genes=[...], index={i: np.ndarray}, n_each=[...], n_common=...)``；
    ``index[i]`` 是第 i 套里这些基因的位置，可直接用于切片（避免二次 ``isin`` 的
    顺序错位）。**公共集大小为 0 时抛错**——这正是"两套体系没对齐"的当场信号。
    """
    uniq = []
    for genes in gene_lists:
        seen, keep = set(), []
        for x in genes:
            if x not in seen:
                seen.add(x)
                keep.append(x)
        uniq.append(keep)
    common = set(uniq[0])
    for u in uniq[1:]:
        common &= set(u)
    if not common:
        raise ValueError(
            "公共基因集为空——几乎必然是标识体系不一致（%s）。"
            "先用 infer_id_kind 判定，再经 to_ensembl 统一。"
            % (kinds if kinds else "未声明"))
    order = [g for g in uniq[0] if g in common]          # 保持第一套的顺序
    index = {}
    for i, u in enumerate(uniq):
        pos = {g: j for j, g in enumerate(u)}
        index[i] = np.array([pos[g] for g in order], dtype=np.int64)
    return dict(genes=order, index=index, n_each=[len(u) for u in uniq],
                n_common=len(order))


# --------------------------------------------------------------- 类型标签
def map_labels(src_labels, mapping, require_all=True):
    """按显式映射把源标签译成目标体系的标签。

    ``mapping`` 形如 ``{"Excitatory neuron": "Excitatory  Neuron"}``。这是本项目
    LSC↔VLPFC 对齐用的形式（注意源侧原始名里有**两个空格**）。

    返回 ``(out, info)``；``info["missing"]`` 列出源里映射表没覆盖的标签。
    ``require_all=True``（默认）时缺失即抛错——静默丢类型会让"共有类型"的
    分母悄悄变小。
    """
    src = [str(x) for x in src_labels]
    missing = [x for x in src if x not in mapping]
    if missing and require_all:
        raise KeyError("mapping does not cover %r" % missing)
    out = [mapping.get(x, x) for x in src]
    return out, dict(n_in=len(src), n_out=len(out), missing=missing,
                     unmapped_kept_as_is=len(missing) if not require_all else 0)
