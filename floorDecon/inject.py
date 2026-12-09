"""floorDecon.inject —— 参考侧违规注入变换。

用途
----
闭环模拟（伪 bulk 加真实单核参考）天然比真实数据乐观。要把"乐观到什么程度"
量化，做法是**只在参考侧注入一种已知的违规**、其余保持不动，然后重测检出下限，
与同基因空间、同类型集的基线比较。本模块提供这些注入变换。

八类注入与本模块的对应
----------------------
====== ==== ============================================== ==============================
编号   名称 注入内容                                        函数
====== ==== ============================================== ==============================
V1     泄漏 混合物里出现的类型未从参考剔除                   调用方负责（不是矩阵变换）
V2     环境 RNA 参考 = (1-ε)·S + ε·背景                       :func:`ambient_contamination`
V3     细胞大小 参考推向"每细胞 RNA 质量相同"                 :func:`cell_size_equalize`
V4     3′ 偏倚 参考按基因长度单向衰减                         :func:`length_bias`
V5     注释同源 参考列按 φ 与另一类型相混                      :func:`annotation_column_mix`
V6     参考缺失 参考随机丢弃一部分基因                         :func:`gene_dropout`
V7     跨组织 用另一组织的同名单型替换参考列                   :func:`replace_columns`
V8     MT 分量 用另一建库方式的线粒体谱替换 / 混合            :func:`blend_genes`
====== ==== ============================================== ==============================

硬纪律
------
0. **布局约定：本模块的 ``S`` 一律是 (类型 × 基因)。** 本项目主流水线
   （`pertarget_rerun.py` / `e3_violation_ladder2.py`）内部用的是 **(基因 × 类型)**，
   衔接时必须显式转置，否则 `gene_dropout` 会把基因掩码套到类型轴上——布尔索引
   长度不匹配至少会报错，但若两者长度碰巧相等就会**静默错位**。
   `validation/t4_inject_reproduction.py` 是这条约定的可执行样例。
1. 每个变换都返回 ``(S_new, info)``，``info`` 里带**该变换实际改变了多少**的量化
   （列余弦位移中位、受影响基因数等）。这是为了排除"注入没生效却当成阴性结果"
   ——本项目 V5 就出现过"总体比值 1.0016 看似无效应，实际 5/8 个类型 p\\* 退化为 0"
   的情况，只有逐类型诊断才看得见。
2. 不做归一化。输入输出的列和都保持原样（除 :func:`cell_size_equalize` 明示重标定），
   归一化是调用方的责任，混在一起会让"效应"和"口径"分不开。
3. 随机变换一律接受 ``numpy.random.Generator``，不允许用全局随机状态——可复现性
   必须由调用方持有种子。
"""
from __future__ import annotations

import numpy as np

__all__ = ["ambient_contamination", "cell_size_equalize", "length_bias",
           "annotation_column_mix", "gene_dropout", "replace_columns",
           "blend_genes", "diagnose", "LADDER"]


LADDER = {
    "V1": dict(name="泄漏", fn=None,
               note="混合物的类型未从参考剔除；属设计层，不是矩阵变换"),
    "V2": dict(name="环境RNA", fn="ambient_contamination", param="epsilon"),
    "V3": dict(name="细胞大小", fn="cell_size_equalize", param="mass"),
    "V4": dict(name="3'偏倚", fn="length_bias", param="kappa"),
    "V5": dict(name="注释同源", fn="annotation_column_mix", param="phi"),
    "V6": dict(name="参考缺失", fn="gene_dropout", param="frac"),
    "V7": dict(name="跨组织", fn="replace_columns", param="mapping"),
    "V8": dict(name="MT 分量", fn="blend_genes", param="omega"),
}


# --------------------------------------------------------------- 工具
def _as_mat(S):
    S = np.asarray(S, dtype=float)
    if S.ndim != 2:
        raise ValueError("reference matrix must be 2-D (types x genes), got %r" % (S.shape,))
    if not np.isfinite(S).all():
        raise ValueError("reference matrix contains non-finite values; clean it before injecting")
    if (S < 0).any():
        raise ValueError("reference matrix has negative values; these transforms assume non-negative expression")
    return S


def _colcos(A, B):
    """逐列余弦相似度（0 范数列记 NaN）。"""
    na = np.linalg.norm(A, axis=0)
    nb = np.linalg.norm(B, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (A * B).sum(0) / (na * nb)


def diagnose(S_old, S_new, name=""):
    """注入前后的变化摘要：用于证明注入确实生效。

    返回 ``dict(name, col_cos_median, col_cos_min, frac_genes_changed,
    max_abs_rel_change)``。``col_cos_median`` 越接近 1 说明该注入越温和；
    但它可能掩盖少数列的剧烈变化，所以同时给 ``min``。
    """
    A, B = _as_mat(S_old), _as_mat(S_new)
    if A.shape != B.shape:
        raise ValueError("shape mismatch: %r vs %r" % (A.shape, B.shape))
    cs = _colcos(A, B)
    cs = cs[np.isfinite(cs)]
    ch = np.abs(B - A) > 1e-12
    denom = np.maximum(np.abs(A), 1e-12)
    return dict(name=name,
                col_cos_median=float(np.median(cs)) if cs.size else float("nan"),
                col_cos_min=float(cs.min()) if cs.size else float("nan"),
                frac_genes_changed=float(ch.any(0).mean()),
                max_abs_rel_change=float((np.abs(B - A) / denom).max()))


# --------------------------------------------------------------- V2
def ambient_contamination(S, epsilon, background=None):
    """V2：参考 = ``(1-ε)·S + ε·background``。

    ``background`` 缺省取**所有类型列的组织均值**（这是"环境 RNA 来自组织自身"
    的最自然零假设）。ε 必须落在 [0, 1)。
    """
    S = _as_mat(S)
    if not (0.0 <= float(epsilon) < 1.0):
        raise ValueError("epsilon must lie in [0,1), got %r" % epsilon)
    bg = S.mean(0) if background is None else np.asarray(background, float)
    if bg.shape != (S.shape[1],):
        raise ValueError("background must be a vector of length %d" % S.shape[1])
    out = (1.0 - float(epsilon)) * S + float(epsilon) * bg[None, :]
    return out, dict(violation="V2", epsilon=float(epsilon),
                     background="tissue mean" if background is None else "user-supplied",
                     **{k: v for k, v in diagnose(S, out, "V2").items() if k != "name"})


# --------------------------------------------------------------- V3
def cell_size_equalize(S, mass):
    """V3：把参考推向"每细胞 RNA 质量相同"的约定。

    ``mass[c]`` 是类型 c 的每细胞总 RNA 质量（相对值即可）。

    约定推导（必须写清，否则符号会反）
    ----------------------------------
    bulk 混合物按 CPM 归一后，某类型的拟合系数是 **RNA 份额**
    ``w_c ∝ p_c · m_c``（``p_c`` 为细胞份额）。要把拟合系数读成**细胞份额**，
    参考列必须是质量加权的 ``m_c · CPM_c``；反过来，"假定每细胞质量相同"这一
    约定要求的是 ``CMB_c / m_c``。因此本函数取 ``S[c] / m_c``。

    **不做逐列还原**：把每列再标定回原来的列和，会让整个变换在代数上退化为
    恒等（除/乘同一个标量相互抵消）——这是实现本函数时踩过的坑。这里改用
    **全局**常数（列和的中位数之比）重标定，使与其它变体的整体量级可比，
    同时保留类型间的相对缩放差异。
    """
    S = _as_mat(S)
    m = np.asarray(mass, dtype=float).ravel()
    if m.shape != (S.shape[0],):
        raise ValueError("mass must have length %d (number of types), got %d" % (S.shape[0], m.size))
    if not np.isfinite(m).all() or (m <= 0).any():
        raise ValueError("mass must be finite and positive")
    out = S / m[:, None]
    k = float(np.median(S.sum(1)) / np.median(out.sum(1)))
    out = out * k
    return out, dict(violation="V3", mass_ratio=float(m.max() / m.min()),
                     global_rescale=k,
                     **{v: w for v, w in diagnose(S, out, "V3").items() if v != "name"})


# --------------------------------------------------------------- V4
def length_bias(S, lengths, kappa=1.0, reference="median"):
    """V4：3′ 偏倚——按基因长度施加**单向衰减**，``S[:,g] *= (L_ref / L_g)^kappa``。

    ``kappa > 0`` 表示**长基因被系统性低估**（3′ 端建库 + 计数口径的典型方向），
    这是名称里"decay"的含义；``kappa = 0`` 为无操作。``reference="median"`` 以中位
    长度为基准，避免整体尺度漂移（此时中位列的缩放恰为 1）。

    符号方向曾经写反过（写成 ``(L/L_ref)^kappa``，长基因反而被放大），而该错误
    在"比值是否偏离 1"这一层看不出来——只在逐基因检查缩放方向时才暴露。
    """
    S = _as_mat(S)
    L = np.asarray(lengths, dtype=float).ravel()
    if L.shape != (S.shape[1],):
        raise ValueError("lengths must have length %d (number of genes)" % S.shape[1])
    if not np.isfinite(L).all() or (L <= 0).any():
        raise ValueError("lengths must be finite and positive")
    ref = float(np.median(L)) if reference == "median" else float(reference)
    scale = (ref / L) ** float(kappa)
    out = S * scale[None, :]
    return out, dict(violation="V4", kappa=float(kappa), reference=ref,
                     scale_range=[float(scale.min()), float(scale.max())],
                     **{k: v for k, v in diagnose(S, out, "V4").items() if k != "name"})


# --------------------------------------------------------------- V5
def annotation_column_mix(S, phi, rng=None, pairs=None):
    """V5：注释同源——把每一列按 ``φ`` 与**另一列**相混，模拟注释错误。

    ``pairs`` 为 ``{j: i}`` 表示"列 j 混入列 i"；缺省时用随机置换（每列混入
    另一列，不会是自身）。φ = 0 为无操作。

    为什么单独给 ``pairs``：默认随机置换在类型少、彼此相似的参考里可能把
    "相似的两列互换"，产出一个几乎无效果的注入；本项目 V5 的教训正是
    **总体比值看似 1（1.0016），但逐类型有 5/8 个 p\\* 退化为 0**。要证明
    注入有效，必须看 :func:`diagnose` 的 ``col_cos_min`` 与逐类型结果。
    """
    S = _as_mat(S)
    phi = float(phi)
    if not (0.0 <= phi <= 1.0):
        raise ValueError("phi must lie in [0,1], got %r" % phi)
    n = S.shape[0]
    if pairs is None:
        rng = np.random.default_rng(0) if rng is None else rng
        idx = rng.permutation(n)
        for j in range(n):                     # 消除不动点
            if idx[j] == j:
                k = (j + 1) % n
                idx[j], idx[k] = idx[k], idx[j]
        pairs = {j: int(idx[j]) for j in range(n)}
    else:
        pairs = {int(k): int(v) for k, v in pairs.items()}
        if any(k == v for k, v in pairs.items()):
            raise ValueError("pairs contains a self-map (a column mixes into itself); phi would have no effect")
        if any(not (0 <= v < n) for v in pairs.values()):
            raise ValueError("a target column in pairs is out of range")
    out = S.copy()
    for j, i in pairs.items():
        out[j] = (1.0 - phi) * S[j] + phi * S[i]
    return out, dict(violation="V5", phi=phi, pairs=pairs,
                     n_cols_changed=len(pairs),
                     **{k: v for k, v in diagnose(S, out, "V5").items() if k != "name"})


# --------------------------------------------------------------- V6
def gene_dropout(S, frac=None, rng=None, mode="zero", mask=None):
    """V6：丢弃 ``frac`` 比例的基因，模拟参考库基因覆盖不全。

    ``mode="zero"`` 把被丢基因的**所有列**置 0（共用同一掩码，模拟"参考里没有
    这个基因"）；``mode="column"`` 对每列独立丢弃（模拟"每个类型检测到的基因
    不同"）。两者语义不同，不要混用。

    ``mask`` 直接给定基因掩码（长度 = 基因数，True = 丢弃）时**忽略 frac 与 rng**，
    用于与某次已归档运行逐位对拍：本函数默认用 ``choice`` 无放回抽样，而项目主流
    水线用 ``random() < frac`` 阈值，两者的掩码不会相同。
    """
    S = _as_mat(S)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.shape != (S.shape[1],):
            raise ValueError("mask must have length %d (number of genes), got %d" % (S.shape[1], m.size))
        if mode not in ("zero", "column"):
            raise ValueError('mode must be "zero" or "column" ')
        out = S.copy()
        out[:, m] = 0.0
        k = int(m.sum())
        n_changed = k if mode == "zero" else k * S.shape[0]
        return out, dict(violation="V6", frac=float(m.mean()), mode=mode,
                         n_genes_dropped=k, n_zeroed_cells=n_changed,
                         mask_source="caller-supplied",
                         **{v: w for v, w in diagnose(S, out, "V6").items()
                            if v != "name"})
    if frac is None:
        raise ValueError("give either frac or mask")
    frac = float(frac)
    if not (0.0 <= frac < 1.0):
        raise ValueError("frac must lie in [0,1), got %r" % frac)
    rng = np.random.default_rng(0) if rng is None else rng
    out = S.copy()
    n_g = S.shape[1]
    k = int(round(frac * n_g))
    if mode == "zero":
        drop = rng.choice(n_g, size=k, replace=False)
        out[:, drop] = 0.0
        n_changed = k
    elif mode == "column":
        n_changed = 0
        for j in range(S.shape[0]):
            drop = rng.choice(n_g, size=k, replace=False)
            out[j, drop] = 0.0
            n_changed += k
    else:
        raise ValueError('mode must be "zero" or "column" ')
    return out, dict(violation="V6", frac=frac, mode=mode, n_genes_dropped=k,
                     n_zeroed_cells=n_changed,
                     **{v: w for v, w in diagnose(S, out, "V6").items() if v != "name"})


# --------------------------------------------------------------- V7
def replace_columns(S, alt, mapping):
    """V7：用另一组织/另一来源的列替换本参考的列（跨组织参考错配）。

    ``mapping`` 为 ``{本参考列下标: alt 的列下标}``。未被映射的列原样保留。
    这是本项目 LSC↔VLPFC、LSC↔MTC 两对跨组织检验的核心变换；**列标签保持本
    参考的名字**（因为真值表用的是本参考的名字），列数值来自 ``alt``——这一点
    必须写进产物元数据，否则会被误读成"另一组织自己的下限"。
    """
    S = _as_mat(S)
    A = _as_mat(alt)
    if A.shape[1] != S.shape[1]:
        raise ValueError("the two references have different gene counts (%d vs %d); intersect on a common gene space first"
                         % (S.shape[1], A.shape[1]))
    mapping = {int(k): int(v) for k, v in mapping.items()}
    for v in mapping.values():
        if not (0 <= v < A.shape[0]):
            raise ValueError("mapping target column out of range: %r" % v)
    out = S.copy()
    for j, i in mapping.items():
        out[j] = A[i]
    return out, dict(violation="V7", mapping=mapping, n_cols_replaced=len(mapping),
                     **{k: v for k, v in diagnose(S, out, "V7").items() if k != "name"})


# --------------------------------------------------------------- V8
def blend_genes(S, alt, gene_mask, omega):
    """V8：对 ``gene_mask`` 选中的基因，用 ``alt`` 的同位置数值按 ω 混合。

    用途是用另一建库方式（polyA vs RiboZeroGold）实测的线粒体谱替换/混合本参考
    的线粒体谱。ω = 0 原样、ω = 1 全换成 ``alt``。非掩码基因不受影响。
    """
    S = _as_mat(S)
    A = _as_mat(alt)
    if A.shape != S.shape:
        raise ValueError("the two references must have the same shape: %r vs %r" % (S.shape, A.shape))
    m = np.asarray(gene_mask, dtype=bool).ravel()
    if m.shape != (S.shape[1],):
        raise ValueError("gene_mask must have length %d (number of genes)" % S.shape[1])
    omega = float(omega)
    if not (0.0 <= omega <= 1.0):
        raise ValueError("omega must lie in [0,1], got %r" % omega)
    out = S.copy()
    out[:, m] = (1.0 - omega) * S[:, m] + omega * A[:, m]
    return out, dict(violation="V8", omega=omega, n_genes_in_mask=int(m.sum()),
                     frac_of_reference=float(S[:, m].sum() / S.sum()),
                     **{k: v for k, v in diagnose(S, out, "V8").items() if k != "name"})
