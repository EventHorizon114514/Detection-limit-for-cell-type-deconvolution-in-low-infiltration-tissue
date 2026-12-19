# floorDecon（中文版）

> 英文原版见 [README.md](README.md)。两版内容一一对应，本页仅供中文使用者阅读。

bulk 细胞类型去卷积的**检出下限判据**、**参考侧违规注入**与**报告完整性清单**。

本包只回答一个问题：**真实比例低到什么程度，去卷积结果就不再可信地被检出；而这个界限由参考的哪些属性决定？**
它不替你做去卷积，也不替你选判据。你给它一张掺入梯度表（已知比例 × 重复 × 估计值）
或一个参考签名矩阵，它还给你判据量、被注入扰动后的参考、以及清单分数。

配套论文：*Detection limits of cell-type deconvolution in low-infiltration tissues: a measured
floor, an analytic boundary, and what actually moves them*（低浸润组织中细胞类型去卷积的检出下限）。
论文中判据一节、违规梯与文献评分表的数字，都可用本包加存档的网格表重算。

## 安装

```bash
pip install "git+https://github.com/EventHorizon114514/Detection-limit-for-cell-type-deconvolution-in-low-infiltration-tissue.git@v0.3.0"
```

或从本地源码安装：

```bash
pip install .          # 需要 numpy / scipy / pandas
pip install ".[io]"    # 额外装 h5py，供 read_h5ad_var 使用
pip install ".[dev]"   # 额外装 pytest
```

`python -m floorDecon ...` 与安装后的 `floorDecon ...` 命令等价。

## 快速上手

### 1. 从掺入梯度算检出下限

```python
import numpy as np
from floorDecon import criteria

levels = np.array([0.0, 0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0])
est = {0.0: np.array([0.004, 0.006, 0.003, 0.005, 0.007]),
       0.1: np.array([0.0004, 0.0005, 0.0006]),
       0.3: np.array([0.0028, 0.0032, 0.0030]),
       1.0: np.array([0.0096, 0.0104, 0.0100]),
       3.0: np.array([0.0295, 0.0305, 0.0300]),
       5.0: np.array([0.0495, 0.0505, 0.0500]),
       7.0: np.array([0.0695, 0.0705, 0.0700]),
      10.0: np.array([0.0995, 0.1005, 0.1000]),
      20.0: np.array([0.199, 0.203, 0.201]),
      40.0: np.array([0.398, 0.402, 0.401])}

thr = criteria.null_threshold(est[0.0])                    # 真值 0 处的单侧 95% 上界
POS = [lv for lv in levels if 0 < lv <= 3.0]              # 0.1, 0.3, 1.0, 3.0
b = criteria.fit_b([est[lv].mean() for lv in POS],         # 取这些档位上的估计
                   [lv / 100.0 for lv in POS])             # 真值必须传「分数」，不是百分数
p_star = criteria.pstar(est[0.0].std(ddof=1), b, n0=len(est[0.0]))   # 返回百分数
floor = criteria.sustained_floor({lv: est[lv].mean() for lv in levels}, thr, levels=levels)
```

### 2. 注入一种参考侧违规

所有注入函数返回 **(扰动后的矩阵, 诊断字典)** 二元组。

```python
import numpy as np
from floorDecon import inject

S  = np.load("signature.npy")        # 形状：(细胞类型 × 基因)
L  = np.load("gene_length_bp.npy")
bg = S.mean(0)                       # 跨类型组织均值 → 长度 = 基因数 的向量

S_amb, i_amb = inject.ambient_contamination(S, epsilon=0.01, background=bg)
S_len, i_len = inject.length_bias(S, L, kappa=0.072, reference="median")
S_mix, i_mix = inject.annotation_column_mix(S, phi=0.10, rng=np.random.default_rng(42))
S_drp, i_drp = inject.gene_dropout(S, frac=0.10, rng=np.random.default_rng(42), mode="zero")
```

### 3. 给一篇论文打报告完整性分

```python
from floorDecon import checklist

scores = {"I1": 2, "I2": 1, "I3": 0, "I4": 0, "I5": 0, "I6": None}   # None = 不可评估
print(checklist.compliance_index(scores))        # 0–3 指数
```

## API

| 模块 | 函数 |
|---|---|
| `criteria` | `null_threshold`, `pstar`, `fit_b`, `ceiling_to_grid`, `sustained_floor`, `evaluate_gradient` |
| `inject` | `ambient_contamination`, `cell_size_equalize`, `length_bias`, `annotation_column_mix`, `gene_dropout`, `replace_columns`, `blend_genes`, `diagnose`, `LADDER` |
| `checklist` | `ITEMS`, `score_report`, `compliance_index`, `audit` |
| `align` | `infer_id_kind`, `decode_var_group`, `read_h5ad_var`, `build_symbol_ensembl_map`, `to_ensembl`, `common_genes`, `map_labels` |
| `inflation` | `inflation_summarize`, `inflation_table` |

## 本包强制的五条规矩

1. **单位。** `est` 与 `se0` 用**分数**；`b` **无量纲**（真值也传分数，无偏时约等于 1）；
   `pstar()` 返回**百分数**。三处单位任一错位，结果就差 100 倍或 10000 倍。
2. **两个尺度不可互比。** 网格下限与连续量 `p_star` 是不同的量。**禁止**用「下限档之差」当效应量。
3. **退化必须显式。** `b <= 0`、`SE0 == 0` 或 `n0 < 2` 一律返回 `NaN`，绝不返回 0——
   静默的 0 会被读成「没有检出下限」。
4. **对齐失败就报错。** 先判标识体系；交集为空时抛错，而不是返回一张空表。
5. **注入必须可证。** 每个注入都返回诊断（`col_cos_median`、`col_cos_min`、`frac_genes_changed`）；
   没有诊断，阴性结果无法解释。

## 矩阵方向

本包使用 **(细胞类型 × 基因)**，与 `nnls` 一致（行 = 方程，列 = 未知数）。
有些流水线（包括我们自己的）构造的是转置矩阵，调用前请先转置。
方向传错会报错，例如 `lengths must have length n_genes`。

## 测试与验收

```bash
python -m pytest floorDecon/tests -q     # 50 个测试
python -m floorDecon selftest            # 17 项断言组
python validation/run_validation.py      # 复现论文存档数值
```

`run_validation.py` **不需要任何仓库外数据**：T1 与 T3 用 `validation/` 里附带的副本即可运行。
T2（参考缺失）与 T4（注入复现）需要存档中的混合矩阵缓存（不在仓库内），
除非给定 `--archive <结果存档路径>`，否则**跳过并打印原因**。

验收套件复现到什么程度，精确写法如下：

| 块 | 结果 |
|---|---|
| T1，存档 `none` 梯度上的 `p*` | 比对 468/468 组；最大相对差 **8.28×10⁻¹³**（改用 `--archive` 自带副本时为 8.15×10⁻¹³） |
| T1，持续下限 | **468/468 格完全一致** |
| T3，报告清单指数 | **11 行中 10 行**重算一致；**第 11 行按构造不可评估**（那篇单细胞/空间研究我们不评分），故无指数 |
| T4，注入复现（需 `--archive`） | 各块最大相对差 **1.5×10⁻¹¹**；判定 PASS |

`python floorDecon/tests/selftest.py`（按路径直跑）**不支持**——该模块使用包内相对导入。
请用 `python -m floorDecon selftest` 或 `python -m floorDecon.tests.selftest`。

### 关于仓库体积

`validation/t4_out/t4_gradient_LSC.csv` 为 **17.0 MB**（224,640 行的梯度表）。它是**有意**提交的：
正因为它，T1 才不需要任何外部存档即可运行。仓库其余文件均在 200 KB 以下。
若需更轻的克隆，可用 `git clone --filter=blob:none`，或改从 release 资产取该文件。

## R 脚本

`R/R/` 下有与 Python 数值等价的实现（判据、注入、清单），形式是**普通脚本，不是 R 包**
（没有 `DESCRIPTION`／`NAMESPACE`／`man/`；为何发布脚本而不是一个过不了 `R CMD check` 的包，
见 `R/README.md`）。

```r
# 在仓库根目录
source("R/R/criteria.R"); source("R/R/inject.R"); source("R/R/checklist.R")

thr   <- null_threshold(est0)                    # 真值 0 处的单侧 95% 上界
b     <- fit_b(est_pos, pos_fraction)            # 真值用分数
pstar <- pstar(se0, b, n0)                       # 百分数
floor <- sustained_floor(level_means, thr)       # 网格档
```

跨语言一致性由**测试强制**，不是口头承诺：

```bash
python R/tests/make_parity_data.py     # 导出输入与 Python 端期望值
Rscript R/tests/test-parity.R          # R 端重算并比对（容差 1e-10）
# -> parity: 22 passed, 0 failed / PARITY OK
```

R 侧需要 `jsonlite`；所有注入函数都接受显式 `pairs` / `mask`，因此跨语言可复现，不依赖共享随机种子。

## 许可

MIT，见 `LICENSE`。

## 0.3.0 — 概率校准

新增 `rank_cutoff`、`sustained_probability_boundary`、`few_point_boundary` 和
`evaluate_detection`，输入为 0–1 比例，使用独立的校准与验证供体。输出包括经验假阳性率、
候选 LoD/LoQ、供体 bootstrap 区间和每个供体空白样本任意阳性事件概率的 exact 上置信界。
有限的候选下限本身不足以证明假阳性率控制达标。

CLI 示例（输入列 fold、donor、role=cal/test、level、estimate_cell、target、method）：

```
python -m floorDecon probability --gradient predictions.csv --out probability --group-cols target,method
```

既有 C2 和 p* API 保留。校准与验证阶段的每个供体均需具有已知空白，验证供体需使用相同且完整的浓度网格。
跨折参考复用导致依赖时，供体事件上置信界仅作描述性解释。
R 脚本提供秩阈值、持续概率界限及少点近似，完整的供体级验证功能和 CLI 由 Python 实现。
