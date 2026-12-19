# R scripts (not an R package) · R 脚本（不是 R 包）

This directory holds **plain R scripts**, kept deliberately so: they are sourced, not installed.
It is *not* an R package — there is no `DESCRIPTION`, no `NAMESPACE` and no `man/`. That choice is
honest rather than convenient: a directory with those three files but without documentation would
fail `R CMD check` with 14 "undocumented objects" warnings, so we publish scripts and say so.

本目录是**普通 R 脚本**，有意做成这样：`source()` 载入，不需要安装。它**不是 R 包**——
没有 `DESCRIPTION`／`NAMESPACE`／`man/`。这一选择是为了诚实：若塞进那三个文件却不写文档，
`R CMD check` 会对 14 个导出对象全部报 "undocumented"，所以我们发布脚本并如实说明。

## Files · 文件

| File | Content |
|---|---|
| `R/criteria.R` | `null_threshold`, `fit_b`, `pstar`, `ceiling_to_grid`, `sustained_floor` |
| `R/inject.R` | V2–V6 injections + `diagnose` (explicit `pairs` / `mask`, so results are reproducible across languages) |
| `probability.R` | `rank_cutoff`, `sustained_probability_boundary`, `few_point_boundary` (unit fractions) |
| `R/checklist.R` | `ITEMS`, `compliance_index`, `score_report` |
| `tests/make_parity_data.py` | exports inputs and the Python-side expected values to `tests/parity_data.json` |
| `tests/test-parity.R` | recomputes them in R and compares (tolerance 1e-10) |

## Usage · 用法

```r
# from the repository root · 在仓库根目录
source("R/R/criteria.R")
source("R/R/inject.R")
source("R/R/checklist.R")
source("R/probability.R")

thr <- null_threshold(est0)               # one-sided 95% bound at truth 0
b   <- fit_b(est_pos, pos_fraction)       # truth as fractions, not percentages
pst <- pstar(se0, b, n0)                  # percent
flr <- sustained_floor(level_means, thr)  # grid level
```

## Parity test · 跨语言对拍

```bash
python R/tests/make_parity_data.py    # needs the Python package importable
Rscript R/tests/test-parity.R         # -> parity: 22 passed, 0 failed / PARITY OK
```

Requires `jsonlite` on the R side. 需要 R 侧安装 `jsonlite`。
