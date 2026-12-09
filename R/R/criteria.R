# floorDecon.criteria (R) -- pure functions implementing the detection-limit criteria.
# 中文对应：判据的纯函数实现。Port of floorDecon/criteria.py; kept numerically identical.
#
# C2 threshold       thr   = mean(estimates at truth 0) + t(0.95, n0-1) * SE0 / sqrt(n0)
# continuous bound   p*    = t(0.95, n0-1) * SE0 / b      b = OLS slope of positive-level est on truth
# grid floor         floor = smallest grid level g with p* <= g
# sustained criterion      = lowest level l such that l and every higher level exceed thr
#
# Units: se0 and est share one unit (usually a fraction); p* is returned as a percentage.
# 单位：se0 与 est 同单位（通常为分数）；p* 以百分数返回。
# Degeneracy: b <= 0 or n0 < 2 gives NaN, never 0.
# 退化：b <= 0 或 n0 < 2 返回 NaN，绝不返回 0。

GRID_DEFAULT <- c(0.1, 0.3, 1.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0)
.ALPHA_DEFAULT <- 0.95

# One-sided alpha t quantile; n0 = number of replicates at truth 0.
# 单侧 alpha 的 t 分位；n0 = 零真值处的重复数。
null_threshold <- function(est_at_zero, alpha = .ALPHA_DEFAULT) {
  x <- as.numeric(est_at_zero)
  x <- x[is.finite(x)]
  if (length(x) < 2L) return(NaN)
  mean(x) + qt(alpha, length(x) - 1L) * sd(x) / sqrt(length(x))
}

# Gain b = OLS slope of positive-level estimates on the true fraction (intercept included).
# 增益 b = 正档估计对真实比例的 OLS 斜率（含截距）。
fit_b <- function(est_pos, truth_pos) {
  e <- as.numeric(est_pos); t <- as.numeric(truth_pos)
  if (length(e) < 3L || length(e) != length(t)) return(NaN)
  if (any(!is.finite(e)) || any(!is.finite(t))) return(NaN)
  if (diff(range(t)) <= 0) return(NaN)
  unname(coef(lm(e ~ t))[2L])
}

# Continuous detection bound p_star; NaN when b <= 0 or n0 < 2.
# 连续检测边界 p*；b <= 0 或 n0 < 2 时返回 NaN。
pstar <- function(se0, b, n0, alpha = .ALPHA_DEFAULT, to_percent = TRUE) {
  if (!is.finite(se0) || !is.finite(b) || b <= 0 || n0 < 2L) return(NaN)
  v <- qt(alpha, n0 - 1L) * se0 / b
  if (isTRUE(to_percent)) v * 100 else v
}

# Round the continuous bound up to a grid level; NaN maps to the largest level.
# 把连续边界向上取整到网格档；NaN 映射到最大档（"边界不可测"，不是"下限等于最大值"）。
ceiling_to_grid <- function(p, grid = GRID_DEFAULT) {
  g <- sort(as.numeric(grid))
  if (length(p) != 1L || is.na(p) || !is.finite(p)) return(max(g))
  for (v in g) if (p <= v) return(v)
  max(g)
}

# Sustained criterion: lowest positive level whose own and all higher means exceed threshold.
# 持续判据：最低的正档 l，使 l 及以上所有（存在的）档均值都大于 threshold。
sustained_floor <- function(level_means, threshold, levels = NULL) {
  if (!is.finite(threshold)) return(NaN)
  if (is.null(names(level_means))) {
    if (is.null(levels)) stop("level_means must be named, or supply levels")
    lv <- as.numeric(levels); mn <- as.numeric(level_means)
  } else {
    lv <- as.numeric(names(level_means)); mn <- as.numeric(level_means)
  }
  o <- order(lv); lv <- lv[o]; mn <- mn[o]
  for (i in seq_along(lv)) {
    if (lv[i] <= 0) next
    if (all(mn[i:length(mn)] > threshold)) return(lv[i])
  }
  NaN
}
