# floorDecon.checklist (R) -- reporting-completeness checklist (I1-I6).
# 中文对应：报告完整性清单。Port of floorDecon/checklist.py.
#
# Each item 0 / 1 / 2; not assessable -> NA, excluded from the denominator.
# 每项 0/1/2；不可评估记 NA，不进分母。
# Index = 1.5 * mean(assessable), so all-maximum maps to 3.0.
# 指数 = 1.5 * 可评估项均值，使各项满分映射到 3.0。

ITEMS <- list(
  I1 = list(name = "Methods and hyperparameters",
            name_zh = "方法与超参",
            desc = "method, hyperparameters and implementation version stated"),
  I2 = list(name = "Fraction scale", name_zh = "归一化口径",
            desc = "absolute tissue fraction vs relative score; linear vs log"),
  I3 = list(name = "Calibration design", name_zh = "校准设计",
            desc = "injection gradient / dilution series / known-truth calibration"),
  I4 = list(name = "Measured floor", name_zh = "实测下限",
            desc = "a measured detection limit reported together with its criterion"),
  I5 = list(name = "Reference stability", name_zh = "参考稳定性",
            desc = "reference / marker sensitivity, leave-one-donor and similar"),
  I6 = list(name = "Uncertainty", name_zh = "不确定度",
            desc = "interval / replicates / bootstrap on the fractions, not model AUC alone")
)

INDEX_SCALE <- 1.5

.norm <- function(v) {
  if (is.null(v) || length(v) == 0) return(NA_real_)
  if (is.na(v)) return(NA_real_)
  as.numeric(v)
}

# 0-3 index; NA when nothing is assessable.
# 0-3 指数；无任何可评估项时返回 NA。
compliance_index <- function(scores) {
  v <- vapply(names(ITEMS), function(k) .norm(scores[[k]]), numeric(1))
  v <- v[!is.na(v)]
  if (!length(v)) return(NA_real_)
  INDEX_SCALE * sum(v) / length(v)
}

# Structured report for the given item scores.
# 给定各项分数，返回结构化报告。
score_report <- function(scores, ref = "", strict = FALSE) {
  out <- list(ref = ref, items = list(), n_assessable = 0L)
  for (k in names(ITEMS)) {
    v <- .norm(scores[[k]])
    if (strict && !is.na(v) && !(v %in% c(0, 1, 2)))
      stop(sprintf("scores must be 0/1/2 or NA: %s = %s", k, v))
    out$items[[k]] <- list(name = ITEMS[[k]]$name, name_zh = ITEMS[[k]]$name_zh,
                           description = ITEMS[[k]]$desc,
                           score = if (is.na(v)) NULL else v,
                           assessable = !is.na(v))
    if (!is.na(v)) out$n_assessable <- out$n_assessable + 1L
  }
  out$compliance_index <- compliance_index(scores)
  out
}
