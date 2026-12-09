# floorDecon.inject (R) -- reference-side violation injection.
# 中文对应：参考侧违规注入。Port of floorDecon/inject.py.
#
# Matrix orientation: (cell types x genes), matching nnls.
# 矩阵方向：(细胞类型 x 基因)，与 nnls 一致。
# Every function returns list(S = <matrix>, info = <diagnostics>).
# 每个函数返回 list(S = 扰动后的矩阵, info = 诊断字典)。

.diagnose <- function(S_old, S_new, name = "") {
  A <- as.matrix(S_old); B <- as.matrix(S_new)
  if (!identical(dim(A), dim(B))) stop("shape mismatch")
  cs <- vapply(seq_len(ncol(A)), function(j) {
    a <- A[, j]; b <- B[, j]
    d <- sqrt(sum(a * a)) * sqrt(sum(b * b))
    if (d == 0) NA_real_ else sum(a * b) / d
  }, numeric(1))
  cs <- cs[is.finite(cs)]
  changed <- mean(abs(B - A) > 1e-12)
  denom <- pmax(abs(A), 1e-12)
  rel <- abs(B - A) / denom
  list(name = name,
       col_cos_median = if (length(cs)) stats::median(cs) else NaN,
       col_cos_min = if (length(cs)) min(cs) else NaN,
       frac_genes_changed = changed,
       max_abs_rel_change = if (length(rel)) max(rel) else NaN)
}

# Public: diagnose any before/after pair. 诊断任意注入前后。
diagnose <- function(S_old, S_new, name = "") .diagnose(S_old, S_new, name)

# V2 ambient RNA: S' = (1 - eps) * S + eps * background (per-gene vector).
# V2 环境 RNA：S' = (1-eps)*S + eps*background（background 为每基因向量）。
ambient_contamination <- function(S, epsilon, background = NULL) {
  S <- as.matrix(S)
  if (!(epsilon >= 0 && epsilon < 1)) stop("epsilon must lie in [0,1)")
  bg <- if (is.null(background)) colMeans(S) else as.numeric(background)
  if (length(bg) != ncol(S)) stop("background must be a vector of length n_genes")
  out <- (1 - epsilon) * S + epsilon * matrix(bg, nrow = nrow(S), ncol = ncol(S), byrow = TRUE)
  list(S = out, info = c(list(violation = "V2", epsilon = epsilon),
                         .diagnose(S, out, "V2")))
}

# V3 cell size / RNA content: divide each TYPE row by its per-cell mass, then rescale globally.
# V3 细胞大小 / RNA 含量：每列除以其每细胞质量。
cell_size_equalize <- function(S, mass) {
  S <- as.matrix(S)
  m <- as.numeric(mass)
  if (length(m) != nrow(S)) stop("mass must have length n_types")
  if (any(!is.finite(m)) || any(m <= 0)) stop("mass must be finite and positive")
  out <- S / m
  k <- stats::median(rowSums(S)) / stats::median(rowSums(out))
  out <- out * k
  list(S = out, info = c(list(violation = "V3", mass_ratio = max(m) / min(m),
                              global_rescale = k),
                         .diagnose(S, out, "V3")))
}

# V4 gene length (3' decay): S[, g] <- S[, g] * (L_ref / L_g)^kappa.
# V4 基因长度（3' 衰减）：S[,g] <- S[,g] * (L_ref / L_g)^kappa。
length_bias <- function(S, lengths, kappa = 1, reference = "median") {
  S <- as.matrix(S)
  L <- as.numeric(lengths)
  if (length(L) != ncol(S)) stop("lengths must have length n_genes")
  if (any(!is.finite(L)) || any(L <= 0)) stop("lengths must be finite and positive")
  ref <- switch(reference, median = stats::median(L), mean = mean(L),
                stop("reference must be 'median' or 'mean'"))
  out <- S * matrix((ref / L)^kappa, nrow = nrow(S), ncol = ncol(S), byrow = TRUE)
  list(S = out, info = c(list(violation = "V4", kappa = kappa, reference = reference),
                         .diagnose(S, out, "V4")))
}

# V5 annotation mixing: TYPE row j becomes (1 - phi) * S[j, ] + phi * S[pairs[j], ].
# V5 注释同源：第 j 列变为 (1-phi)*S[,j] + phi*S[,pairs[j]]。
# pairs is explicit so the result is reproducible across languages.
# pairs 显式给出，保证跨语言可复现。
annotation_column_mix <- function(S, phi, pairs) {
  S <- as.matrix(S)
  if (!(phi >= 0 && phi <= 1)) stop("phi must lie in [0,1]")
  if (missing(pairs)) stop("pairs must be supplied explicitly (named integer vector)")
  idx <- as.integer(pairs); tgt <- as.integer(names(pairs))
  if (any(idx == tgt)) stop("pairs contains a self-map; phi would have no effect")
  if (any(tgt < 1) || any(tgt > nrow(S)) || any(idx < 1) || any(idx > nrow(S)))
    stop("a target row in pairs is out of range")
  out <- S
  for (k in seq_along(tgt)) out[tgt[k], ] <- (1 - phi) * S[tgt[k], ] + phi * S[idx[k], ]
  list(S = out, info = c(list(violation = "V5", phi = phi, n_cols_changed = length(tgt)),
                         .diagnose(S, out, "V5")))
}

# V6 missing reference genes: zero the rows flagged in mask.
# V6 参考缺基因：把 mask 标记为 TRUE 的基因行置零。
gene_dropout <- function(S, mask) {
  S <- as.matrix(S)
  m <- as.logical(mask)
  if (length(m) != ncol(S)) stop("mask must have length n_genes")
  out <- S
  out[, m] <- 0
  list(S = out, info = c(list(violation = "V6", frac = mean(m), n_genes_dropped = sum(m)),
                         .diagnose(S, out, "V6")))
}
