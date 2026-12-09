# Cross-language parity test: the R port must reproduce the Python values.
# 跨语言对拍：R 端必须复现 Python 端的数值。
#
# Run:  Rscript tests/test-parity.R      (from the R/ directory)
# Requires: jsonlite

suppressPackageStartupMessages(library(jsonlite))
HERE <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])))
if (is.na(HERE) || !nzchar(HERE)) HERE <- getwd()
ROOT <- dirname(HERE)
source(file.path(ROOT, "R", "criteria.R"))
source(file.path(ROOT, "R", "inject.R"))
source(file.path(ROOT, "R", "checklist.R"))

J <- fromJSON(file.path(HERE, "parity_data.json"), simplifyVector = TRUE)
TOL <- 1e-10
n_pass <- 0L; n_fail <- 0L; fails <- character(0)

chk <- function(label, got, want, tol = TOL) {
  g <- as.numeric(got); w <- as.numeric(want)
  ok <- length(g) == length(w) && all(is.finite(g) == is.finite(w)) &&
        all(abs(g[is.finite(g)] - w[is.finite(w)]) <= tol * pmax(1, abs(w[is.finite(w)])))
  if (isTRUE(ok)) { n_pass <<- n_pass + 1L }
  else {
    n_fail <<- n_fail + 1L
    fails <<- c(fails, sprintf("%s: got %s want %s", label,
                               paste(signif(g, 12), collapse = ","),
                               paste(signif(w, 12), collapse = ",")))
  }
}
as_mat <- function(x) {
  if (is.matrix(x)) return(matrix(as.numeric(x), nrow = nrow(x), ncol = ncol(x)))
  m <- do.call(rbind, lapply(x, function(r) as.numeric(unlist(r))))
  matrix(as.numeric(m), nrow = nrow(m), ncol = ncol(m))
}
chk_all_mat <- function(label, got, want) {
  G <- as_mat(got); W <- as_mat(want)
  if (identical(dim(G), dim(W)) && max(abs(G - W)) <= TOL * max(1, max(abs(W)))) {
    n_pass <<- n_pass + 1L
  } else {
    n_fail <<- n_fail + 1L
    fails <<- c(fails, sprintf("%s: matrix mismatch (max abs diff %.3g)", label,
                               max(abs(G - W))))
  }
}

## ---- criteria -------------------------------------------------------------
est0 <- as.numeric(J$est[["0.0"]])
chk("null_threshold", null_threshold(est0), J$thr)

pos_lv <- as.numeric(J$pos_levels)
pos_frac <- pos_lv / 100
pos_est <- vapply(pos_lv, function(lv) mean(as.numeric(J$est[[sprintf("%.1f", lv)]])), numeric(1))
chk("fit_b", fit_b(pos_est, pos_frac), J$b)
chk("pstar", pstar(J$se0, fit_b(pos_est, pos_frac), length(est0)), J$pstar)
chk("se0", sd(est0), J$se0)

lms <- vapply(names(J$level_means), function(k) as.numeric(J$level_means[[k]]), numeric(1))
names(lms) <- names(J$level_means)
chk("sustained_floor", sustained_floor(lms, J$thr), J$floor)

cc <- as_mat(J$ceiling_cases)
for (i in seq_len(nrow(cc))) {
  chk(sprintf("ceiling_to_grid(%.3f)", cc[i, 1]), ceiling_to_grid(cc[i, 1]), cc[i, 2], tol = 0)
}

## ---- injections -----------------------------------------------------------
S <- as_mat(J$S)
bg <- as.numeric(J$background); L <- as.numeric(J$lengths)
mk <- as.logical(J$mask); ms <- as.numeric(J$mass)
pairs <- setNames(as.integer(J$pairs_src0) + 1L, as.character(as.integer(J$pairs_tgt0) + 1L))

a <- ambient_contamination(S, J$epsilon, bg)
chk_all_mat("ambient S", a$S, J$expected$ambient$S)
chk("ambient col_cos_median", a$info$col_cos_median, J$expected$ambient$diagnosis$col_cos_median)
chk("ambient frac_genes_changed", a$info$frac_genes_changed,
    J$expected$ambient$diagnosis$frac_genes_changed)

b1 <- cell_size_equalize(S, ms)
chk_all_mat("size S", b1$S, J$expected$size$S)
chk("size col_cos_min", b1$info$col_cos_min, J$expected$size$diagnosis$col_cos_min)

c1 <- length_bias(S, L, kappa = J$kappa, reference = "median")
chk_all_mat("length S", c1$S, J$expected$length$S)
chk("length col_cos_median", c1$info$col_cos_median,
    J$expected$length$diagnosis$col_cos_median)

d1 <- annotation_column_mix(S, J$phi, pairs)
chk_all_mat("annot S", d1$S, J$expected$annot$S)
chk("annot col_cos_min", d1$info$col_cos_min, J$expected$annot$diagnosis$col_cos_min)

e1 <- gene_dropout(S, mk)
chk_all_mat("dropout S", e1$S, J$expected$dropout$S)
chk("dropout n_dropped", e1$info$n_genes_dropped, J$expected$dropout$diagnosis$frac_genes_changed * length(mk))

## ---- checklist ------------------------------------------------------------
sc <- as.list(J$checklist$scores)
sc <- lapply(sc, function(v) if (is.null(v) || (length(v) == 1 && is.na(v))) NA_real_ else as.numeric(v))
chk("compliance_index", compliance_index(sc), J$checklist$compliance_index)
chk("n_assessable", score_report(sc)$n_assessable, J$checklist$n_assessable, tol = 0)

## ---- summary --------------------------------------------------------------
cat(sprintf("\nparity: %d passed, %d failed\n", n_pass, n_fail))
if (n_fail > 0) {
  cat(paste0("  ", fails, collapse = "\n"), "\n")
  quit(status = 1L)
}
cat("PARITY OK\n")
