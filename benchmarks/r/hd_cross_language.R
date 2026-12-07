# High-dimension study: the candidate preparations in R, next to Python
# (called by benchmarks/34_hd_cross_language.py).
# args: <dir> with X.bin (doubles, row-major), meta.json (n, d, K, k_graph, tau, idx (0-based), q_local, k_local,
#       iters, ica_q, W0 file) and, for the reference floor, ref_<b>.bin (the reference samples drawn in Python).
# Writes r_out.json and the arrays named there.  Nothing here needs Python at run time: the files only carry the
# inputs that must be shared for an exact comparison (data, vertices, reference samples, the ICA start).
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "atdc_proto.R"))
dir <- args[1]
meta <- fromJSON(file.path(dir, "meta.json"))
X <- matrix(readBin(file.path(dir, "X.bin"), "double", meta$n * meta$d), nrow = meta$n, byrow = TRUE)
n <- meta$n; idx <- meta$idx + 1L
out <- list()
tm <- function(expr) { t0 <- proc.time()[[3]]; force(expr); proc.time()[[3]] - t0 }

# intrinsic dimension (Levina-Bickel with MacKay-Ghahramani averaging) from the K distances of the vertices
intrinsic_dim <- function(dist) {
  K <- ncol(dist)
  lr <- log(dist[, K] / dist[, -K, drop = FALSE])
  1 / mean(rowMeans(lr))
}
tree_on <- function(R, tau) {
  d <- ncol(R)
  nn <- if (d <= 6) "RANN" else "matrix"
  V <- R[idx, , drop = FALSE]
  dk <- RANN::nn2(R, V, k = meta$K + 1)$nn.dists[, -1, drop = FALSE]   # K distances for the dimension estimate
  d_hat <- intrinsic_dim(dk)
  fit <- subsample_tree(R, idx, meta$K, meta$k_graph, nn = nn)
  # the prototype uses the ambient dimension; rescale to the estimate (f = c - dim log r, constants differ only
  # by a shift, which the tree ignores): prominences in the unit of the Python default
  fit$tree$f <- fit$tree$f * d_hat / d; fit$tree$level <- fit$tree$level * d_hat / d
  fit$f <- fit$f * d_hat / d
  lab <- label_all(fit, R, tau)
  list(fit = fit, labels = lab$labels, d_hat = d_hat,
       prom = sort(fit$tree$f[fit$tree$dying] - fit$tree$level, decreasing = TRUE))
}
write_lab <- function(lab, name) writeBin(as.integer(lab - 1L), file.path(dir, name))

## 1. PCA with the number of components above the Marchenko-Pastur edge ------------------------------------------
t_pca <- tm({
  pc <- prcomp(X, center = TRUE, scale. = FALSE)
  ev <- pc$sdev^2
  q <- sum(ev > median(ev) * (1 + sqrt(length(ev) / n))^2)
  S <- pc$x[, seq_len(max(q, 1)), drop = FALSE]
})
out$pca <- list(q = q, eig = ev[1:min(8, length(ev))], time = t_pca)
writeBin(as.vector(t(S)), file.path(dir, "pca_r.bin"))
t_tree <- tm(tp <- tree_on(S, meta$tau))
out$pca$tree_time <- t_tree; out$pca$d_hat <- tp$d_hat; out$pca$prom <- tp$prom[1:10]
out$pca$n_clusters <- length(tree_peaks(tp$fit$tree, meta$tau))
write_lab(tp$labels, "labels_pca_r.bin")
writeBin(tp$fit$f, file.path(dir, "f_pca_r.bin"))

## 2. reference floor on the PCA scores: the SAME reference samples as Python, and R's own ------------------------
ref_max <- function(R0) {
  d <- ncol(R0)
  fit <- subsample_tree(R0, idx, meta$K, meta$k_graph, nn = if (d <= 6) "RANN" else "matrix")
  max(fit$tree$f[fit$tree$dying] - fit$tree$level) * tp$d_hat / d
}
shared <- c()
for (b in seq_len(meta$B_ref) - 1L) {
  R0 <- matrix(readBin(file.path(dir, sprintf("ref_%d.bin", b)), "double", n * ncol(S)), nrow = n, byrow = TRUE)
  shared <- c(shared, ref_max(R0))
}
set.seed(meta$seed)
A <- chol(cov(S))                                   # t(A) %*% A = cov
own <- c()
t_ref <- tm(for (b in seq_len(meta$B_ref)) {
  R0 <- sweep(matrix(rnorm(n * ncol(S)), n) %*% A, 2, colMeans(S), "+")
  own <- c(own, ref_max(R0))
})
out$reference <- list(shared = shared, own = own, time = t_ref)

## 3. local PCA projection (k neighbours, q dimensions, the given number of passes) ------------------------------
local_pca_denoise <- function(X, k, q) {
  ind <- RANN::nn2(X, X, k = k)$nn.idx              # the row itself is among its neighbours
  out <- X
  for (i in seq_len(nrow(X))) {
    N <- X[ind[i, ], , drop = FALSE]
    mu <- colMeans(N)
    C <- sweep(N, 2, mu)
    V <- eigen(crossprod(C), symmetric = TRUE)$vectors[, seq_len(q), drop = FALSE]
    out[i, ] <- mu + V %*% crossprod(V, X[i, ] - mu)
  }
  out
}
if (!is.null(meta$k_local)) {
  Y <- X
  t_lp <- tm(for (it in seq_len(meta$iters)) Y <- local_pca_denoise(Y, meta$k_local, meta$q_local))
  writeBin(as.vector(t(Y)), file.path(dir, "lpca_r.bin"))
  tl <- tree_on(Y, meta$tau)
  out$lpca <- list(time = t_lp, d_hat = tl$d_hat, n_clusters = length(tree_peaks(tl$fit$tree, meta$tau)))
  write_lab(tl$labels, "labels_lpca_r.bin")
}

## 4. least-Gaussian directions: fastICA with the start matrix given by Python -----------------------------------
if (requireNamespace("fastICA", quietly = TRUE) && !is.null(meta$ica_d)) {
  W0 <- matrix(readBin(file.path(dir, "W0.bin"), "double", meta$ica_d^2), nrow = meta$ica_d, byrow = TRUE)
  t_ica <- tm({
    ic <- fastICA::fastICA(X, n.comp = meta$ica_d, alg.typ = "parallel", fun = "logcosh", maxit = 500, tol = 1e-3,
                           w.init = W0)
    Sx <- ic$S
    kurt <- apply(Sx, 2, function(v) mean((v - mean(v))^4) / mean((v - mean(v))^2)^2 - 3)
    keep <- order(-abs(kurt))[seq_len(meta$ica_q)]
  })
  writeBin(as.vector(t(Sx[, keep, drop = FALSE])), file.path(dir, "ica_r.bin"))
  ti <- tree_on(Sx[, keep, drop = FALSE], meta$tau)
  out$ica <- list(time = t_ica, kurt = kurt[keep], n_clusters = length(tree_peaks(ti$fit$tree, meta$tau)),
                  version = as.character(packageVersion("fastICA")))
  write_lab(ti$labels, "labels_ica_r.bin")
} else out$ica <- list(error = "fastICA not installed")
out$R <- R.version.string
write_json(out, file.path(dir, "r_out.json"), digits = NA, auto_unbox = TRUE)
