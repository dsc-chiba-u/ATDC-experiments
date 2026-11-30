# What existing R packages return for a density cluster tree, its plot and a
# resampling stability (called by benchmarks/22_existing_features.py).
# args: <dir> with X.bin (doubles, row-major) and meta.json (n, d, seed, K).
# Writes out.json: records (tool, item, value).  A package that is not
# installed is recorded as such, never skipped silently.
suppressPackageStartupMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
meta <- fromJSON(file.path(dir, "meta.json"))
X <- matrix(readBin(file.path(dir, "X.bin"), "double", meta$n * meta$d), nrow = meta$n, byrow = TRUE)
n <- meta$n
set.seed(meta$seed)
out <- list()
rec <- function(tool, item, value) out[[length(out) + 1L]] <<- list(tool = tool, item = item, value = as.character(value))
timed <- function(expr, limit = 1800) {            # "wall / CPU" seconds; CPU because the machine may be shared
  t0 <- proc.time()
  ok <- tryCatch({setTimeLimit(elapsed = limit, transient = TRUE); force(expr); TRUE},
                 error = function(e) conditionMessage(e))
  setTimeLimit(elapsed = Inf)
  dt <- proc.time() - t0
  list(ok = ok, s = sprintf("%.2f / %.2f", dt[[3]], dt[[1]] + dt[[2]]))
}
pdf(NULL)                                           # plots are drawn, not kept

## dbscan::hdbscan ------------------------------------------------------------
if (requireNamespace("dbscan", quietly = TRUE)) {
  tool <- paste("dbscan::hdbscan", packageVersion("dbscan"))
  for (nn in c(5000L, n)) {
    r <- timed(h <- dbscan::hdbscan(X[seq_len(nn), ], minPts = max(nn %/% 100L, 10L)))
    rec(tool, sprintf("wall / CPU [s], n = %d", nn), if (isTRUE(r$ok)) r$s else paste("failed:", r$ok))
  }
  if (exists("h")) {
    rec(tool, "fields", paste(names(h), collapse = " "))
    rec(tool, "clusters, share unlabelled", sprintf("%d, %.2f", max(h$cluster), mean(h$cluster == 0)))
    rec(tool, "plot(h) runs (simplified tree)", isTRUE(tryCatch({plot(h); TRUE}, error = function(e) FALSE)))
    rec(tool, "h$hc is an hclust", inherits(h$hc, "hclust"))
    hs <- quantile(h$hc$height, c(0.5, 0.8, 0.9, 0.95, 0.99))   # cut the hierarchy without refitting
    big <- vapply(hs, function(x) sum(table(cutree(h$hc, h = x)) >= h$minPts), 0L)
    rec(tool, "groups of at least minPts rows at five cuts of h$hc", paste(big, collapse = " "))
    rec(tool, "cluster_scores (one score per cluster)", paste(sprintf("%.3f", h$cluster_scores), collapse = " "))
    rec(tool, "resampling stability", "none in the function")
  }
} else rec("dbscan::hdbscan", "installed", FALSE)

## TDA::clusterTree -----------------------------------------------------------
if (requireNamespace("TDA", quietly = TRUE)) {
  tool <- paste("TDA::clusterTree", packageVersion("TDA"))
  for (nn in c(2000L, 5000L, n)) {
    r <- timed(tr <- TDA::clusterTree(X[seq_len(nn), ], k = meta$K, density = "knn", printProgress = FALSE))
    rec(tool, sprintf("wall / CPU [s], n = %d", nn), if (isTRUE(r$ok)) r$s else paste("failed:", r$ok))
    if (!isTRUE(r$ok)) break
  }
  if (exists("tr")) {
    rec(tool, "fields", paste(names(tr), collapse = " "))
    rec(tool, "branches in the tree", length(tr$id))
    rec(tool, "leaves (branches without children)", sum(vapply(tr$children, length, 0L) == 0))
    rec(tool, "plot(type = 'lambda') runs", isTRUE(tryCatch({plot(tr, type = "lambda"); TRUE}, error = function(e) FALSE)))
    rec(tool, "arguments", paste(names(formals(TDA::clusterTree)), collapse = " "))
  }
} else rec("TDA::clusterTree", "installed", FALSE)

## fpc::clusterboot around a density clustering -------------------------------
if (requireNamespace("fpc", quietly = TRUE) && requireNamespace("dbscan", quietly = TRUE)) {
  tool <- paste("fpc::clusterboot", packageVersion("fpc"))
  cbi <- function(data, minPts, ...) {              # the interface function a user has to write
    cl <- dbscan::hdbscan(data, minPts = minPts)$cluster
    cl[cl == 0] <- max(cl) + 1L                     # unlabelled rows as one more group
    list(result = cl, nc = max(cl), partition = cl, clustermethod = "hdbscan",
         clusterlist = lapply(seq_len(max(cl)), function(k) cl == k))
  }
  nn <- 5000L
  r <- timed(cb <- fpc::clusterboot(X[seq_len(nn), ], B = 20, bootmethod = "subset", subtuning = floor(0.8 * nn),
                                    clustermethod = cbi, minPts = max(nn %/% 100L, 10L), count = FALSE, seed = meta$seed))
  rec(tool, sprintf("wall / CPU [s], n = %d, 20 subsets of 80 %%", nn), if (isTRUE(r$ok)) r$s else paste("failed:", r$ok))
  if (exists("cb")) rec(tool, "mean Jaccard per cluster (subsetmean)", paste(sprintf("%.2f", cb$subsetmean), collapse = " "))
  rec(tool, "lines of user code for the interface function", 6)
} else rec("fpc::clusterboot", "installed", FALSE)

write_json(out, file.path(dir, "out.json"), auto_unbox = TRUE)
