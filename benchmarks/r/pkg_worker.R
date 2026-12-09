# Runs the R package `atdc` (ATDC-r) once, for the benchmark scripts.
#
# usage: Rscript pkg_worker.R data.bin n d args.json out_prefix
#   data.bin    float64, column-major, n x d
#   args.json   arguments of atdc() (vertices are 1-based)
#   out_prefix  <out_prefix>.json (times, memory, summary values) and, when the
#               arguments contain "save": true, <out_prefix>_labels.bin (int32),
#               <out_prefix>_density.bin, <out_prefix>_vertices.bin (int32, 1-based)
suppressMessages(library(atdc))
a <- commandArgs(trailingOnly = TRUE)
n <- as.integer(a[2]); d <- as.integer(a[3])
t_read <- proc.time()[["elapsed"]]
x <- matrix(readBin(a[1], "double", n = n * d, size = 8L), nrow = n, ncol = d)
t_read <- proc.time()[["elapsed"]] - t_read
args <- jsonlite::fromJSON(a[4], simplifyVector = TRUE)
save <- isTRUE(args$save); args$save <- NULL
if (!is.null(args$vertices)) args$vertices <- as.integer(args$vertices)
rec <- list(status = "ok", language = "R", version = as.character(utils::packageVersion("atdc")))
t0 <- proc.time()[["elapsed"]]
c0 <- sum(proc.time()[c("user.self", "sys.self")])
fit <- tryCatch(withCallingHandlers(do.call(atdc, c(list(x), args)), warning = function(w) invokeRestart("muffleWarning")),
                atdc_pca_selection_error = function(e) e, error = function(e) e)
rec$wall <- proc.time()[["elapsed"]] - t0
rec$cpu <- sum(proc.time()[c("user.self", "sys.self")]) - c0    # CPU seconds of the fit
if (inherits(fit, "condition")) {
  rec$status <- if (inherits(fit, "atdc_pca_selection_error")) "pca_failed" else "error"
  rec$reason <- substr(conditionMessage(fit), 1, 300)
} else {
  hwm <- grep("VmHWM", readLines("/proc/self/status"), value = TRUE)
  rec <- c(rec, list(
    n_clusters = fit$n_clusters, threshold = fit$threshold, noise_floor = fit$noise_floor,
    intrinsic_dim = fit$intrinsic_dim, dim = fit$dim, n_features = fit$n_features, n_vertices = fit$n_vertices,
    n_neighbors = fit$n_neighbors, n_peaks = fit$tree$n_peaks, seed = fit$seed, timings = fit$timings,
    diagnostics = as.list(fit$diagnostics$code), t_read = t_read,
    rss_peak_mb = as.numeric(gsub("[^0-9]", "", hwm)) / 1024,
    q = if (is.null(fit$pca)) NULL else fit$pca$n_components,
    pca_time = if (is.null(fit$pca)) NULL else fit$pca$elapsed,
    reference_floor = if (is.null(fit$reference)) NULL else fit$reference$floor,
    reference_values = if (is.null(fit$reference)) NULL else fit$reference$values,
    reference_time = if (is.null(fit$reference)) NULL else fit$reference$elapsed,
    prominence = utils::head(fit$tree$prominence, 30), peak_rows = utils::head(fit$peaks$row, 30),
    peak_height = utils::head(fit$tree$height, 30), peak_saddle = utils::head(fit$tree$saddle, 30)))
  if (save) {
    writeBin(as.integer(fit$labels), paste0(a[5], "_labels.bin"), size = 4L)
    writeBin(as.numeric(fit$vertices$density), paste0(a[5], "_density.bin"), size = 8L)
    writeBin(as.integer(fit$vertex_indices), paste0(a[5], "_vertices.bin"), size = 4L)
  }
}
writeLines(jsonlite::toJSON(rec, auto_unbox = TRUE, digits = NA, null = "null"), paste0(a[5], ".json"))
