# 课题 B1 补充分析（2026-12-12；探索性）：共同常模。
#
# 问题：原流程对前、后两半分别拟合常模并分别估计站点参数，偏离信度同时受 FC 测量变异与常模估计变异影响。
# 做法：每次分割，在 site_ok 站点内把 TC 按站点分层随机分为参考组 R 与评估组 E（各约一半）。
#   只用 R 的半长数据（前、后两半合并为一个样本）拟合一个 GAMLSS 常模（与 B12 相同的公式与分布族），
#   用同一模型给 R、E 与全部 ASD 的前、后两半打分。站点参数在 B40_common_norm_reliability.py 中只由 R 估计，两半共用。
#   因此对被评估者（E、ASD）而言，两半使用完全相同、且独立于本人的常模与站点参数。
# 分割种子：42, 7, 123, 2024, 99。
# 输出：derivatives/norms_B1/B40_common/B40_z_split<seed>.csv.gz（split, role, cond, cohort, sub_n, site, feature, z）
# 用法：Rscript scripts/B40_common_norm.R [核数=12] [每个分割最多特征数，0=全部]
suppressPackageStartupMessages({
  .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
  library(gamlss); library(data.table); library(parallel)
})
args <- commandArgs(trailingOnly = TRUE)
ncores <- ifelse(length(args) >= 1, as.integer(args[1]), 12)
maxfeat <- ifelse(length(args) >= 2, as.integer(args[2]), 0)
root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
fdir <- file.path(root, "derivatives/features_B"); outd <- file.path(root, "derivatives/norms_B1/B40_common")
dir.create(outd, recursive = TRUE, showWarnings = FALSE)
SEEDS <- c(42, 7, 123, 2024, 99); MIN_TC <- 10

qc <- fread(tail(sort(Sys.glob(file.path(root, "data/interim/abide_rest_qc_*.csv"))), 1))
cov <- qc[pass_fd20 == TRUE, .(cohort, sub_n, site, dx = dx_group, age, sex = factor(ifelse(sex == 2, "F", "M"), levels = c("F", "M")),
                               meanfd = meanfd_retained_fd20)]
ntc <- cov[dx == 2, .N, by = site]
ok <- ntc[N >= MIN_TC, site]
cov <- cov[site %in% ok]
fam_tab <- fread(file.path(root, "derivatives/norms_B1/B12_families.csv"))[set == "strength"]
fam_of <- setNames(fam_tab$family, fam_tab$feature)
h1 <- merge(cov, fread(file.path(fdir, "B11_strength_half1.csv"), check.names = FALSE), by = c("cohort", "sub_n"))
h2 <- merge(cov, fread(file.path(fdir, "B11_strength_half2.csv"), check.names = FALSE), by = c("cohort", "sub_n"))
keys <- intersect(paste(h1$cohort, h1$sub_n), paste(h2$cohort, h2$sub_n))
h1 <- h1[paste(cohort, sub_n) %in% keys]; h2 <- h2[paste(cohort, sub_n) %in% keys]
feats <- intersect(setdiff(names(h1), names(cov)), names(fam_of))
if (maxfeat > 0) feats <- head(feats, maxfeat)
cat("sites ok:", length(ok), " TC:", h1[dx == 2, .N], " ASD:", h1[dx == 1, .N], " features:", length(feats), "\n")

fit_one <- function(dat, y, fam) {
  dd <- data.frame(y = y, age = dat$age, sex = dat$sex, meanfd = dat$meanfd)
  m <- tryCatch(do.call(gamlss, list(formula = y ~ pb(age) + sex + meanfd, sigma.formula = ~ pb(age) + sex, family = fam, data = dd,
                                     control = gamlss.control(n.cyc = 200, trace = FALSE))), error = function(e) NULL)
  if (!is.null(m)) attr(m, "train") <- dd
  m
}
zscore <- function(m, fam, dat, y) {
  nd <- data.frame(age = dat$age, sex = dat$sex, meanfd = dat$meanfd)
  pa <- predictAll(m, newdata = nd, data = attr(m, "train"), type = "response")
  argl <- list(q = y, mu = pa$mu, sigma = pa$sigma)
  if (!is.null(pa$nu)) argl$nu <- pa$nu
  if (!is.null(pa$tau)) argl$tau <- pa$tau
  qnorm(pmin(pmax(do.call(get(paste0("p", fam)), argl), 1e-7), 1 - 1e-7))
}

cl <- makeCluster(ncores)
clusterEvalQ(cl, { .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths())); suppressPackageStartupMessages({ library(gamlss); library(data.table) }) })
clusterExport(cl, c("fit_one", "zscore", "fam_of", "h1", "h2"))
for (sd in SEEDS) {
  set.seed(sd)
  tcs <- unique(h1[dx == 2, .(cohort, sub_n, site)])
  tcs[, role := sample(rep(c("R", "E"), length.out = .N)), by = site]
  roles <- rbind(tcs[, .(cohort, sub_n, role)], unique(h1[dx == 1, .(cohort, sub_n, role = "ASD")]))
  a1 <- merge(h1, roles, by = c("cohort", "sub_n")); a2 <- merge(h2, roles, by = c("cohort", "sub_n"))
  clusterExport(cl, c("a1", "a2"), envir = environment())
  t0 <- Sys.time()
  res <- rbindlist(parLapply(cl, feats, function(f) {
    fam <- fam_of[[f]]
    ref <- rbind(a1[role == "R"], a2[role == "R"])
    m <- fit_one(ref, ref[[f]], fam)
    if (is.null(m)) return(NULL)
    rbind(data.table(cond = "half1", a1[, .(role, cohort, sub_n, site)], feature = f, z = zscore(m, fam, a1, a1[[f]])),
          data.table(cond = "half2", a2[, .(role, cohort, sub_n, site)], feature = f, z = zscore(m, fam, a2, a2[[f]])))
  }))
  res[, split := sd]
  fwrite(res, file.path(outd, sprintf("B40_z_split%d.csv.gz", sd)))
  cat("split", sd, "R:", tcs[role == "R", .N], "E:", tcs[role == "E", .N], "features:", uniqueN(res$feature),
      "minutes:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
}
stopCluster(cl)
cat("DONE\n")
