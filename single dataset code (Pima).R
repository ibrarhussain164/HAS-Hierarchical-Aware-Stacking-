# =============================================================================
# Pima_GLMM_Illustration.R
# HAS (Hierarchical Aware Stacking) — Worked Illustration on Pima Diabetes
#
# Standalone companion script for:
#   "Hierarchical Aware Stacking (HAS): A GLMM-Based Meta-Learner for
#    Multiple Imputation Ensembles in Clinical Binary Classification"
#
# Produces
# --------
#   Main text (MCAR + MICE-PMM, 30% missing, single split):
#     Pima_GLMM_illustration.pdf               (4-page detail figure)
#     Pima_GLMM_illustration_combined.pdf      (compact 6-panel figure, vector)
#     Pima_GLMM_illustration_combined.png      (compact 6-panel figure, 900 DPI)
#
#   Supplementary (MAR type=LEFT + MICE-PMM, 30% missing, single split):
#     Pima_GLMM_illustration_MAR.pdf
#     Pima_GLMM_illustration_MAR_combined.pdf
#     Pima_GLMM_illustration_MAR_combined.png
#
# NOTE: Both runs use MICE-PMM, matching the imputation method used
# throughout the rest of the HAS benchmark (Methods section). There is
# no MICE-norm branch in this script.
# =============================================================================
suppressPackageStartupMessages({
  library(readr)
  library(mice)
  library(C50); library(naivebayes); library(e1071); library(randomForest)
  library(lme4); library(pROC); library(caret)
  library(dplyr); library(tidyr); library(ggplot2)
  library(gridExtra); library(grid); library(scales)
  library(patchwork)
})
set.seed(2024)
# -----------------------------------------------------------------------------
# 1. SETTINGS
# -----------------------------------------------------------------------------
M_IMP      <- 5
M_IMP_SE   <- 5
MAXIT_MICE <- 20
CV_FOLDS   <- 5
TRAIN_FRAC <- 0.70
CLF_NAMES  <- c("J48", "NB", "PART", "SMO", "RF")
DATA_DIR   <- "~/Desktop/Project 3/after FAll back result of HAS/data"
OUTPUT_DIR <- "results"
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)
cat(sprintf("Data folder   : %s\n", DATA_DIR))
cat(sprintf("Output folder : %s\n", OUTPUT_DIR))
# -----------------------------------------------------------------------------
# 2. DATA LOADING
# -----------------------------------------------------------------------------
to_ds <- function(d) {
  d$y <- factor(d$y, levels = c("neg", "pos"))
  as.data.frame(d)
}
safe_load <- function(filename) {
  tryCatch(
    to_ds(read_csv(file.path(DATA_DIR, filename), show_col_types = FALSE)),
    error = function(e) {
      message("Load fail: ", filename, " - ", e$message)
      NULL
    })
}
# -----------------------------------------------------------------------------
# 3. MISSING DATA INJECTION
# -----------------------------------------------------------------------------
induce_missing <- function(X, rate, mech) {
  if (rate == 0) return(X)
  suppressMessages(suppressWarnings(tryCatch({
    if (toupper(mech) == "MAR") {
      amp <- mice::ampute(X, prop = rate, mech = "MAR",
                          bycases = FALSE, type = "LEFT")
    } else {
      amp <- mice::ampute(X, prop = rate, mech = "MCAR", bycases = FALSE)
    }
    amp$amp
  }, error = function(e) {
    X_miss <- X
    n_miss <- max(1L, floor(rate * nrow(X_miss)))
    for (j in names(X_miss))
      X_miss[[j]][sample(nrow(X_miss), n_miss)] <- NA
    X_miss
  })))
}
# -----------------------------------------------------------------------------
# 4. IMPUTATION FUNCTIONS (MICE-PMM only)
# -----------------------------------------------------------------------------
fix_residual_nas <- function(df) {
  for (nm in names(df)) {
    if (any(is.na(df[[nm]]))) {
      fv <- mean(df[[nm]], na.rm = TRUE)
      if (is.na(fv)) fv <- 0
      df[[nm]][is.na(df[[nm]])] <- fv
    }
  }
  df
}
mice_impute <- function(X_miss, m = M_IMP, y_vec = NULL,
                        seed = 1, maxit = MAXIT_MICE) {
  df <- if (!is.null(y_vec)) data.frame(X_miss, y = y_vec) else X_miss
  meths <- setNames(rep("pmm", ncol(df)), names(df))
  meths["y"] <- ""
  for (nm in names(df))
    if (!any(is.na(df[[nm]]))) meths[nm] <- ""
  suppressMessages(suppressWarnings(
    mids <- mice::mice(df, m = m, method = meths,
                       seed = seed, printFlag = FALSE, maxit = maxit)
  ))
  lapply(seq_len(m), function(i) {
    comp <- mice::complete(mids, i)
    comp <- comp[, setdiff(names(comp), "y"), drop = FALSE]
    fix_residual_nas(comp)
  })
}
# -----------------------------------------------------------------------------
# 5. METRICS, CLASSIFIER, HELPERS
# -----------------------------------------------------------------------------
compute_metrics <- function(probs, labels) {
  probs <- pmin(pmax(as.numeric(probs), 0), 1)
  lb    <- as.integer(labels == "pos")
  auc   <- tryCatch(
    as.numeric(pROC::auc(pROC::roc(lb, probs, quiet = TRUE))),
    error = function(e) NA_real_)
  br    <- mean((probs - lb)^2, na.rm = TRUE)
  c(AUC = auc, Brier = br)
}
fit_clf <- function(clf, X_tr, y_tr, X_te) {
  df_tr <- data.frame(X_tr, y = y_tr)
  df_te <- data.frame(X_te)
  suppressWarnings(tryCatch({
    if (clf == "J48") {
      m <- C5.0(y ~ ., df_tr, rules = FALSE)
      predict(m, df_te, type = "prob")[, "pos"]
    } else if (clf == "NB") {
      m <- naivebayes::naive_bayes(y ~ ., df_tr, laplace = 1)
      predict(m, df_te, type = "prob")[, "pos"]
    } else if (clf == "PART") {
      m <- C5.0(y ~ ., df_tr, rules = TRUE)
      predict(m, df_te, type = "prob")[, "pos"]
    } else if (clf == "SMO") {
      m <- e1071::svm(y ~ ., df_tr, kernel = "linear", probability = TRUE)
      attr(predict(m, df_te, probability = TRUE), "probabilities")[, "pos"]
    } else if (clf == "RF") {
      m <- randomForest(y ~ ., df_tr, ntree = 200)
      predict(m, df_te, type = "prob")[, "pos"]
    } else {
      rep(0.5, nrow(df_te))
    }
  }, error = function(e) rep(0.5, nrow(df_te))))
}
run_mie_avg <- function(clf, imp_tr, y_tr, imp_te) {
  m   <- length(imp_tr)
  mat <- matrix(NA_real_, nrow(imp_te[[1]]), m)
  for (k in seq_len(m))
    mat[, k] <- fit_clf(clf, imp_tr[[k]], y_tr, imp_te[[k]])
  list(probs = rowMeans(mat, na.rm = TRUE), prob_mat = mat)
}
get_oof <- function(clf, imp_tr, y_tr, cv_folds = CV_FOLDS) {
  n <- length(y_tr); m <- length(imp_tr)
  oof <- matrix(NA_real_, n, m)
  folds <- caret::createFolds(y_tr, k = cv_folds,
                              list = TRUE, returnTrain = FALSE)
  for (k in seq_len(m))
    for (fi in folds) {
      tri <- setdiff(seq_len(n), fi)
      oof[fi, k] <- fit_clf(clf,
                            imp_tr[[k]][tri, , drop = FALSE], y_tr[tri],
                            imp_tr[[k]][fi,  , drop = FALSE])
    }
  oof
}
mice_se_l0 <- function(imp_tr, y_tr, imp_te,
                       m_se = M_IMP_SE, oof_folds = CV_FOLDS) {
  m_use   <- min(m_se, length(imp_tr))
  n_tr    <- length(y_tr)
  n_te    <- nrow(imp_te[[1]])
  col_nms <- as.vector(outer(CLF_NAMES, seq_len(m_use),
                             FUN = function(c, k) paste0(c, "_m", k)))
  L0_tr <- matrix(0.5, n_tr, length(col_nms),
                  dimnames = list(NULL, col_nms))
  k_use <- min(oof_folds, n_tr)
  folds <- caret::createFolds(y_tr, k = k_use,
                              list = TRUE, returnTrain = FALSE)
  for (cl in CLF_NAMES)
    for (k in seq_len(m_use)) {
      nm <- paste0(cl, "_m", k)
      for (fi in folds) {
        tri <- setdiff(seq_len(n_tr), fi)
        L0_tr[fi, nm] <- tryCatch(
          fit_clf(cl, imp_tr[[k]][tri, , drop = FALSE], y_tr[tri],
                  imp_tr[[k]][fi, , drop = FALSE]),
          error = function(e) rep(0.5, length(fi)))
      }
    }
  L0_te <- matrix(0.5, n_te, length(col_nms),
                  dimnames = list(NULL, col_nms))
  for (cl in CLF_NAMES)
    for (k in seq_len(m_use)) {
      nm <- paste0(cl, "_m", k)
      L0_te[, nm] <- tryCatch(
        fit_clf(cl, imp_tr[[k]], y_tr, imp_te[[k]]),
        error = function(e) rep(0.5, n_te))
    }
  L0_tr[is.na(L0_tr)] <- 0.5
  L0_te[is.na(L0_te)] <- 0.5
  list(L0_tr = L0_tr, L0_te = L0_te)
}
run_mice_se <- function(L0_tr, L0_te, y_tr, meta_clf) {
  tryCatch(
    fit_clf(meta_clf, as.data.frame(L0_tr), y_tr, as.data.frame(L0_te)),
    error = function(e) rowMeans(L0_te, na.rm = TRUE))
}
# -----------------------------------------------------------------------------
# 6. THEME AND COLORS
# -----------------------------------------------------------------------------
PAL_POS      <- "#2166AC"
PAL_NEG      <- "#D6604D"
PAL_NEUTRAL  <- "#878787"
PAL_REF      <- "#333333"
PAL_MICE     <- "#4393C3"
PAL_HAS      <- "#B2182B"
theme_pub <- function(base = 11)
  theme_classic(base_size = base, base_family = "serif") +
  theme(
    panel.grid.major   = element_line(colour = "grey92", linewidth = 0.30),
    panel.grid.minor   = element_blank(),
    panel.border       = element_rect(colour = "grey30", fill = NA,
                                      linewidth = 0.50),
    axis.line          = element_blank(),
    plot.title         = element_text(face = "bold", size = rel(1.02),
                                      hjust = 0, family = "serif",
                                      margin = ggplot2::margin(b = 3)),
    plot.subtitle      = element_text(size = rel(0.82), colour = "grey18",
                                      hjust = 0, family = "serif",
                                      lineheight = 1.28,
                                      margin = ggplot2::margin(b = 6)),
    plot.caption       = element_text(size = rel(0.73), colour = "grey40",
                                      hjust = 0, face = "italic",
                                      family = "serif", lineheight = 1.28,
                                      margin = ggplot2::margin(t = 6)),
    axis.title.x       = element_text(size = rel(0.92), family = "serif",
                                      margin = ggplot2::margin(t = 5)),
    axis.title.y       = element_text(size = rel(0.92), family = "serif"),
    axis.text          = element_text(size = rel(0.87), colour = "grey10"),
    axis.text.y        = element_text(face = "bold"),
    axis.ticks         = element_line(colour = "grey55", linewidth = 0.35),
    legend.position    = "bottom",
    legend.title       = element_blank(),
    legend.text        = element_text(size = rel(0.82), family = "serif"),
    legend.key.size    = unit(0.44, "cm"),
    legend.spacing.x   = unit(0.32, "cm"),
    plot.margin        = ggplot2::margin(12, 16, 9, 12)
  )
vk_quality_label <- function(v, sigma) {
  if (sigma < 0.001)
    return(rep("near-exchangeable", length(v)))
  ifelse(v >  0.05, "high quality",
         ifelse(v >  0.01, "above average",
                ifelse(v > -0.01, "average",
                       ifelse(v > -0.05, "below average",
                              "low quality"))))
}
# =============================================================================
# 7. FUNCTION: BUILD GLMM ILLUSTRATION (MCAR or MAR, always MICE-PMM)
# =============================================================================
run_glmm_illustration <- function(DS_MISS_RATE, DS_SEED, DS_MECH,
                                  DS_PDF, DS_LABEL, DS_SHORT) {
  
  is_mar <- toupper(DS_MECH) == "MAR"
  
  cat("\n")
  cat("================================================================\n")
  cat(sprintf(" Pima GLMM Illustration (%s)\n", DS_MECH))
  cat(" Comparison : HAS vs. MICE-SE (all 5 meta-classifiers)\n")
  cat(" Dataset    : Pima Diabetes  n=768  p=8\n")
  cat(sprintf(" Setting    : 1 split | %d%% %s | MICE-PMM\n",
              as.integer(DS_MISS_RATE*100), DS_MECH))
  cat("================================================================\n")
  
  M_IMP_S21 <- 5L
  
  # Load data
  cat("Loading Pima Diabetes dataset...\n")
  DS_DATA <- tryCatch(safe_load("Pima.csv"), error = function(e)
    stop(sprintf("Cannot load Pima: %s", conditionMessage(e))))
  DS_PREDS <- setdiff(names(DS_DATA), "y")
  cat(sprintf("  n=%d  p=%d  pos=%d  neg=%d\n",
              nrow(DS_DATA), length(DS_PREDS),
              sum(DS_DATA$y == "pos"), sum(DS_DATA$y == "neg")))
  
  # Split
  set.seed(DS_SEED)
  tr_idx <- caret::createDataPartition(DS_DATA$y, p = TRAIN_FRAC, list = FALSE)[, 1]
  te_idx <- setdiff(seq_len(nrow(DS_DATA)), tr_idx)
  X_tr   <- DS_DATA[tr_idx, DS_PREDS, drop = FALSE]
  y_tr   <- DS_DATA[tr_idx, "y"]
  X_te   <- DS_DATA[te_idx, DS_PREDS, drop = FALSE]
  y_te   <- DS_DATA[te_idx, "y"]
  cat(sprintf("  Train: %d  Test: %d\n", length(y_tr), length(y_te)))
  
  # Induce missingness
  cat(sprintf("Inducing %d%% %s missingness (bycases=FALSE)...\n",
              as.integer(DS_MISS_RATE*100), DS_MECH))
  X_tr_miss <- tryCatch(
    induce_missing(X_tr, DS_MISS_RATE, DS_MECH),
    error = function(e) X_tr)
  cat(sprintf("  Actual missing cells: %.1f%%\n", mean(is.na(X_tr_miss)) * 100))
  
  # Impute (MICE-PMM only)
  cat(sprintf("Running MICE-PMM m=%d (HAS path)...\n", M_IMP_S21))
  imp_tr <- mice_impute(X_tr_miss, M_IMP_S21, y_tr, DS_SEED)
  imp_te <- lapply(seq_len(M_IMP_S21), function(i) X_te)
  
  imp_tr_se <- mice_impute(X_tr_miss, M_IMP_SE, y_tr, DS_SEED + 1L)
  imp_te_se <- lapply(seq_len(M_IMP_SE), function(i) X_te)
  
  # Fit classifiers
  cat("Fitting classifiers (HAS path)...\n")
  oof_list  <- list()
  test_list <- list()
  for (cl in CLF_NAMES) {
    cat(sprintf("  %s ... ", cl))
    res             <- run_mie_avg(cl, imp_tr, y_tr, imp_te)
    test_list[[cl]] <- res$prob_mat
    oof_list[[cl]]  <- tryCatch(
      get_oof(cl, imp_tr, y_tr),
      error = function(e) matrix(0.5, length(y_tr), M_IMP_S21))
    cat("done\n")
  }
  
  # MICE-SE
  cat("Running MICE-SE with ALL 5 meta-classifiers (L0 built once)...\n")
  l0 <- tryCatch(mice_se_l0(imp_tr_se, y_tr, imp_te_se), error = function(e) NULL)
  mice_se_all <- list()
  for (mc in CLF_NAMES) {
    cat(sprintf("  MICE-SE/%-6s ... ", mc))
    probs <- if (!is.null(l0)) {
      tryCatch(run_mice_se(l0$L0_tr, l0$L0_te, y_tr, mc),
               error = function(e) rowMeans(l0$L0_te, na.rm = TRUE))
    } else {
      rowMeans(do.call(cbind, lapply(seq_len(M_IMP_SE), function(k)
        fit_clf(mc, imp_tr_se[[k]], y_tr, X_te))), na.rm = TRUE)
    }
    mt <- compute_metrics(probs, y_te)
    mice_se_all[[mc]] <- list(
      probs = probs,
      auc   = round(mt["AUC"],   4),
      brier = round(mt["Brier"], 4))
    cat(sprintf("AUC=%.4f  Brier=%.4f\n",
                mice_se_all[[mc]]$auc, mice_se_all[[mc]]$brier))
  }
  best_mc <- CLF_NAMES[which.max(
    sapply(CLF_NAMES, function(mc) mice_se_all[[mc]]$auc))]
  cat(sprintf("  Best MICE-SE meta-clf: %s (AUC=%.4f)\n", best_mc, mice_se_all[[best_mc]]$auc))
  
  # GLMM
  cat("Fitting GLMM meta-learner...\n")
  clfs <- CLF_NAMES; m <- M_IMP_S21
  long_tr <- do.call(rbind, lapply(clfs, function(cl)
    do.call(rbind, lapply(seq_len(m), function(k)
      data.frame(p      = oof_list[[cl]][, k],
                 y_bin  = as.integer(y_tr == "pos"),
                 imp_id = factor(k),
                 clf_id = factor(cl, levels = clfs))))))
  # Re-level imp_id explicitly: the per-chunk factor(k) values (each a
  # single-level factor before rbind) can end up with scrambled / dropped
  # levels after two nested rbinds, which silently breaks the tapply()
  # grouping below (v_k_resid[as.character(seq_len(M_IMP_S21))] returning
  # all NA). Rebuilding the factor once, with explicit levels, fixes this.
  long_tr$imp_id <- factor(as.character(long_tr$imp_id),
                           levels = as.character(seq_len(m)))
  long_tr$logit_p <- qlogis(pmin(pmax(long_tr$p, 1e-6), 1 - 1e-6))
  ctrl3 <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 3e5),
                        check.conv.singular = .makeCC("ignore", tol = 1e-3))
  ctrl2 <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5),
                        check.conv.singular = .makeCC("ignore", tol = 1e-3))
  glmm_mod <- NULL; glmm_step <- 0L
  suppressMessages(suppressWarnings(tryCatch({
    glmm_mod <- lme4::glmer(
      y_bin ~ logit_p + (logit_p | clf_id) + (1 | imp_id),
      data = long_tr, family = binomial(), control = ctrl3)
    glmm_step <- 1L
  }, error = function(e) NULL)))
  if (is.null(glmm_mod)) {
    suppressMessages(suppressWarnings(tryCatch({
      glmm_mod <- lme4::glmer(
        y_bin ~ logit_p + (1 | clf_id) + (1 | imp_id),
        data = long_tr, family = binomial(), control = ctrl2)
      glmm_step <- 2L
    }, error = function(e) NULL)))
  }
  if (is.null(glmm_mod)) {
    suppressMessages(suppressWarnings(tryCatch({
      glmm_mod <- glm(y_bin ~ logit_p, data = long_tr, family = binomial())
      glmm_step <- 3L
    }, error = function(e) NULL)))
  }
  cat(sprintf("  GLMM convergence step: %d\n", glmm_step))
  # Predictions
  n_te <- nrow(X_te)
  long_te <- do.call(rbind, lapply(clfs, function(cl)
    do.call(rbind, lapply(seq_len(m), function(k)
      data.frame(p      = test_list[[cl]][, k],
                 imp_id = factor(k),
                 clf_id = factor(cl, levels = clfs),
                 obs_id = seq_len(n_te))))))
  long_te$imp_id <- factor(as.character(long_te$imp_id),
                           levels = as.character(seq_len(m)))
  long_te$logit_p <- qlogis(pmin(pmax(long_te$p, 1e-6), 1 - 1e-6))
  long_te$pred <- tryCatch(
    predict(glmm_mod, long_te, type = "response",
            allow.new.levels = TRUE, re.form = NULL),
    error = function(e)
      plogis(predict(glmm_mod, long_te, type = "link",
                     allow.new.levels = TRUE, re.form = NULL)))
  agg_te <- aggregate(pred ~ obs_id, long_te, mean)
  has_probs <- agg_te[order(agg_te$obs_id), "pred"]
  has_mt <- compute_metrics(has_probs, y_te)
  has_auc <- round(has_mt["AUC"], 4)
  has_br  <- round(has_mt["Brier"], 4)
  cat(sprintf("  HAS  AUC=%.4f  Brier=%.4f\n", has_auc, has_br))
  # GLMM parameters
  fe <- lme4::fixef(glmm_mod)
  B0 <- round(as.numeric(fe["(Intercept)"]), 4)
  B1 <- round(as.numeric(fe["logit_p"]), 4)
  re_all <- lme4::ranef(glmm_mod)
  if ("clf_id" %in% names(re_all)) {
    re_clf <- re_all[["clf_id"]]
    u_c_col <- if ("logit_p" %in% names(re_clf)) "logit_p" else "(Intercept)"
    u_c_raw <- re_clf[[u_c_col]]
    u_c <- setNames(round(u_c_raw, 4), rownames(re_clf))
    for (cl in CLF_NAMES) if (is.na(u_c[cl])) u_c[cl] <- 0
    u_c <- u_c[CLF_NAMES]
  } else {
    u_c <- setNames(rep(0, length(CLF_NAMES)), CLF_NAMES)
    u_c_col <- "(Intercept)"
  }
  sigma_v <- tryCatch({
    vc <- lme4::VarCorr(glmm_mod)
    if ("imp_id" %in% names(vc)) sqrt(as.numeric(vc[["imp_id"]])) else 0
  }, error = function(e) 0)
  sigma_u <- tryCatch({
    vc <- lme4::VarCorr(glmm_mod)
    if ("clf_id" %in% names(vc)) {
      m_vc <- as.matrix(vc[["clf_id"]])
      sqrt(m_vc[u_c_col, u_c_col])
    } else 0
  }, error = function(e) 0)
  # v_k
  fixed_mod <- tryCatch(
    glm(y_bin ~ logit_p + clf_id, data = long_tr, family = binomial()),
    error = function(e) glm(y_bin ~ logit_p, data = long_tr, family = binomial()))
  long_tr$resid_pearson <- residuals(fixed_mod, type = "pearson")
  v_k_resid <- tapply(long_tr$resid_pearson, long_tr$imp_id, mean, na.rm = TRUE)
  v_k_resid <- v_k_resid[as.character(seq_len(M_IMP_S21))]
  v_k_resid <- round(as.numeric(v_k_resid), 4)
  if ("imp_id" %in% names(re_all)) {
    re_imp <- re_all[["imp_id"]]
    v_k_raw <- re_imp[["(Intercept)"]]
    v_k_glmm <- setNames(round(v_k_raw, 4), rownames(re_imp))
    for (k in as.character(seq_len(M_IMP_S21)))
      if (is.na(v_k_glmm[k])) v_k_glmm[k] <- 0
    v_k_glmm <- v_k_glmm[as.character(seq_len(M_IMP_S21))]
  } else {
    v_k_glmm <- setNames(rep(0, M_IMP_S21), as.character(seq_len(M_IMP_S21)))
  }
  glmm_vk_real <- sigma_v >= 0.001
  if (glmm_vk_real) {
    v_k_display <- round(as.numeric(v_k_glmm), 4)
    names(v_k_display) <- as.character(seq_len(M_IMP_S21))
    v_k_metric <- "GLMM random intercept"
  } else {
    v_k_display <- v_k_resid
    v_k_metric <- "Partial residual (mean Pearson residual per imputation)"
  }
  cat(sprintf("\n  === GLMM Parameters (%s) ===\n", DS_LABEL))
  cat(sprintf("  B0=%+.4f  B1=%.4f  sigma_u=%.4f  sigma_v=%.6f\n",
              B0, B1, sigma_u, sigma_v))
  cat("  u_c:\n")
  for (cl in CLF_NAMES)
    cat(sprintf("    %-6s  u_c=%+.4f  eff_slope=%.4f\n",
                cl, u_c[cl], B1 + u_c[cl]))
  cat(sprintf("  v_k (%s):\n", v_k_metric))
  for (k in seq_len(M_IMP_S21))
    cat(sprintf("    Imp %2d  v_k=%+.4f\n", k, v_k_display[as.character(k)]))
  # Patient
  pat_idx <- 1L
  pat_true_label <- as.character(y_te[pat_idx])
  cat(sprintf("\n  Illustrative patient: test obs #%d  true_label=%s\n",
              pat_idx, pat_true_label))
  N_HEAT <- 5L
  prob_mat_pat <- matrix(NA_real_, length(CLF_NAMES), N_HEAT,
                         dimnames = list(CLF_NAMES,
                                         paste0("Imp. ", seq_len(N_HEAT))))
  for (ci in seq_along(CLF_NAMES))
    for (k in seq_len(N_HEAT))
      prob_mat_pat[ci, k] <- round(test_list[[CLF_NAMES[ci]]][pat_idx, k], 3)
  cat("  Prediction matrix (5 imputations):\n")
  print(prob_mat_pat)
  # --- FIGURES ---
  # Panel A: Heatmap
  cat("\nBuilding Page 1 (prediction heatmap)...\n")
  eff_w_p2 <- round(B1 + u_c[CLF_NAMES], 4)
  heat_long <- data.frame(
    Classifier = rep(CLF_NAMES, times = N_HEAT),
    Imputation = rep(paste0("Imp. ", seq_len(N_HEAT)), each = length(CLF_NAMES)),
    Prob       = as.vector(prob_mat_pat),
    stringsAsFactors = FALSE)
  heat_long$Classifier <- factor(heat_long$Classifier, levels = rev(CLF_NAMES))
  heat_long$Imputation <- factor(heat_long$Imputation,
                                 levels = paste0("Imp. ", seq_len(N_HEAT)))
  annot_p2 <- data.frame(
    Classifier = factor(CLF_NAMES, levels = rev(CLF_NAMES)),
    lab = sprintf("  eff. slope = %.4f  (adj. = %+.4f)",
                  eff_w_p2[CLF_NAMES], as.numeric(u_c[CLF_NAMES])))
  # Figure numbering / mechanism label now keyed off DS_MECH directly
  # (previously off use_norm, which no longer exists since both runs use
  # MICE-PMM).
  page_title_prefix   <- if (is_mar) "Figure S1" else "Figure 1"
  page_subtitle_extra <- if (is_mar) "MAR (type=LEFT)" else "MCAR"
  page2 <- ggplot(heat_long,
                  aes(x = Imputation, y = Classifier, fill = Prob)) +
    geom_tile(colour = "white", linewidth = 1.2) +
    geom_text(aes(label = sprintf("%.3f", Prob)),
              size = 4.2, fontface = "bold", family = "serif") +
    geom_text(data = annot_p2,
              aes(y = Classifier, label = lab),
              x = N_HEAT + 0.65, hjust = 0, size = 3.2,
              colour = "grey15", family = "serif",
              inherit.aes = FALSE) +
    scale_fill_gradient2(
      low      = "#D6604D",
      mid      = "#FFFFBF",
      high     = "#2166AC",
      midpoint = 0.5,
      limits   = c(0, 1),
      name     = "P(positive class)") +
    scale_x_discrete(expand = expansion(add = c(0.5, 3.2))) +
    labs(
      title    = sprintf("%s.  Per-patient prediction matrix: 5 classifiers x 5 imputations",
                         page_title_prefix),
      subtitle = sprintf(paste0(
        "Test observation #%d  |  True label: %s  |  %s  |  %d%% %s\n",
        "B0 = %+.4f,  B1 = %.4f (population slope),  GLMM convergence step = %d\n",
        "Right margin: HAS effective classifier weight (B1 + u_c) and individual weight adjustment u_c."),
        pat_idx, toupper(pat_true_label), DS_SHORT, as.integer(DS_MISS_RATE*100),
        page_subtitle_extra, B0, B1, glmm_step),
      x = NULL, y = NULL) +
    theme_pub(base = 11) +
    theme(
      legend.position = "right",
      axis.text.y     = element_text(face = "bold", size = 11),
      panel.grid      = element_blank(),
      plot.margin     = ggplot2::margin(12, 130, 12, 12))
  # =========================================================================
  # Panel B: Classifier Weight Adjustments - BOTTOM-RIGHT placement
  # =========================================================================
  cat("Building Page 2 (classifier random slopes u_c)...\n")
  uc_df <- data.frame(
    Classifier = factor(CLF_NAMES,
                        levels = CLF_NAMES[order(B1 + u_c[CLF_NAMES])]),
    u_c        = as.numeric(u_c[CLF_NAMES]),
    eff_w      = as.numeric(B1 + u_c[CLF_NAMES]),
    stringsAsFactors = FALSE)
  uc_df$Effect <- factor(
    ifelse(uc_df$u_c >  0.001, "Upweighted (positive adjustment)",
           ifelse(uc_df$u_c < -0.001, "Downweighted (negative adjustment)",
                  "Negligible adjustment")),
    levels = c("Upweighted (positive adjustment)",
               "Negligible adjustment",
               "Downweighted (negative adjustment)"))
  x_lo_3 <- min(uc_df$eff_w) - 0.38
  x_hi_3 <- max(uc_df$eff_w) + 0.64
  page3 <- ggplot(uc_df, aes(x = eff_w, y = Classifier)) +
    annotate("rect",
             xmin = B1 - 0.005, xmax = B1 + 0.005,
             ymin = 0.38, ymax = length(CLF_NAMES) + 0.62,
             fill = PAL_MICE, alpha = 0.12, colour = NA) +
    geom_segment(aes(x = B1, xend = eff_w,
                     y = Classifier, yend = Classifier,
                     colour = Effect),
                 linewidth = 10.0, lineend = "butt", alpha = 0.85) +
    geom_vline(xintercept = B1, linetype = "longdash",
               colour = PAL_REF, linewidth = 0.85) +
    geom_point(aes(colour = Effect), shape = 21, size = 2.6,
               fill = "white", stroke = 1.35) +
    geom_text(aes(x = eff_w + ifelse(u_c >= 0, 0.055, -0.055),
                  label = sprintf("Weight = %.4f   (adj. = %+.4f)",
                                  eff_w, u_c)),
              hjust = ifelse(uc_df$u_c >= 0, 0, 1),
              size = 3.45, family = "serif", colour = "grey8") +
    annotate("label",
             x = x_hi_3 - 0.08,
             y = 0.6,
             label = sprintf(
               "MICE-SE reference:\nβ₁ = %.4f (uniform)",
               B1
             ),
             parse = FALSE,
             fill = "white", colour = "grey35", label.size = 0.28,
             size = 2.75, hjust = 1, vjust = 0,
             family = "serif", fontface = "italic") +
    annotate("label",
             x = x_hi_3 - 0.08,
             y = length(CLF_NAMES) + 0.2,
             label = paste0(
               "hat(sigma)[u]==", round(sigma_u, 4),
               "~~~hat(sigma)[u]^2==", round(sigma_u^2, 4)
             ),
             parse = TRUE,
             fill = "white", colour = "grey38", label.size = 0.28,
             size = 2.60, hjust = 1, vjust = 1,
             family = "serif", fontface = "bold.italic") +
    scale_colour_manual(
      values = c("Upweighted (positive adjustment)"   = PAL_POS,
                 "Negligible adjustment"              = PAL_NEUTRAL,
                 "Downweighted (negative adjustment)" = PAL_NEG),
      drop   = FALSE) +
    scale_x_continuous(limits = c(x_lo_3, x_hi_3),
                       breaks = scales::pretty_breaks(n = 5)) +
    coord_cartesian(clip = "off") +
    labs(
      title    = "Classifier Weight Adjustments: GLMM Random Slopes (u_c)",
      subtitle = sprintf(paste0(
        "GLMM: logit P(y=1) = β₀ + (β₁ + u_c) × logit(p_c) + v_k\n",
        "β₀ = %+.4f,  β₁ = %.4f (population slope),  σᵤ = %.4f  |  GLMM convergence step = %d\n",
        "Each bar extends from MICE-SE uniform weight (β₁, dashed) to HAS effective weight (β₁ + u_c)."
      ), B0, B1, sigma_u, glmm_step),
      x = expression(paste("Effective classifier weight  ", hat(beta)[1] + hat(u)[c])),
      y = NULL) +
    theme_pub() +
    theme(panel.grid.major.y = element_blank()) +
    guides(colour = guide_legend(
      override.aes = list(linewidth = 5.5, alpha = 1), nrow = 1))
  # =========================================================================
  # Panel C: Imputation Quality Adjustments - BOTTOM-RIGHT placement
  # =========================================================================
  cat("Building Page 3 (imputation random intercepts v_k)...\n")
  vk_vec <- as.numeric(v_k_display)
  vk_labels <- vk_quality_label(vk_vec, sigma_v)
  vk_rng <- max(abs(vk_vec))
  vk_df <- data.frame(
    Imputation = factor(paste0("Imp. ", seq_len(M_IMP_S21)),
                        levels = rev(paste0("Imp. ", seq_len(M_IMP_S21)))),
    v_k        = vk_vec,
    Quality    = vk_labels,
    stringsAsFactors = FALSE)
  vk_df$Effect <- factor(
    ifelse(vk_df$v_k >  0.001, "Higher quality imputation",
           ifelse(vk_df$v_k < -0.001, "Lower quality imputation",
                  "Negligible quality difference")),
    levels = c("Higher quality imputation",
               "Negligible quality difference",
               "Lower quality imputation"))
  x_lo_4 <- min(vk_vec) - max(vk_rng * 2.5, 0.030) - 0.14
  x_hi_4 <- max(vk_vec) + max(vk_rng * 2.5, 0.030) + 0.20
  vk_annot_label_p4 <- if (glmm_vk_real) {
    paste0("hat(sigma)[v]==", round(sigma_v, 4), "~~(GLMM~fitted)")
  } else {
    "hat(sigma)[v]^2==0~~(boundary~estimate)"
  }
  p4_subtitle <- if (glmm_vk_real) {
    sprintf(paste0(
      "Source: GLMM fitted random intercept  (sigma_v = %.4f;  v_k ~ N(0, sigma_v^2)).\n",
      paste0("%s  |  ", as.integer(DS_MISS_RATE*100), "%% %s  |  m = %d imputations.\n"),
      "Positive v_k: imputation internally consistent (upweighted).  ",
      "Negative v_k: noisier imputation (downweighted)."),
      sigma_v, DS_LABEL, page_subtitle_extra, M_IMP_S21)
  } else {
    sprintf(paste0(
      "Source: partial residual estimator (Laird & Ware, 1982) — ",
      "sigma_v = %.6f (boundary estimate).\n",
      "Under %s, MICE-PMM imputations are near-exchangeable.  ",
      "v_k = mean Pearson residual per imputation after absorbing classifier fixed effects.\n",
      paste0("%s  |  ", as.integer(DS_MISS_RATE*100), "%% %s  |  m = %d imputations.")),
      sigma_v, page_subtitle_extra, DS_LABEL, page_subtitle_extra, M_IMP_S21)
  }
  page4 <- ggplot(vk_df, aes(x = v_k, y = Imputation)) +
    geom_vline(xintercept = 0, linetype = "longdash",
               colour = PAL_REF, linewidth = 0.85) +
    geom_col(aes(fill = Effect), width = 0.55, alpha = 0.85) +
    geom_point(aes(colour = Effect), shape = 21, size = 2.5,
               fill = "white", stroke = 1.30) +
    geom_text(aes(
      x     = ifelse(abs(v_k) < 0.001, 0.007,
                     v_k + ifelse(v_k >= 0, 0.016, -0.016)),
      label = sprintf("Quality adj. = %+.4f  (%s)", v_k, Quality)),
      hjust = ifelse(vk_df$v_k >= 0 | abs(vk_df$v_k) < 0.001, 0, 1),
      size = 3.45, family = "serif", colour = "grey8") +
    annotate("text",
             x = x_hi_4 - 0.02,
             y = 0.6,
             label = "MICE-SE reference:\nequal imputation weights",
             size = 2.80, colour = PAL_MICE,
             hjust = 1, vjust = 0,
             fontface = "italic", family = "serif") +
    annotate("label",
             x = x_hi_4 - 0.02,
             y = M_IMP_S21 + 0.2,
             label = vk_annot_label_p4,
             parse = TRUE,
             fill = "white", colour = "grey38", label.size = 0.28,
             size = 2.60, hjust = 1, vjust = 1,
             family = "serif", fontface = "bold.italic") +
    scale_fill_manual(
      values = c("Higher quality imputation"    = PAL_POS,
                 "Negligible quality difference"= PAL_NEUTRAL,
                 "Lower quality imputation"     = PAL_NEG),
      drop   = FALSE) +
    scale_colour_manual(
      values = c("Higher quality imputation"    = PAL_POS,
                 "Negligible quality difference"= PAL_NEUTRAL,
                 "Lower quality imputation"     = PAL_NEG),
      drop   = FALSE) +
    scale_x_continuous(limits = c(x_lo_4, x_hi_4),
                       breaks = scales::pretty_breaks(n = 5)) +
    labs(
      title    = "Imputation Quality Adjustments: GLMM Random Intercepts (v_k)",
      subtitle = p4_subtitle,
      x = expression(paste("Imputation quality adjustment  ", hat(v)[k])),
      y = NULL) +
    theme_pub() +
    theme(panel.grid.major.y = element_blank()) +
    guides(fill   = guide_legend(override.aes = list(size = 4.5), nrow = 1),
           colour = "none") +
    coord_cartesian(ylim = c(0.4, M_IMP_S21 + 0.72), clip = "off")
  # =========================================================================
  # Panel D/E/F: HAS vs MICE-SE
  # =========================================================================
  cat("Building Page 4 (HAS vs. MICE-SE all meta-classifiers)...\n")
  mse_auc_vec <- sapply(CLF_NAMES, function(mc) mice_se_all[[mc]]$auc)
  mse_brier_vec <- sapply(CLF_NAMES, function(mc) mice_se_all[[mc]]$brier)
  delta_auc_vec <- has_auc - mse_auc_vec
  auc_rows <- rbind(
    do.call(rbind, lapply(CLF_NAMES, function(mc)
      data.frame(Method = paste0("MICE_SE/", mc),
                 AUC    = mice_se_all[[mc]]$auc,
                 Group  = "MICE-SE",
                 stringsAsFactors = FALSE))),
    data.frame(Method = "HAS",
               AUC    = has_auc,
               Group  = "HAS (proposed)",
               stringsAsFactors = FALSE))
  auc_rows$Method <- factor(auc_rows$Method, levels = unique(auc_rows$Method))
  auc_rows$Group  <- factor(auc_rows$Group,
                            levels = c("MICE-SE", "HAS (proposed)"))
  bar_pal <- c("MICE-SE"        = PAL_MICE,
               "HAS (proposed)" = PAL_HAS)
  y_lo_a <- min(auc_rows$AUC) - 0.03
  y_hi_a <- max(auc_rows$AUC) + 0.10
  panelA <- ggplot(auc_rows, aes(x = Method, y = AUC, fill = Group)) +
    geom_col(width = 0.68, colour = "white", linewidth = 0.28) +
    geom_text(aes(label = sprintf("%.4f", AUC)),
              vjust = -0.35, size = 3.0, fontface = "bold",
              family = "serif") +
    geom_hline(yintercept = has_auc, linetype = "solid",
               colour = PAL_HAS, linewidth = 1.0) +
    annotate("text",
             x = 0.65, y = has_auc + 0.008,
             label = sprintf("HAS = %.4f", has_auc),
             colour = PAL_HAS, size = 3.0,
             hjust = 0, fontface = "bold", family = "serif") +
    scale_fill_manual(values = bar_pal) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.02))) +
    coord_cartesian(ylim = c(y_lo_a, y_hi_a)) +
    labs(
      title    = "(a)  AUC: MICE-SE (all 5 meta-classifiers) vs. HAS",
      subtitle = sprintf("%s  |  %d%% %s  |  Single split",
                         DS_LABEL, as.integer(DS_MISS_RATE*100), page_subtitle_extra),
      x = NULL, y = "AUC") +
    theme_pub(base = 9.5) +
    theme(axis.text.x     = element_text(angle = 35, hjust = 1,
                                         size = 9.0, face = "bold"),
          legend.position = "bottom",
          plot.title      = element_text(size = 10.0, face = "bold")) +
    guides(fill = guide_legend(nrow = 1))
  # =========================================================================
  # Panel E: Delta-AUC - BOTTOM-RIGHT placement
  # =========================================================================
  delta_df <- data.frame(
    MetaCLF   = factor(paste0("MICE_SE/", CLF_NAMES),
                       levels = paste0("MICE_SE/",
                                       CLF_NAMES[order(delta_auc_vec)])),
    Delta_AUC = delta_auc_vec,
    Direction = factor(
      ifelse(delta_auc_vec >= 0, "HAS superior", "MICE-SE superior"),
      levels = c("HAS superior", "MICE-SE superior")),
    stringsAsFactors = FALSE)
  xb_lo <- min(delta_df$Delta_AUC) - 0.012
  xb_hi <- max(delta_df$Delta_AUC) + 0.048
  panelB <- ggplot(delta_df, aes(x = Delta_AUC, y = MetaCLF)) +
    geom_vline(xintercept = 0, linetype = "longdash",
               colour = PAL_REF, linewidth = 0.85) +
    geom_col(aes(fill = Direction), width = 0.55, alpha = 0.87) +
    geom_point(aes(colour = Direction), shape = 21, size = 2.5,
               fill = "white", stroke = 1.3) +
    geom_text(aes(
      x     = Delta_AUC + ifelse(Delta_AUC >= 0, 0.0018, -0.0018),
      label = sprintf("%+.4f", Delta_AUC)),
      hjust = ifelse(delta_df$Delta_AUC >= 0, 0, 1),
      size = 3.55, fontface = "bold", family = "serif") +
    scale_fill_manual(
      values = c("HAS superior"    = PAL_HAS,
                 "MICE-SE superior" = PAL_MICE)) +
    scale_colour_manual(
      values = c("HAS superior"    = PAL_HAS,
                 "MICE-SE superior" = PAL_MICE)) +
    scale_x_continuous(breaks = scales::pretty_breaks(n = 5)) +
    coord_cartesian(xlim = c(xb_lo, xb_hi), clip = "off") +
    labs(
      title    = "(b)  Delta-AUC: HAS minus MICE-SE per meta-classifier",
      subtitle = paste0(
        "Positive Delta: HAS outperforms that MICE-SE variant.  ",
        "Negative Delta: MICE-SE variant outperforms HAS."),
      x = "Delta-AUC  (HAS minus MICE-SE)",
      y = NULL) +
    theme_pub(base = 9.5) +
    theme(panel.grid.major.y = element_blank(),
          axis.text.y        = element_text(face = "bold", size = 10),
          plot.title         = element_text(size = 10.0, face = "bold")) +
    guides(fill   = guide_legend(override.aes = list(size = 4.5), nrow = 1),
           colour = "none")
  # Panel C (summary table)
  tbl_data <- data.frame(
    Method      = c(paste0("MICE_SE/", CLF_NAMES), "HAS (proposed)"),
    AUC         = c(mse_auc_vec,   has_auc),
    Brier       = c(mse_brier_vec, has_br),
    Delta_AUC   = c(sprintf("%+.4f", -delta_auc_vec), "reference"),
    Clf_weight  = c(rep("No (uniform)", 5), "Yes  (slope adj.)"),
    Imp_quality = c(rep("No (uniform)", 5), "Yes  (imp. adj.)"),
    stringsAsFactors = FALSE)
  is_has      <- tbl_data$Method == "HAS (proposed)"
  is_best_mse <- tbl_data$Method == paste0("MICE_SE/", best_mc)
  tbl_grob <- gridExtra::tableGrob(
    tbl_data, rows = NULL,
    theme = gridExtra::ttheme_minimal(
      base_size = 8,
      core = list(
        fg_params = list(
          fontfamily = "serif", fontsize = 8.0,
          fontface   = ifelse(is_has, "bold", "plain")),
        bg_params = list(
          fill = ifelse(is_has,      "#FFEBEE",
                        ifelse(is_best_mse, "#EFF3FF", "white")),
          col  = "grey78")),
      colhead = list(
        fg_params = list(fontfamily = "serif", fontsize = 8.4,
                         fontface   = "bold"),
        bg_params = list(fill = "#ECEFF1", col = "grey68"))))
  panelC_plot <- ggplot() +
    annotation_custom(tbl_grob,
                      xmin = -Inf, xmax = Inf,
                      ymin = -Inf, ymax = Inf) +
    labs(title = sprintf(
      "(c)  Summary  (red = HAS;  blue = best MICE_SE/%s;  delta_AUC = MICE_SE minus HAS)",
      best_mc)) +
    theme_void(base_size = 9) +
    theme(plot.title = element_text(face = "bold", size = 8.8,
                                    family = "serif",
                                    margin = ggplot2::margin(b = 3),
                                    hjust = 0))
  fig4_title_prefix <- if (is_mar) "Figure S4" else "Figure 4"
  page5_title <- sprintf(paste0(
    "%s.  HAS versus MICE-SE (all 5 meta-classifiers)\n",
    "%s  |  %d%% %s  |  Single split  |  ",
    "B0 = %+.4f,  B1 = %.4f,  sigma_u = %.4f,  sigma_v = %.6f  |  GLMM step = %d"),
    fig4_title_prefix, DS_LABEL, as.integer(DS_MISS_RATE*100),
    page_subtitle_extra, B0, B1, sigma_u, sigma_v, glmm_step)
  page5_footer <- sprintf(paste0(
    "HAS: AUC = %.4f, Brier = %.4f.   ",
    "Best MICE_SE (%s): AUC = %.4f, Brier = %.4f.   ",
    "HAS vs. best MICE-SE: delta-AUC = %+.4f.   ",
    "HAS advantages: (i) no meta-classifier selection required; ",
    "(ii) per-classifier slope u_c (sigma_u = %.4f); ",
    "(iii) per-imputation intercept v_k (sigma_v = %.6f), ",
    "all estimated jointly in a single GLMM."),
    has_auc, has_br,
    best_mc, mice_se_all[[best_mc]]$auc, mice_se_all[[best_mc]]$brier,
    has_auc - mice_se_all[[best_mc]]$auc,
    sigma_u, sigma_v)
  page5 <- gridExtra::arrangeGrob(
    panelA, panelB, panelC_plot,
    layout_matrix = rbind(c(1, 2), c(3, 3)),
    heights = c(2.2, 1.55),
    top    = grid::textGrob(
      page5_title,
      gp = grid::gpar(fontfamily = "serif", fontface = "bold",
                      fontsize = 10.5, lineheight = 1.25)),
    bottom = grid::textGrob(
      page5_footer,
      gp = grid::gpar(fontfamily = "serif", fontface = "italic",
                      fontsize = 7.2, col = "grey38", lineheight = 1.28)))
  # Save 4-page PDF
  cat(sprintf("\nSaving 4-page PDF: %s\n", DS_PDF))
  cairo_pdf(DS_PDF, width = 16, height = 9, onefile = TRUE)
  print(page2)
  print(page3)
  print(page4)
  grid::grid.newpage(); grid::grid.draw(page5)
  dev.off()
  cat(sprintf("Saved: %s  (4 pages)\n", DS_PDF))
  # =========================================================================
  # Combined 6-panel figure with BOTTOM-RIGHT placement for all panels
  # =========================================================================
  cat("\nBuilding compact 6-panel combined figure...\n")
  tag_style <- theme(
    plot.tag          = element_text(size = 14, face = "bold",
                                     family = "serif", colour = "black"),
    plot.tag.position = "topleft")
  cp_border <- theme(
    panel.border     = element_rect(colour = "black", fill = NA,
                                    linewidth = 1.20),
    panel.background = element_rect(fill = "white", colour = NA))
  cp_border_light <- theme(
    panel.border     = element_rect(colour = "black", fill = NA,
                                    linewidth = 0.55),
    panel.background = element_rect(fill = "white", colour = NA))
  cp_base <- list(
    theme_pub(base = 9.5),
    theme(plot.subtitle  = element_blank(),
          plot.caption   = element_blank(),
          plot.title     = element_text(size = 9.6, face = "bold",
                                        family = "serif",
                                        margin = ggplot2::margin(b = 2)),
          legend.text    = element_text(size = 7.4),
          legend.key.size= unit(0.30, "cm"),
          legend.spacing.x = unit(0.18, "cm"),
          plot.margin    = ggplot2::margin(5, 5, 3, 5)))
  ann_A <- data.frame(
    Classifier = factor(CLF_NAMES, levels = rev(CLF_NAMES)),
    lab = sprintf("  adj. = %+.4f", as.numeric(u_c[CLF_NAMES])))
  cpA <- ggplot(heat_long, aes(x = Imputation, y = Classifier, fill = Prob)) +
    geom_tile(colour = "white", linewidth = 0.95) +
    geom_text(aes(label = sprintf("%.3f", Prob)),
              size = 3.5, fontface = "bold", family = "serif") +
    geom_text(data = ann_A,
              aes(y = Classifier, label = lab),
              x = N_HEAT + 0.52, hjust = 0, size = 2.90,
              colour = "grey12", family = "serif", inherit.aes = FALSE) +
    scale_fill_gradient2(low = "#D6604D", mid = "#FFFFBF", high = "#2166AC",
                         midpoint = 0.5, limits = c(0, 1),
                         name = "P(positive)") +
    scale_x_discrete(expand = expansion(add = c(0.5, 1.75))) +
    guides(fill = guide_colorbar(barheight = unit(0.30, "cm"),
                                 barwidth  = unit(2.4, "cm"),
                                 title.position = "left",
                                 title.vjust = 0.85)) +
    labs(tag      = "(A)",
         title    = sprintf("Predicted probability matrix — test obs. #%d (true label: %s)",
                            pat_idx, toupper(pat_true_label)),
         x = NULL, y = NULL) +
    cp_base + tag_style +
    theme(legend.position = "bottom",
          legend.box.spacing = unit(0.05, "cm"),
          axis.text.y     = element_text(face = "bold", size = 9.5),
          panel.grid      = element_blank(),
          plot.margin     = ggplot2::margin(5, 5, 3, 5)) +
    cp_border
  # =========================================================================
  # Panel B: Classifier Weight Adjustments - BOTTOM-RIGHT
  # =========================================================================
  x_lo_B <- min(uc_df$eff_w) - 0.65
  x_hi_B <- max(uc_df$eff_w) + 0.50
  cpB <- ggplot(uc_df, aes(x = eff_w, y = Classifier)) +
    annotate("rect",
             xmin = B1 - 0.005, xmax = B1 + 0.005,
             ymin = 0.38, ymax = length(CLF_NAMES) + 0.62,
             fill = PAL_MICE, alpha = 0.12, colour = NA) +
    geom_segment(aes(x = B1, xend = eff_w,
                     y = Classifier, yend = Classifier,
                     colour = Effect),
                 linewidth = 9.0, lineend = "butt", alpha = 0.85) +
    geom_vline(xintercept = B1, linetype = "longdash",
               colour = PAL_REF, linewidth = 0.80) +
    geom_point(aes(colour = Effect), shape = 21, size = 2.3,
               fill = "white", stroke = 1.20) +
    geom_text(aes(x = eff_w + ifelse(u_c >= 0, 0.040, -0.040),
                  label = sprintf("%.4f  (adj. = %+.4f)", eff_w, u_c)),
              hjust = ifelse(uc_df$u_c >= 0, 0, 1),
              size = 3.05, family = "serif", colour = "grey8") +
    annotate("label",
             x = Inf, y = -Inf,
             label = paste0(
               "atop('MICE-SE reference:  '*beta[1]==", B1,
               ", hat(sigma)[u]==", round(sigma_u, 4),
               "~~~hat(sigma)[u]^2==", round(sigma_u^2, 4), ")"
             ),
             parse = TRUE,
             fill = "white", colour = "grey35", label.size = 0.28,
             size = 2.65, hjust = 1.02, vjust = -0.10,
             family = "serif", fontface = "bold") +
    scale_colour_manual(
      values = c("Upweighted (positive adjustment)"   = PAL_POS,
                 "Negligible adjustment"              = PAL_NEUTRAL,
                 "Downweighted (negative adjustment)" = PAL_NEG),
      drop = FALSE) +
    scale_x_continuous(limits = c(x_lo_B, x_hi_B),
                       breaks = scales::pretty_breaks(n = 4)) +
    coord_cartesian(clip = "off") +
    labs(tag   = "(B)",
         title = "Classifier slope adjustments — HAS vs. MICE-SE",
         x = expression(paste("Effective classifier weight  ", hat(beta)[1] + hat(u)[c])),
         y = NULL) +
    cp_base + tag_style +
    theme(panel.grid.major.y = element_blank(),
          plot.margin        = ggplot2::margin(5, 5, 3, 5)) +
    guides(colour = guide_legend(
      override.aes = list(linewidth = 4.5, alpha = 1), nrow = 1)) +
    cp_border_light
  cpB
  # =========================================================================
  # Panel C: Imputation Quality Adjustments - BOTTOM-RIGHT
  # =========================================================================
  vk_annot_label_cpc <- if (glmm_vk_real) {
    paste0("hat(sigma)[v]==", round(sigma_v, 4), "~~(GLMM~fitted)")
  } else {
    "hat(sigma)[v]^2==0~~(boundary~estimate)"
  }
  cpC <- ggplot(vk_df, aes(x = v_k, y = Imputation)) +
    geom_vline(xintercept = 0, linetype = "longdash",
               colour = PAL_REF, linewidth = 0.80) +
    geom_col(aes(fill = Effect), width = 0.52, alpha = 0.85) +
    geom_point(aes(colour = Effect), shape = 21, size = 2.2,
               fill = "white", stroke = 1.15) +
    geom_text(aes(
      x = ifelse(abs(v_k) < 0.001, 0.006,
                 v_k + ifelse(v_k >= 0, 0.014, -0.014)),
      label = sprintf("%+.4f", v_k)),
      hjust = ifelse(vk_df$v_k >= 0 | abs(vk_df$v_k) < 0.001, 0, 1),
      size = 3.05, family = "serif", colour = "grey8") +
    scale_fill_manual(
      values = c("Higher quality imputation"    = PAL_POS,
                 "Negligible quality difference"= PAL_NEUTRAL,
                 "Lower quality imputation"     = PAL_NEG),
      drop = FALSE) +
    scale_colour_manual(
      values = c("Higher quality imputation"    = PAL_POS,
                 "Negligible quality difference"= PAL_NEUTRAL,
                 "Lower quality imputation"     = PAL_NEG),
      drop = FALSE) +
    scale_x_continuous(limits = c(x_lo_4, x_hi_4),
                       breaks = scales::pretty_breaks(n = 4)) +
    coord_cartesian(clip = "off") +
    annotate("label",
             x = Inf, y = -Inf,
             label = paste0(
               "atop('MICE-SE reference:  equal imputation weights',",
               vk_annot_label_cpc, ")"
             ),
             parse = TRUE,
             fill = "white", colour = "grey35", label.size = 0.28,
             size = 2.60, hjust = 1.02, vjust = -0.10,
             family = "serif", fontface = "bold") +
    labs(tag   = "(C)",
         title = "Imputation quality adjustments — HAS vs. MICE-SE",
         x = expression(paste("Imputation quality adjustment  ", hat(v)[k])),
         y = NULL) +
    cp_base + tag_style +
    theme(panel.grid.major.y = element_blank()) +
    guides(fill   = guide_legend(override.aes = list(size = 3.8), nrow = 1),
           colour = "none") +
    cp_border_light
  # Panel D
  cpD <- panelA +
    labs(tag      = "(D)",
         title    = "AUC — MICE-SE variants vs. HAS (proposed)",
         subtitle = NULL, caption = NULL) +
    tag_style +
    theme(plot.title    = element_text(size = 9.6, face = "bold",
                                       family = "serif",
                                       margin = ggplot2::margin(b = 2)),
          plot.subtitle = element_blank(),
          plot.caption  = element_blank(),
          legend.text   = element_text(size = 7.4),
          legend.key.size = unit(0.30, "cm"),
          plot.margin   = ggplot2::margin(5, 5, 3, 5)) +
    cp_border
  # =========================================================================
  # Panel E: Delta-AUC - BOTTOM-RIGHT
  # =========================================================================
  cpE <- panelB +
    labs(tag      = "(E)",
         title    = "ΔAUC — HAS gain over each MICE-SE variant",
         subtitle = NULL, caption = NULL) +
    tag_style +
    theme(plot.title    = element_text(size = 9.6, face = "bold",
                                       family = "serif",
                                       margin = ggplot2::margin(b = 2)),
          plot.subtitle = element_blank(),
          plot.caption  = element_blank(),
          legend.text   = element_text(size = 7.4),
          legend.key.size = unit(0.30, "cm"),
          plot.margin   = ggplot2::margin(5, 5, 3, 5)) +
    cp_border_light
  # Panel F (summary table)
  panelC_compact <- panelC_plot +
    labs(tag      = "(F)",
         title    = "Summary table — HAS vs. every MICE-SE variant",
         subtitle = NULL) +
    tag_style +
    theme(plot.title    = element_text(size = 9.6, face = "bold",
                                       family = "serif",
                                       margin = ggplot2::margin(b = 2)),
          plot.subtitle = element_blank(),
          plot.margin   = ggplot2::margin(5, 5, 3, 5)) +
    cp_border
  fig_combined <- patchwork::wrap_plots(
    cpA, cpB, cpC, cpD, cpE, panelC_compact,
    ncol = 3, nrow = 2
  )
  # Save combined figure
  DS_PNG <- sub("\\.pdf$", ".png", DS_PDF)
  cat(sprintf("Saving 900 DPI PNG: %s\n", DS_PNG))
  ggsave(DS_PNG, fig_combined, width = 18, height = 12, units = "in",
         dpi = 900, bg = "white")
  cat(sprintf("Saved PNG: %s\n", DS_PNG))
  DS_COMB_PDF <- sub("\\.pdf$", "_combined.pdf", DS_PDF)
  cat(sprintf("Saving vector PDF: %s\n", DS_COMB_PDF))
  ggsave(DS_COMB_PDF, fig_combined, width = 18, height = 12, units = "in",
         device = cairo_pdf)
  cat(sprintf("Saved PDF: %s\n", DS_COMB_PDF))
  # Print results
  cat(sprintf("\n=== Results  (%s  |  %d%% %s  |  1 split) ===\n",
              DS_LABEL, as.integer(DS_MISS_RATE * 100), page_subtitle_extra))
  cat(sprintf("  B0 = %+.4f  |  B1 = %.4f  |  sigma_u = %.4f  |  sigma_v = %.6f\n",
              B0, B1, sigma_u, sigma_v))
  cat(sprintf("  GLMM convergence step: %d\n", glmm_step))
  cat("  Classifier random slopes u_c:\n")
  for (cl in CLF_NAMES)
    cat(sprintf("    %-6s  u_c = %+.4f   eff. slope = %.4f\n",
                cl, u_c[cl], B1 + u_c[cl]))
  cat(sprintf("  Imputation random intercepts v_k  [%s]:\n", v_k_metric))
  for (k in seq_len(M_IMP_S21))
    cat(sprintf("    Imp. %2d  v_k = %+.4f\n", k, v_k_display[as.character(k)]))
  cat(sprintf("  glmm_vk_real (sigma_v >= 0.001): %s\n", glmm_vk_real))
  cat(sprintf("  HAS:  AUC = %.4f  |  Brier = %.4f\n", has_auc, has_br))
  cat("  MICE-SE (all meta-classifiers):\n")
  for (mc in CLF_NAMES)
    cat(sprintf("    MICE-SE/%-6s  AUC = %.4f  Brier = %.4f  delta = %+.4f%s\n",
                mc,
                mice_se_all[[mc]]$auc,
                mice_se_all[[mc]]$brier,
                has_auc - mice_se_all[[mc]]$auc,
                ifelse(mc == best_mc, "  <- best MICE-SE", "")))
  cat("\n=== Section complete ===\n")
}
# =============================================================================
# 8. RUN MAIN TEXT (MCAR + MICE-PMM)
# =============================================================================
DS_MISS_RATE <- 0.30
DS_SEED <- 7L * 137L + as.integer(DS_MISS_RATE * 1000) + nchar("Pima")
DS_PDF <- file.path(OUTPUT_DIR, "Pima_GLMM_illustration.pdf")
DS_LABEL <- "Pima Diabetes (n=768, p=8)"
DS_SHORT <- "Pima"
run_glmm_illustration(
  DS_MISS_RATE = DS_MISS_RATE,
  DS_SEED = DS_SEED,
  DS_MECH = "MCAR",
  DS_PDF = DS_PDF,
  DS_LABEL = DS_LABEL,
  DS_SHORT = DS_SHORT
)
# =============================================================================
# 9. RUN SUPPLEMENTARY (MAR + MICE-PMM)
# =============================================================================
DS_MISS_RATE <- 0.30
DS_SEED <- 7L * 137L + as.integer(DS_MISS_RATE * 1000) + nchar("Pima")
DS_PDF <- file.path(OUTPUT_DIR, "Pima_GLMM_illustration_MAR.pdf")
DS_LABEL <- "Pima Diabetes (n=768, p=8)"
DS_SHORT <- "Pima"
run_glmm_illustration(
  DS_MISS_RATE = DS_MISS_RATE,
  DS_SEED = DS_SEED,
  DS_MECH = "MAR",
  DS_PDF = DS_PDF,
  DS_LABEL = DS_LABEL,
  DS_SHORT = DS_SHORT
)
cat("\n=== Pima_GLMM_Illustration.R complete ===\n")
cat("Outputs written to:", normalizePath(OUTPUT_DIR), "\n")