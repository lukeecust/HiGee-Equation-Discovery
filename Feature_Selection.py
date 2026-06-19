from __future__ import annotations

import os

import mifs
import numpy as np
import pandas as pd
from scipy.special import gamma as gamma_function, psi
from scipy.stats import wilcoxon
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

random_state = None


# Compute the active origin objective used in feature selection.
def regression_objective(target, prediction) -> float:
    target = np.asarray(target, dtype=float).reshape(-1)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    return float(np.mean((prediction - target) ** 2))

# Build a stratified CV splitter that respects the smallest species group.
def build_cv_splitter(species_labels, n_splits: int = 5, random_state: int | None = None):
    species_series = pd.Series(species_labels).astype(str)
    actual_splits = max(2, min(int(n_splits), int(species_series.value_counts().min())))
    return StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state), actual_splits


# Create the XGBoost regressor used by all active feature-selection branches.
def make_xgboost_estimator(random_state: int | None = None, estimator_kwargs: dict | None = None):
    estimator_kwargs = dict(estimator_kwargs or {})
    return XGBRegressor(
        n_estimators=int(estimator_kwargs.pop("n_estimators", 500)),
        max_depth=int(estimator_kwargs.pop("max_depth", 4)),
        learning_rate=float(estimator_kwargs.pop("learning_rate", 0.05)),
        subsample=float(estimator_kwargs.pop("subsample", 0.85)),
        colsample_bytree=float(estimator_kwargs.pop("colsample_bytree", 0.85)),
        objective=estimator_kwargs.pop("objective", "reg:squarederror"),
        importance_type=estimator_kwargs.pop("importance_type", "gain"),
        random_state=random_state,
        n_jobs=int(estimator_kwargs.pop("n_jobs", -1)),
        tree_method=estimator_kwargs.pop("tree_method", "hist"),
        **estimator_kwargs,
    )


# Estimate KNN entropy for the deterministic JMI fallback.
def estimate_knn_entropy(sample_array: np.ndarray, k: int) -> float:
    sample_array = np.asarray(sample_array, dtype=float)
    if sample_array.ndim == 1:
        sample_array = sample_array.reshape(-1, 1)
    effective_k = max(1, min(int(k), len(sample_array)))
    knn = NearestNeighbors(n_neighbors=effective_k, metric="chebyshev")
    knn.fit(sample_array)
    distances, _ = knn.kneighbors(sample_array)
    radius = distances[:, -1]
    n_samples, n_dims = sample_array.shape
    unit_ball_volume = (np.pi ** (0.5 * n_dims)) / gamma_function(0.5 * n_dims + 1.0)
    eps = np.finfo(sample_array.dtype).eps
    return float(n_dims * np.mean(np.log(radius + eps)) + np.log(unit_ball_volume) + psi(n_samples) - psi(effective_k))


# Estimate mutual information from KNN entropies.
def estimate_knn_mutual_information(variables, k: int) -> float:
    prepared = []
    for variable in variables:
        variable = np.asarray(variable, dtype=float)
        prepared.append(variable.reshape(-1, 1) if variable.ndim == 1 else variable)
    joint = np.hstack(prepared)
    score = sum(estimate_knn_entropy(variable, k=k) for variable in prepared) - estimate_knn_entropy(joint, k=k)
    return float(max(0.0, score)) if np.isfinite(score) else 0.0


# Rank features with the local JMI fallback when mifs cannot return finite scores.
def fit_jmi_fallback(feature_data: pd.DataFrame, target_data, k: int, top_k: int):
    feature_values = feature_data.to_numpy(dtype=float)
    target_values = np.asarray(target_data, dtype=float).reshape(-1)
    n_samples, n_features = feature_values.shape
    effective_k = max(1, min(int(k), max(1, n_samples - 1)))
    top_k = min(int(top_k), n_features)
    marginal_scores = mutual_info_regression(feature_values, target_values, discrete_features=False, n_neighbors=effective_k, random_state=random_state)
    marginal_scores = np.nan_to_num(np.asarray(marginal_scores, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    feature_scaled = StandardScaler().fit_transform(feature_values)
    target_scaled = StandardScaler().fit_transform(target_values.reshape(-1, 1)).reshape(-1, 1)
    rng = np.random.default_rng(random_state)
    feature_jittered = feature_scaled + rng.normal(0.0, 1e-2, size=feature_scaled.shape)
    target_jittered = target_scaled + rng.normal(0.0, 1e-2, size=target_scaled.shape)
    joint_cache = {}

    # Cache repeated pairwise joint-MI estimates during greedy ranking.
    def joint_feature_target_mi(feature_a: int, feature_b: int) -> float:
        cache_key = tuple(sorted((int(feature_a), int(feature_b))))
        if cache_key not in joint_cache:
            joint_cache[cache_key] = estimate_knn_mutual_information([feature_jittered[:, [cache_key[0], cache_key[1]]], target_jittered], k=effective_k)
        return joint_cache[cache_key]

    ranking = []
    ranking_scores = []
    remaining = list(range(n_features))
    while remaining and len(ranking) < top_k:
        best_feature = None
        best_score = None
        best_relevance = None
        for feature_idx in remaining:
            relevance = float(marginal_scores[int(feature_idx)])
            score_value = relevance if not ranking else float(sum(joint_feature_target_mi(feature_idx, selected_idx) for selected_idx in ranking))
            if best_feature is None or score_value > best_score + 1e-12 or (np.isclose(score_value, best_score, atol=1e-12, rtol=0.0) and (relevance > best_relevance + 1e-12 or int(feature_idx) < best_feature)):
                best_feature = int(feature_idx)
                best_score = float(score_value)
                best_relevance = relevance
        ranking.append(best_feature)
        ranking_scores.append(float(best_score))
        remaining.remove(best_feature)
    return ranking, np.asarray(ranking_scores, dtype=float)


# Run mifs JMI first, then fall back to the local estimator if needed.
def fit_jmi_selector(feature_data: pd.DataFrame, target_data, k: int, top_k: int, n_jobs: int, verbose: int):
    feature_values = feature_data.to_numpy(dtype=float)
    target_values = np.asarray(target_data, dtype=float).reshape(-1)
    feature_scaled = StandardScaler().fit_transform(feature_values)
    target_scaled = StandardScaler().fit_transform(target_values.reshape(-1, 1)).reshape(-1)
    last_error = None
    for jitter_scale in [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
        rng = np.random.default_rng(random_state)
        feature_candidate = feature_scaled + rng.normal(0.0, jitter_scale, size=feature_scaled.shape) if jitter_scale > 0 else feature_scaled.copy()
        target_candidate = target_scaled + rng.normal(0.0, jitter_scale, size=target_scaled.shape) if jitter_scale > 0 else target_scaled.copy()
        selector = mifs.MutualInformationFeatureSelector(method="JMI", k=int(k), n_features=int(top_k), categorical=False, n_jobs=int(n_jobs), verbose=int(verbose))
        try:
            selector.fit(feature_candidate, target_candidate)
            ranking = list(getattr(selector, "ranking_", []))
            scores = np.asarray(getattr(selector, "mi_", []), dtype=float)
            if len(ranking) == int(top_k) and len(set(ranking)) == len(ranking) and np.isfinite(scores).all():
                return ranking, scores
            last_error = ValueError("mifs returned incomplete, duplicate, or non-finite JMI results")
        except Exception as exc:
            last_error = exc
    if int(verbose) > 0:
        print(f"mifs JMI fell back to a deterministic local estimator: {last_error}")
    return fit_jmi_fallback(feature_data=feature_data, target_data=target_data, k=k, top_k=top_k)


# Return the JMI feature-ranking table used by the notebook.
def run_jmi(feature_data: pd.DataFrame, target_data, k: int = 5, top_k: int | None = None, n_jobs: int = 1, verbose: int = 0) -> pd.DataFrame:
    top_k = len(feature_data.columns) if top_k is None else min(int(top_k), len(feature_data.columns))
    ranking, scores = fit_jmi_selector(feature_data=feature_data, target_data=target_data, k=k, top_k=top_k, n_jobs=n_jobs, verbose=verbose)
    selected_features = [feature_data.columns[idx] for idx in ranking]
    records = []
    selected_so_far = []
    for rank, (feature_name, score_value) in enumerate(zip(selected_features, scores), start=1):
        records.append({"rank": rank, "feature": feature_name, "jmi_score": float(score_value), "selected_so_far": ", ".join(selected_so_far)})
        selected_so_far.append(feature_name)
    return pd.DataFrame(records)


# Compute permutation importance on one validation fold.
def permutation_importance(estimator, feature_test_df: pd.DataFrame, target_test, n_repeats: int = 20, random_state: int | None = None):
    rng = np.random.default_rng(random_state)
    target_test = np.asarray(target_test, dtype=float)
    baseline_prediction = estimator.predict(feature_test_df.to_numpy(dtype=float))
    baseline_loss = regression_objective(target_test, baseline_prediction)
    importance_values = []
    for feature_name in feature_test_df.columns:
        deltas = []
        for _ in range(int(n_repeats)):
            permuted_df = feature_test_df.copy()
            permuted_df[feature_name] = rng.permutation(permuted_df[feature_name].to_numpy())
            deltas.append(float(regression_objective(target_test, estimator.predict(permuted_df.to_numpy(dtype=float))) - baseline_loss))
        importance_values.append(float(np.mean(deltas)))
    return pd.Series(importance_values, index=feature_test_df.columns), baseline_loss


# Run cross-validated XGBoost gain and permutation importance.
def run_xgboost_importance(feature_data: pd.DataFrame, target_data, species_labels, n_splits: int = 5, random_state: int | None = None, estimator_kwargs: dict | None = None, permutation_repeats: int = 20):
    splitter, actual_splits = build_cv_splitter(species_labels, n_splits=n_splits, random_state=random_state)
    feature_names = list(feature_data.columns)
    target_array = np.asarray(target_data, dtype=float)
    built_in_values = []
    permutation_values = []
    oof_prediction = np.full(len(target_array), np.nan, dtype=float)
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(feature_data, species_labels), start=1):
        estimator = make_xgboost_estimator(random_state=None if random_state is None else int(random_state) + fold_id * 131, estimator_kwargs=estimator_kwargs)
        train_features = feature_data.iloc[train_idx].to_numpy(dtype=float)
        test_features = feature_data.iloc[test_idx].to_numpy(dtype=float)
        estimator.fit(train_features, target_array[train_idx])
        oof_prediction[test_idx] = estimator.predict(test_features)
        built_in_values.append(np.asarray(estimator.feature_importances_, dtype=float))
        perm_importance, _ = permutation_importance(
            estimator=estimator,
            feature_test_df=feature_data.iloc[test_idx].loc[:, feature_names],
            target_test=target_array[test_idx],
            n_repeats=permutation_repeats,
            random_state=None if random_state is None else int(random_state) + fold_id * 257,
        )
        permutation_values.append(perm_importance.to_numpy(dtype=float))
    importance_df = pd.DataFrame({"feature": feature_names, "gain_importance": np.nanmean(np.vstack(built_in_values), axis=0), "permutation_importance": np.nanmean(np.vstack(permutation_values), axis=0)})
    importance_df["gain_rank"] = importance_df["gain_importance"].rank(ascending=False, method="min")
    importance_df["permutation_rank"] = importance_df["permutation_importance"].rank(ascending=False, method="min")
    importance_df["mean_rank"] = importance_df[["gain_rank", "permutation_rank"]].mean(axis=1)
    importance_df = importance_df.sort_values(["mean_rank", "feature"], kind="stable").reset_index(drop=True)
    metrics = {"cv_folds": actual_splits, "objective": regression_objective(target_array, oof_prediction), "mse": float(mean_squared_error(target_array, oof_prediction)), "r2": float(r2_score(target_array, oof_prediction))}
    return importance_df, metrics


# Format raw geometry values for stable group labels.
def format_group_signature_value(value) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.12g}"
    return str(value)


# Merge raw geometry columns and assign geometry-group ids.
def build_geometry_group_dataframe(model_df: pd.DataFrame, excel_path, raw_sheet: str = "dataset", geometry_cols: list[str] | tuple[str, ...] | None = None, group_col: str = "geometry_group") -> pd.DataFrame:
    geometry_cols = list(geometry_cols or ["RPB-type", "r1(m)", "r2(m)", "h(m)", "a(m-1)"])
    raw_needed_cols = ["Number", *[col for col in geometry_cols if col not in model_df.columns]]
    raw_df = pd.read_excel(excel_path, sheet_name=raw_sheet, usecols=list(dict.fromkeys(raw_needed_cols)))
    merged_df = model_df.merge(raw_df, on="Number", how="left")
    signature_parts = [merged_df[col].map(lambda value, col_name=col: f"{col_name}={format_group_signature_value(value)}") for col in geometry_cols]
    merged_df[group_col] = pd.concat(signature_parts, axis=1).agg(" | ".join, axis=1)
    merged_df["geometry_group_id"] = pd.factorize(merged_df[group_col], sort=False)[0] + 1
    return merged_df


# Calculate RMSE with project-consistent array handling.
def rmse_score(target, prediction) -> float:
    return float(np.sqrt(mean_squared_error(np.asarray(target, dtype=float).reshape(-1), np.asarray(prediction, dtype=float).reshape(-1))))


# Calculate R2 and return NaN for one-point test folds.
def r2_score_value(target, prediction) -> float:
    target = np.asarray(target, dtype=float).reshape(-1)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    return float(r2_score(target, prediction))


# Count the finite randomized-search grid size.
def parameter_space_size(param_distributions: dict) -> int:
    size = 1
    for values in param_distributions.values():
        size *= max(1, len(values)) if isinstance(values, (list, tuple, np.ndarray, pd.Index)) else 1
    return int(size)


# Default search space for the nested XGBoost geometry experiment.
def default_xgb_nested_search_space() -> dict:
    return {
        "n_estimators": [200, 350, 500, 700],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.02, 0.04, 0.06, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_alpha": [0.0, 0.01, 0.1],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    }


# Fit one inner-loop tuned XGBoost model for a nested-CV fold.
def fit_nested_xgb_model(feature_train_df: pd.DataFrame, target_train, train_groups, estimator_kwargs: dict | None, param_distributions: dict | None, n_iter: int, inner_splits: int, random_state: int | None = None):
    actual_inner_splits = min(max(2, int(inner_splits)), int(pd.Index(train_groups).nunique()))
    search_space = dict(param_distributions or default_xgb_nested_search_space())
    search = RandomizedSearchCV(
        estimator=make_xgboost_estimator(random_state=random_state, estimator_kwargs=estimator_kwargs),
        param_distributions=search_space,
        n_iter=min(max(1, int(n_iter)), parameter_space_size(search_space)),
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=actual_inner_splits),
        refit=True,
        n_jobs=1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(feature_train_df.to_numpy(dtype=float), np.asarray(target_train, dtype=float).reshape(-1), groups=np.asarray(train_groups))
    return search.best_estimator_, dict(search.best_params_), float(-search.best_score_), actual_inner_splits


# Compute outer-test permutation importance for the nested-CV report.
def outer_test_permutation_importance(estimator, feature_test_df: pd.DataFrame, target_test, n_repeats: int = 20, random_state: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    target_test = np.asarray(target_test, dtype=float).reshape(-1)
    baseline_rmse = rmse_score(target_test, estimator.predict(feature_test_df.to_numpy(dtype=float)))
    records = []
    for feature_name in feature_test_df.columns:
        delta_values = []
        for _ in range(int(n_repeats)):
            permuted_df = feature_test_df.copy()
            permuted_df[feature_name] = rng.permutation(permuted_df[feature_name].to_numpy())
            delta_values.append(rmse_score(target_test, estimator.predict(permuted_df.to_numpy(dtype=float))) - baseline_rmse)
        records.append({"feature": feature_name, "baseline_rmse": baseline_rmse, "permutation_rmse_delta": float(np.mean(delta_values))})
    return pd.DataFrame(records)


# Bootstrap the mean paired delta and confidence interval.
def bootstrap_mean_ci(values, n_bootstrap: int = 5000, ci: float = 0.95, random_state: int | None = None):
    clean_values = np.asarray(values, dtype=float)
    clean_values = clean_values[np.isfinite(clean_values)]
    n_values = int(len(clean_values))
    if n_values == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(random_state)
    bootstrap_means = [float(np.mean(rng.choice(clean_values, size=n_values, replace=True))) for _ in range(int(n_bootstrap))]
    alpha = (1.0 - float(ci)) / 2.0
    return float(np.mean(clean_values)), float(np.quantile(bootstrap_means, alpha)), float(np.quantile(bootstrap_means, 1.0 - alpha)), n_values


# Summarize a paired Wilcoxon test for geometry-ablation deltas.
def wilcoxon_summary(values, alternative: str = "two-sided") -> dict:
    clean_values = np.asarray(values, dtype=float)
    clean_values = clean_values[np.isfinite(clean_values)]
    if len(clean_values) == 0:
        return {"n_pairs": 0, "statistic": float("nan"), "pvalue": float("nan"), "median_delta": float("nan"), "alternative": alternative}
    if np.allclose(clean_values, 0.0):
        return {"n_pairs": int(len(clean_values)), "statistic": 0.0, "pvalue": 1.0, "median_delta": 0.0, "alternative": alternative}
    result = wilcoxon(clean_values, alternative=alternative, zero_method="wilcox", correction=False, mode="auto")
    return {"n_pairs": int(len(clean_values)), "statistic": float(result.statistic), "pvalue": float(result.pvalue), "median_delta": float(np.median(clean_values)), "alternative": alternative}


# Run the full geometry-aware gamma ablation with nested CV.
def run_geometry_nested_cv_gamma_experiment(
    geometry_df: pd.DataFrame,
    input_cols: list[str] | tuple[str, ...],
    output_col: str,
    group_col: str = "geometry_group",
    gamma_col: str = "gamma",
    random_state: int | None = None,
    inner_splits: int = 3,
    n_iter: int = 20,
    permutation_repeats: int = 20,
    bootstrap_repeats: int = 5000,
    estimator_kwargs: dict | None = None,
    param_distributions: dict | None = None,
) -> dict:
    input_cols = list(input_cols)
    feature_sets = {"all_features": list(input_cols), "without_gamma": [feature for feature in input_cols if feature != gamma_col]}
    working_df = geometry_df.loc[:, ["Number", "specie", "RPB-type", group_col, *input_cols, output_col]].copy()
    numeric_cols = [*input_cols, output_col]
    numeric_values = working_df.loc[:, numeric_cols].apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(numeric_values.to_numpy()).all(axis=1)
    working_df = working_df.loc[finite_mask].reset_index(drop=True).copy()
    working_df.loc[:, numeric_cols] = numeric_values.loc[finite_mask].reset_index(drop=True)
    target_all = working_df[output_col].to_numpy(dtype=float)
    groups_all = working_df[group_col].astype(str).to_numpy()
    outer_splitter = LeaveOneGroupOut()
    outer_fold_total = int(pd.Index(groups_all).nunique())
    fold_records = []
    permutation_records = []
    print(f"[NestedCV] start | outer_folds={outer_fold_total} | inner_splits={inner_splits} | random_search={n_iter} | permutation_repeats={permutation_repeats}")
    for fold_id, (train_idx, test_idx) in enumerate(outer_splitter.split(working_df, target_all, groups_all), start=1):
        train_df = working_df.iloc[train_idx].reset_index(drop=True)
        test_df = working_df.iloc[test_idx].reset_index(drop=True)
        test_group = str(test_df[group_col].iloc[0])
        train_groups = train_df[group_col].astype(str).to_numpy()
        test_groups = test_df[group_col].astype(str).to_numpy()
        print(f"[NestedCV] outer fold {fold_id}/{outer_fold_total} | test_group={test_group} | train_rows={len(train_df)} | test_rows={len(test_df)}")
        outer_seed = None if random_state is None else int(random_state) + fold_id * 1009
        for model_name, feature_names in feature_sets.items():
            model_seed = None if outer_seed is None else outer_seed + (0 if model_name == "all_features" else 499)
            print(f"[NestedCV]   fit {model_name} | features={len(feature_names)} | feature_names={feature_names}")
            estimator, best_params, inner_best_rmse, actual_inner_splits = fit_nested_xgb_model(
                feature_train_df=train_df.loc[:, feature_names],
                target_train=train_df[output_col].to_numpy(dtype=float),
                train_groups=train_groups,
                estimator_kwargs=estimator_kwargs,
                param_distributions=param_distributions,
                n_iter=n_iter,
                inner_splits=inner_splits,
                random_state=model_seed,
            )
            target_test = test_df[output_col].to_numpy(dtype=float)
            prediction = estimator.predict(test_df.loc[:, feature_names].to_numpy(dtype=float))
            rmse_value = rmse_score(target_test, prediction)
            mae_value = float(mean_absolute_error(target_test, prediction))
            r2_value = r2_score_value(target_test, prediction)
            print(f"[NestedCV]   done {model_name} | inner_rmse={inner_best_rmse:.6g} | test_rmse={rmse_value:.6g} | test_mae={mae_value:.6g} | test_r2={r2_value:.6g}")
            fold_records.append(
                {
                    "outer_fold": fold_id,
                    "test_group": test_group,
                    "model": model_name,
                    "n_train": int(len(train_df)),
                    "n_test": int(len(test_df)),
                    "n_train_groups": int(pd.Index(train_groups).nunique()),
                    "n_test_groups": int(pd.Index(test_groups).nunique()),
                    "feature_count": int(len(feature_names)),
                    "feature_set": ", ".join(feature_names),
                    "inner_cv_rmse": inner_best_rmse,
                    "inner_cv_splits": actual_inner_splits,
                    "rmse": rmse_value,
                    "mae": mae_value,
                    "r2": r2_value,
                    "best_params": repr(best_params),
                }
            )
            permutation_df = outer_test_permutation_importance(estimator=estimator, feature_test_df=test_df.loc[:, feature_names], target_test=target_test, n_repeats=permutation_repeats, random_state=None if model_seed is None else model_seed + 37)
            permutation_df.insert(0, "model", model_name)
            permutation_df.insert(0, "test_group", test_group)
            permutation_df.insert(0, "outer_fold", fold_id)
            permutation_records.append(permutation_df)
    fold_results_df = pd.DataFrame(fold_records).sort_values(["outer_fold", "model"], kind="stable").reset_index(drop=True)
    permutation_df = pd.concat(permutation_records, axis=0, ignore_index=True) if permutation_records else pd.DataFrame()
    all_df = fold_results_df.loc[fold_results_df["model"] == "all_features"].drop(columns=["model"]).rename(columns={"feature_count": "feature_count_all", "feature_set": "feature_set_all", "inner_cv_rmse": "inner_cv_rmse_all", "inner_cv_splits": "inner_cv_splits_all", "rmse": "rmse_all", "mae": "mae_all", "r2": "r2_all", "best_params": "best_params_all"})
    no_gamma_df = fold_results_df.loc[fold_results_df["model"] == "without_gamma"].drop(columns=["model"]).rename(columns={"feature_count": "feature_count_without_gamma", "feature_set": "feature_set_without_gamma", "inner_cv_rmse": "inner_cv_rmse_without_gamma", "inner_cv_splits": "inner_cv_splits_without_gamma", "rmse": "rmse_without_gamma", "mae": "mae_without_gamma", "r2": "r2_without_gamma", "best_params": "best_params_without_gamma"})
    paired_deltas_df = all_df.merge(no_gamma_df, on=["outer_fold", "test_group", "n_train", "n_test", "n_train_groups", "n_test_groups"], how="inner")
    paired_deltas_df["delta_rmse_without_gamma_minus_all"] = paired_deltas_df["rmse_without_gamma"] - paired_deltas_df["rmse_all"]
    paired_deltas_df["delta_mae_without_gamma_minus_all"] = paired_deltas_df["mae_without_gamma"] - paired_deltas_df["mae_all"]
    paired_deltas_df["delta_r2_all_minus_without_gamma"] = paired_deltas_df["r2_all"] - paired_deltas_df["r2_without_gamma"]
    paired_deltas_df = paired_deltas_df.sort_values("outer_fold", kind="stable").reset_index(drop=True)
    bootstrap_records = []
    wilcoxon_records = []
    for metric_name in ["delta_rmse_without_gamma_minus_all", "delta_mae_without_gamma_minus_all", "delta_r2_all_minus_without_gamma"]:
        mean_value, ci_low, ci_high, n_pairs = bootstrap_mean_ci(paired_deltas_df[metric_name].to_numpy(dtype=float), n_bootstrap=bootstrap_repeats, random_state=random_state)
        bootstrap_records.append({"delta_metric": metric_name, "mean_delta": mean_value, "ci_low": ci_low, "ci_high": ci_high, "n_pairs": n_pairs})
        wilcoxon_records.append({"delta_metric": metric_name, **wilcoxon_summary(paired_deltas_df[metric_name].to_numpy(dtype=float), alternative="greater")})
    bootstrap_ci_df = pd.DataFrame(bootstrap_records)
    wilcoxon_df = pd.DataFrame(wilcoxon_records)
    permutation_summary_df = pd.DataFrame()
    if not permutation_df.empty:
        permutation_summary_df = (
            permutation_df.groupby(["model", "feature"], as_index=False)
            .agg(mean_permutation_rmse_delta=("permutation_rmse_delta", "mean"), median_permutation_rmse_delta=("permutation_rmse_delta", "median"), std_permutation_rmse_delta=("permutation_rmse_delta", "std"), outer_fold_count=("outer_fold", "nunique"))
            .sort_values(["model", "mean_permutation_rmse_delta", "feature"], ascending=[True, False, True], kind="stable")
            .reset_index(drop=True)
        )
    group_summary_df = (
        working_df.groupby(group_col, as_index=False)
        .agg(n_rows=("Number", "size"), n_species=("specie", "nunique"), species=("specie", lambda values: ", ".join(pd.Index(values).astype(str).unique())), rpb_types=("RPB-type", lambda values: ", ".join(pd.Index(values).astype(str).unique())))
        .sort_values(["n_rows", group_col], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    print(f"[NestedCV] done | folds={len(paired_deltas_df)} | rmse_delta_mean={paired_deltas_df['delta_rmse_without_gamma_minus_all'].mean():.6g} | mae_delta_mean={paired_deltas_df['delta_mae_without_gamma_minus_all'].mean():.6g} | r2_delta_mean={paired_deltas_df['delta_r2_all_minus_without_gamma'].mean():.6g}")
    return {"geometry_df": working_df, "group_summary": group_summary_df, "fold_results": fold_results_df, "paired_deltas": paired_deltas_df, "bootstrap_ci": bootstrap_ci_df, "wilcoxon": wilcoxon_df, "permutation_importance": permutation_df, "permutation_summary": permutation_summary_df}
