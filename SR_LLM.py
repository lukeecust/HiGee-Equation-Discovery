# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import copy
import json
import os
import re
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split



default_excel_path = "dataset.xlsx"
default_sheet_name = "dimensionless"
default_model_cols = ["Re_G", "Re_L", "Sc_L", "We_L", "Gr_G", "Mr", "gamma", "E", "Re_omega", "Sc_G", "Da", "Ka", "HiGee", "Fr_L", "AF", "Eu", "pH", "Sh"]
default_input_cols = ["Re_G", "Re_L", "Sc_L", "We_L", "Gr_G", "Mr", "gamma", "E", "Re_omega", "Sc_G", "Da", "Ka", "HiGee", "Fr_L", "AF", "Eu", "pH"]
default_output_col = "Sh"
default_rpb_types = ["Cross", "Counter"]
default_species = ["NaOH", "MEA", "DETA", "MDEA"]
model_column_descriptions = {
    "Re_G": "Gas Reynolds number",
    "Re_L": "Liquid Reynolds number",
    "Sc_L": "Liquid Schmidt number",
    "We_L": "Liquid Weber number",
    "Gr_G": "Gas Grashof number",
    "Mr": "Molar ratio (liquid to gas)",
    "gamma": "Geometry factor",
    "E": "Enhancement factor",
    "Re_omega": "Rotational Reynolds number",
    "Sc_G": "Gas Schmidt number",
    "Da": "Damkohler number",
    "Ka": "Kapitza number",
    "HiGee": "HiGee factor",
    "Fr_L": "Liquid Froude number",
    "AF": "Absorption factor",
    "Eu": "Euler number",
    "pH": "Solution pH",
    "Sh": "Sherwood number",
}
model_column_prompt_descriptions = {
    "Re_G": "Gas Reynolds number, Re_G = d_e * u_G / nu_G",
    "Re_L": "Liquid Reynolds number, Re_L = d_e * u_L / nu_L",
    "Sc_L": "Liquid Schmidt number, Sc_L = nu_L / D_L",
    "We_L": "Liquid Weber number, We_L = rho_L * u_L^2 * d_e / sigma_L",
    "Gr_G": "Gas Grashof number, Gr_G = omega^2 * r_avg * (r2 - r1)^3 / nu_G^2",
    "Mr": "Liquid-to-gas molar ratio, Mr = (Q_L * M) / (Q_G * c_G)",
    "gamma": "Geometry factor, gamma = (r2 - r1) / r1",
    "E": "Enhancement factor, E = Ha / tanh(Ha)",
    "Re_omega": "Rotational Reynolds number, Re_omega = omega * r_avg^2 / nu_L",
    "Sc_G": "Gas Schmidt number, Sc_G = nu_G / D_CO2,G",
    "Da": "Damkohler number, Da = t_r / t_m (reaction time scale over micromixing time scale)",
    "Ka": "Kapitza number, Ka = mu_L^4 * omega^2 * r_avg / (rho_L * sigma_L^3)",
    "HiGee": "High-gravity factor, HiGee = 2 * omega^2 * (r1^2 + r1*r2 + r2^2) / (3 * (r1 + r2) * g)",
    "Fr_L": "Liquid Froude number, Fr_L = Q_L^2 / [((omega^2 * r_avg)^2) * (2*pi*r_avg*h)^2 * d_p]",
    "AF": "Absorption factor, AF = Q_L / (H * Q_G)",
    "Eu": "Euler number, Eu = deltaP / (rho_G * u_Gf^2)",
    "pH": "Liquid-phase pH estimated from solvent identity and concentration",
    "Sh": "Sherwood number, Sh = KGa / (D_CO2,G * a_t^2)",
}


def load_modeling_dataframe(excel_path: str = default_excel_path, dimensionless_sheet: str = default_sheet_name, raw_sheet: str = "dataset") -> pd.DataFrame:
    dimensionless_df = pd.read_excel(excel_path, sheet_name=dimensionless_sheet)
    raw_df = pd.read_excel(excel_path, sheet_name=raw_sheet, usecols=["Number", "RPB-type"])
    merged_df = dimensionless_df.merge(raw_df, on="Number", how="left")
    if "RPB-type" not in merged_df.columns:
        raise KeyError("Column 'RPB-type' is required after merging dataset sheets.")
    return merged_df

def normalize_selection(selected_values: list[str] | tuple[str, ...] | None, allowed_values: list[str], label: str) -> list[str]:
    if selected_values is None:
        return list(allowed_values)
    normalized = [str(value).strip() for value in selected_values if str(value).strip()]
    if not normalized:
        return list(allowed_values)
    unknown = sorted(set(normalized) - set(allowed_values))
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}. Allowed values: {allowed_values}")
    return [value for value in allowed_values if value in normalized]

def filter_modeling_dataframe(df: pd.DataFrame, selected_rpb_types: list[str] | tuple[str, ...] | None = None, selected_species: list[str] | tuple[str, ...] | None = None) -> pd.DataFrame:
    rpb_types = normalize_selection(selected_rpb_types, default_rpb_types, "RPB types")
    species = normalize_selection(selected_species, default_species, "species")
    mask = df["RPB-type"].isin(rpb_types) & df["specie"].isin(species)
    filtered_df = df.loc[mask].copy()
    if filtered_df.empty:
        raise ValueError("The current RPB/species selection produced an empty dataset.")
    return filtered_df

def finite_numeric_mask(df: pd.DataFrame, input_cols: list[str] = default_input_cols, output_col: str = default_output_col) -> np.ndarray:
    cols = list(input_cols) + [output_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in dataframe: {missing}")
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    return np.isfinite(numeric.to_numpy()).all(axis=1)

def build_split_dataset(df: pd.DataFrame, input_cols: list[str] = default_input_cols, output_col: str = default_output_col) -> dict:
    numeric = df[list(input_cols) + [output_col]].astype(float)
    mask = np.isfinite(numeric.to_numpy()).all(axis=1)
    x_array = numeric.loc[mask, input_cols].to_numpy()
    y = numeric.loc[mask, output_col].to_numpy()
    dataset = {"inputs": x_array, "outputs": y, "n_samples": int(x_array.shape[0])}
    if "specie" in df.columns:
        dataset["species"] = df["specie"].astype(str).to_numpy()
    if "RPB-type" in df.columns:
        dataset["rpb_types"] = df["RPB-type"].astype(str).to_numpy()
    return dataset

def split_dataframe(df: pd.DataFrame, test_size: float, random_state: int | None, stratify_labels: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    left_df, right_df = train_test_split(df, test_size=float(test_size), random_state=None if random_state is None else int(random_state), shuffle=True, stratify=stratify_labels)
    return left_df.reset_index(drop=True), right_df.reset_index(drop=True)

def split_modeling_dataframe(df: pd.DataFrame, validation_ratio: float = 0.1, test_ratio: float = 0.1, random_state: int | None = None, input_cols: list[str] = default_input_cols, output_col: str = default_output_col) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    validation_ratio = float(validation_ratio)
    test_ratio = float(test_ratio)
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must satisfy 0 < validation_ratio < 1.")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must satisfy 0 < test_ratio < 1.")
    if validation_ratio + test_ratio >= 1.0:
        raise ValueError("validation_ratio + test_ratio must be < 1.")
    clean_df = df.loc[finite_numeric_mask(df, input_cols=input_cols, output_col=output_col)].copy()
    if clean_df.empty:
        raise ValueError("No valid rows remain after dropping NaN/Inf values.")
    if len(clean_df) < 3:
        empty_df = clean_df.iloc[0:0].copy()
        return clean_df.reset_index(drop=True), empty_df.copy(), empty_df.copy()
    holdout_ratio = validation_ratio + test_ratio
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    grouped = clean_df.groupby("specie", sort=False, dropna=False)
    for group_idx, (_, specie_df) in enumerate(grouped):
        specie_df = specie_df.copy().reset_index(drop=True)
        specie_random_state = None if random_state is None else int(random_state) + group_idx * 1000
        if len(specie_df) < 3:
            train_parts.append(specie_df)
            continue
        specie_stratify = specie_df["RPB-type"].astype(str) if "RPB-type" in specie_df.columns else None
        specie_train_df, specie_holdout_df = split_dataframe(specie_df, test_size=holdout_ratio, random_state=specie_random_state, stratify_labels=specie_stratify)
        train_parts.append(specie_train_df)
        if specie_holdout_df.empty:
            continue
        holdout_stratify = specie_holdout_df["RPB-type"].astype(str) if "RPB-type" in specie_holdout_df.columns else None
        relative_test_ratio = test_ratio / holdout_ratio
        specie_validation_df, specie_test_df = split_dataframe(specie_holdout_df, test_size=relative_test_ratio, random_state=None if specie_random_state is None else specie_random_state + 1, stratify_labels=holdout_stratify)
        validation_parts.append(specie_validation_df)
        test_parts.append(specie_test_df)
    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else clean_df.iloc[0:0].copy()
    validation_df = pd.concat(validation_parts, ignore_index=True) if validation_parts else clean_df.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else clean_df.iloc[0:0].copy()
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True), test_df.reset_index(drop=True)

def sample_rows_to_target_count(df: pd.DataFrame, target_count: int, random_state: int | None = None) -> pd.DataFrame:
    if df.empty or target_count <= 0:
        return df.iloc[0:0].copy()
    return df.sample(n=int(target_count), replace=len(df) < int(target_count), random_state=random_state).reset_index(drop=True).copy()

def build_cluster_feature_array(df: pd.DataFrame, feature_cols: list[str], output_col: str | None = None) -> np.ndarray | None:
    cluster_cols = [col for col in feature_cols if col in df.columns]
    if output_col and output_col in df.columns:
        cluster_cols.append(output_col)
    if not cluster_cols:
        return None
    feature_df = df.loc[:, cluster_cols].apply(pd.to_numeric, errors="coerce")
    if feature_df.empty or feature_df.isna().any().any():
        return None
    feature_array = feature_df.to_numpy(dtype=float)
    if feature_array.ndim != 2 or feature_array.shape[1] == 0 or np.any(~np.isfinite(feature_array)):
        return None
    feature_array = np.sign(feature_array) * np.log1p(np.abs(feature_array))
    feature_mean = feature_array.mean(axis=0)
    feature_std = feature_array.std(axis=0)
    feature_std[feature_std == 0.0] = 1.0
    return (feature_array - feature_mean) / feature_std

def fit_cluster_labels(feature_array: np.ndarray | None, n_rows: int, random_state: int | None = None) -> np.ndarray | None:
    if feature_array is None or n_rows < 3:
        return None
    requested_clusters = min(n_rows, max(2, int(round(np.sqrt(n_rows)))))
    if requested_clusters < 2:
        return None
    return KMeans(n_clusters=requested_clusters, n_init=10, random_state=random_state).fit_predict(feature_array)

def cluster_conditional_smoter_species_dataframe(specie_df: pd.DataFrame, target_count: int, feature_cols: list[str], output_col: str, random_state: int | None = None) -> pd.DataFrame:
    if specie_df.empty or target_count <= 0:
        return specie_df.iloc[0:0].copy()
    if len(specie_df) >= target_count:
        return specie_df.reset_index(drop=True).copy()
    if len(specie_df) < 2 or not feature_cols or output_col not in specie_df.columns:
        return sample_rows_to_target_count(specie_df, target_count=target_count, random_state=random_state)
    feature_array = build_cluster_feature_array(specie_df, feature_cols=feature_cols, output_col=output_col)
    if feature_array is None:
        return sample_rows_to_target_count(specie_df, target_count=target_count, random_state=random_state)
    cluster_labels = fit_cluster_labels(feature_array, n_rows=len(specie_df), random_state=random_state)
    if cluster_labels is None:
        cluster_labels = np.zeros(len(specie_df), dtype=int)
    numeric_cols = [col for col in list(feature_cols) + [output_col] if col in specie_df.columns]
    rng = np.random.default_rng(random_state)
    base_df = specie_df.reset_index(drop=True).copy()
    cluster_ids, cluster_counts = np.unique(cluster_labels, return_counts=True)
    generated_per_cluster = {int(cluster_id): 0 for cluster_id in cluster_ids.tolist()}
    synthetic_rows: list[pd.Series] = []
    while len(base_df) + len(synthetic_rows) < target_count:
        cluster_loads = {
            int(cluster_id): int(cluster_count) + generated_per_cluster[int(cluster_id)]
            for cluster_id, cluster_count in zip(cluster_ids.tolist(), cluster_counts.tolist())
        }
        cluster_id = min(cluster_loads, key=cluster_loads.get)
        member_idx = np.flatnonzero(cluster_labels == cluster_id)
        if len(member_idx) == 0:
            break
        seed_idx = int(rng.choice(member_idx))
        candidate_idx = member_idx[member_idx != seed_idx]
        if "RPB-type" in base_df.columns and len(candidate_idx) > 0:
            same_rpb_idx = [
                int(idx)
                for idx in candidate_idx.tolist()
                if str(base_df.iloc[idx]["RPB-type"]) == str(base_df.iloc[seed_idx]["RPB-type"])
            ]
            if same_rpb_idx:
                candidate_idx = np.asarray(same_rpb_idx, dtype=int)
        if len(candidate_idx) == 0:
            candidate_idx = np.setdiff1d(np.arange(len(base_df)), np.array([seed_idx], dtype=int), assume_unique=False)
        if len(candidate_idx) == 0:
            synthetic_rows.append(base_df.iloc[seed_idx].copy())
            generated_per_cluster[int(cluster_id)] += 1
            continue

        candidate_distances = np.sum((feature_array[candidate_idx] - feature_array[seed_idx]) ** 2, axis=1)
        nearest_k = min(5, len(candidate_idx))
        nearest_order = np.argsort(candidate_distances)[:nearest_k]
        neighbor_idx = int(rng.choice(candidate_idx[nearest_order]))
        blend = float(rng.random())

        new_row = base_df.iloc[seed_idx].copy()
        seed_values = base_df.loc[seed_idx, numeric_cols].apply(pd.to_numeric, errors="coerce")
        neighbor_values = base_df.loc[neighbor_idx, numeric_cols].apply(pd.to_numeric, errors="coerce")
        for col in numeric_cols:
            seed_value = float(seed_values[col])
            neighbor_value = float(neighbor_values[col])
            new_row[col] = seed_value + blend * (neighbor_value - seed_value)
        synthetic_rows.append(new_row)
        generated_per_cluster[int(cluster_id)] += 1
    synthetic_df = pd.DataFrame(synthetic_rows)
    if not synthetic_df.empty:
        augmented_df = pd.concat([base_df, synthetic_df], ignore_index=True)
    else:
        augmented_df = base_df.copy()
    if len(augmented_df) < target_count:
        augmented_df = pd.concat([augmented_df, sample_rows_to_target_count(base_df, target_count=target_count - len(augmented_df), random_state=None if random_state is None else int(random_state) + 7919)], ignore_index=True)
    elif len(augmented_df) > target_count:
        augmented_df = sample_rows_to_target_count(augmented_df, target_count=target_count, random_state=random_state)
    return augmented_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

def resample_training_dataframe(train_df: pd.DataFrame, random_state: int | None = None, input_cols: list[str] | None = None, output_col: str = default_output_col) -> pd.DataFrame:
    if train_df.empty or "specie" not in train_df.columns:
        return train_df.reset_index(drop=True).copy()
    species_counts = train_df["specie"].astype(str).value_counts()
    if species_counts.empty:
        return train_df.reset_index(drop=True).copy()
    target_count = int(species_counts.max())
    feature_cols = [col for col in (input_cols or default_input_cols) if col in train_df.columns]
    sampled_parts: list[pd.DataFrame] = []
    for group_idx, (_, specie_df) in enumerate(train_df.groupby("specie", sort=False, dropna=False)):
        specie_df = specie_df.copy().reset_index(drop=True)
        specie_random_state = None if random_state is None else int(random_state) + group_idx * 1000
        sampled_parts.append(cluster_conditional_smoter_species_dataframe(specie_df, target_count=target_count, feature_cols=feature_cols, output_col=output_col, random_state=specie_random_state))
    return pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)

def build_llmsr_bundle(full_df: pd.DataFrame, selected_rpb_types: list[str] | tuple[str, ...] | None = None, selected_species: list[str] | tuple[str, ...] | None = None, validation_ratio: float = 0.1, test_ratio: float = 0.1, random_state: int | None = None, input_cols: list[str] = default_input_cols, output_col: str = default_output_col) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filtered_df = filter_modeling_dataframe(full_df, selected_rpb_types=selected_rpb_types, selected_species=selected_species)
    train_df, validation_df, test_df = split_modeling_dataframe(filtered_df, validation_ratio=validation_ratio, test_ratio=test_ratio, random_state=random_state, input_cols=input_cols, output_col=output_col)
    train_df = resample_training_dataframe(train_df, random_state=random_state, input_cols=input_cols, output_col=output_col)
    selected_rpb = normalize_selection(selected_rpb_types, default_rpb_types, "RPB types")
    selected_species_list = normalize_selection(selected_species, default_species, "species")
    os.environ["LLMSR_MULTI_SPECIES_PROMPT"] = "1" if len(selected_species_list) > 1 else "0"
    full_clean_df = full_df.loc[finite_numeric_mask(full_df, input_cols=input_cols, output_col=output_col)].copy()
    reports = OrderedDict()
    excluded_rpb = [name for name in default_rpb_types if name not in selected_rpb]
    for rpb_name in excluded_rpb:
        report_df = full_clean_df.loc[full_clean_df["RPB-type"] == rpb_name].copy()
        if not report_df.empty:
            reports[rpb_name.lower()] = build_split_dataset(report_df, input_cols=input_cols, output_col=output_col)
    bundle = {"train": build_split_dataset(train_df, input_cols=input_cols, output_col=output_col), "validation": build_split_dataset(validation_df, input_cols=input_cols, output_col=output_col) if not validation_df.empty else None, "reports": reports, "metadata": {"selected_rpb_types": selected_rpb, "selected_species": selected_species_list, "validation_ratio": float(validation_ratio), "test_ratio": float(test_ratio), "random_state": None if random_state is None else int(random_state), "split_strategy": "species_first", "train_sampling_method": "cluster_conditional_smoter"}}
    return {"bundle": bundle}, filtered_df.reset_index(drop=True), train_df, validation_df, test_df

def summarize_llmsr_bundle(llmsr_inputs: dict, selected_df: pd.DataFrame, train_df: pd.DataFrame, validation_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    bundle = llmsr_inputs["bundle"]
    rows = [
        {
            "split": "selected_total",
            "n_samples": int(len(selected_df)),
            "rpb_types": ", ".join(sorted(selected_df["RPB-type"].astype(str).unique())),
            "species": ", ".join(sorted(selected_df["specie"].astype(str).unique())),
        },
        {
            "split": "train",
            "n_samples": int(bundle["train"]["n_samples"]),
            "rpb_types": ", ".join(sorted(train_df["RPB-type"].astype(str).unique())),
            "species": ", ".join(sorted(train_df["specie"].astype(str).unique())),
        },
        {
            "split": "validation",
            "n_samples": int(bundle["validation"]["n_samples"]) if bundle["validation"] else 0,
            "rpb_types": ", ".join(sorted(validation_df["RPB-type"].astype(str).unique())) if not validation_df.empty else "",
            "species": ", ".join(sorted(validation_df["specie"].astype(str).unique())) if not validation_df.empty else "",
        },
        {
            "split": "test",
            "n_samples": int(len(test_df)),
            "rpb_types": ", ".join(sorted(test_df["RPB-type"].astype(str).unique())) if not test_df.empty else "",
            "species": ", ".join(sorted(test_df["specie"].astype(str).unique())) if not test_df.empty else "",
        },
    ]
    for name, report in bundle["reports"].items():
        rows.append(
            {
                "split": name,
                "n_samples": int(report["n_samples"]),
                "rpb_types": "",
                "species": "",
            }
        )
    return pd.DataFrame(rows)


def normalize_chat_completions_url(api_base_url: str) -> str:
    api_base_url = (api_base_url or "").strip().rstrip("/")
    if api_base_url.endswith("/chat/completions"):
        return api_base_url
    return api_base_url + "/chat/completions"

def configure_llmsr_api_retry(enable_retry: bool = True, max_retries: int = 3, retry_sleep_s: float = 1.0) -> None:
    if not enable_retry:
        max_retries = 1
        retry_sleep_s = 0.0
    os.environ["LLMSR_API_MAX_RETRIES"] = str(int(max_retries))
    os.environ["LLMSR_API_RETRY_SLEEP_S"] = str(float(retry_sleep_s))

def configure_llmsr_generation(max_output_tokens: int = 4096, request_timeout_s: float = 30.0, warn_missing_return: bool = True, llm_temperature: float = 0.0, reject_duplicate_skeletons: bool = True, duplicate_retry_limit: int = 2) -> None:
    os.environ["LLMSR_MAX_OUTPUT_TOKENS"] = str(int(max_output_tokens))
    os.environ["LLMSR_REQUEST_TIMEOUT_S"] = str(float(request_timeout_s))
    os.environ["LLMSR_WARN_MISSING_RETURN"] = "1" if warn_missing_return else "0"
    os.environ["LLMSR_LLM_TEMPERATURE"] = str(float(llm_temperature))
    os.environ["LLMSR_REJECT_DUPLICATE_SKELETONS"] = "1" if reject_duplicate_skeletons else "0"
    os.environ["LLMSR_DUPLICATE_RETRY_LIMIT"] = str(int(duplicate_retry_limit))

def configure_llmsr_evaluation(max_nparams: int = 12, optimizer_maxiter: int = 200, eval_timeout_s: float | None = None, single_eval_timeout_s: float | None = None) -> None:
    os.environ["LLMSR_MAX_NPARAMS"] = str(int(max_nparams))
    os.environ["LLMSR_OPTIMIZER_MAXITER"] = str(int(optimizer_maxiter))
    if eval_timeout_s is None:
        eval_timeout_s = single_eval_timeout_s
    if eval_timeout_s is None:
        os.environ.pop("LLMSR_EVAL_TIMEOUT_S", None)
        os.environ.pop("LLMSR_SINGLE_EVAL_TIMEOUT_S", None)
    else:
        os.environ["LLMSR_EVAL_TIMEOUT_S"] = str(float(eval_timeout_s))
        os.environ["LLMSR_SINGLE_EVAL_TIMEOUT_S"] = str(float(eval_timeout_s))

def make_default_log_dir(spec_path: str, root_dir: str = "logs") -> str:
    stem = Path(spec_path).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "llmsr"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(Path(root_dir) / f"{safe_stem}_{timestamp}")

def render_specification_text(template_path: str, input_cols: list[str] = default_input_cols, output_col: str = default_output_col, selected_species: list[str] | tuple[str, ...] | None = None) -> str:
    normalized_inputs = [str(col).strip() for col in input_cols if str(col).strip()]
    normalized_output = str(output_col).strip()
    if not normalized_inputs:
        raise ValueError("At least one symbolic-regression input column must be selected.")
    if not normalized_output:
        raise ValueError("A symbolic-regression output column must be selected.")
    if len(set(normalized_inputs)) != len(normalized_inputs):
        raise ValueError("Duplicate symbolic-regression input columns are not allowed.")
    if normalized_output in normalized_inputs:
        raise ValueError("The output column must not also appear in the input columns.")
    selected_cols = normalized_inputs + [normalized_output]
    unknown = sorted(set(selected_cols) - set(default_model_cols))
    if unknown:
        raise ValueError(f"Unsupported symbolic-regression columns: {unknown}. Allowed columns: {default_model_cols}")
    invalid = [col for col in selected_cols if not col.isidentifier()]
    if invalid:
        raise ValueError(f"Selected columns are not valid Python identifiers: {invalid}")
    template_text = Path(template_path).read_text(encoding="utf-8")
    selected_species_list = normalize_selection(selected_species, default_species, "species")
    os.environ["LLMSR_MULTI_SPECIES_PROMPT"] = "1" if len(selected_species_list) > 1 else "0"
    docstring = render_specification_docstring(normalized_inputs,normalized_output,selected_species=selected_species_list,)
    template_text = re.sub(r'\A""".*?"""\n\n', docstring + "\n\n", template_text, count=1, flags=re.S)
    template_text = re.sub(r"    Re_G, Re_L, Sc_L, We_L, Gr_G, Mr, gamma, E = \(\n(?:        inputs\[:, \d+\],\n)+    \)\n    y_pred = equation\(Re_G, Re_L, Sc_L, We_L, Gr_G, Mr, gamma, E, p\)\n",render_evaluate_unpack_block(normalized_inputs),template_text,count=1,)
    template_text = rewrite_equation_functions(template_text, normalized_inputs)
    return template_text

def render_specification_docstring(input_cols: list[str], output_col: str, selected_species: list[str] | tuple[str, ...] | None = None) -> str:
    input_lines = "\n".join(
        f"    {col:<7}: {model_column_prompt_descriptions.get(col, model_column_descriptions.get(col, col))}"
        for col in input_cols
    )
    output_desc = model_column_prompt_descriptions.get(output_col, model_column_descriptions.get(output_col, output_col))
    selected_species_list = normalize_selection(selected_species, default_species, "species")
    multi_species_guidance = ""
    if len(selected_species_list) > 1:
        multi_species_guidance = (
            "       - With roughly 70% preference, do NOT use a simple multiplicative power-law correlation; "
            "only use a pure power-law when it clearly gives a better fit-complexity trade-off.\n"
            "       - This multi-species process is likely too complex to be captured well by a simple multiplicative "
            "power-law alone; actively explore other compact structures when useful.\n"
            "       - In addition to pure power laws, consider compact rational corrections, additive corrections, "
            "saturating factors such as `(1 + a*x**b)`, or log-domain formulations when they improve the trade-off.\n"
        )
    return f'''"""
Symbolic regression for {output_col} correlation in a rotating packed bed (RPB)
for CO2 capture under high-gravity (HiGee) conditions.

Research goal:
    - Build one unified, interpretable {output_col} correlation that is comparable across:
        * devices: cross-flow vs counter-current, different size ratios and geometries
        * solvent systems: NaOH, MEA, DETA, MDEA
    - We use dimensionless groups so that data collected under different operating
      conditions become comparable.

Inputs:
{input_lines}

Output:
    {output_col:<7}: {output_desc}

Prompt guidance / constraints for the LLM:
    1) Chemical engineering plausibility
       - Prefer smooth, monotonic, physically meaningful dependencies (no piecewise rules).
       - Prefer compact expressions (avoid unnecessary nesting and excessive parameters).
       - **If mse < 0.5, treat the accuracy as acceptable and prioritize reducing complexity rather than only chasing a slightly smaller mse.**
       - You do not need to use all available inputs in every formula; use only the variables that materially improve fit or interpretability.
       - Avoid stacking strongly overlapping descriptors unless each one plays a clearly distinct physical role and materially improves the trade-off.
       - In particular, `HiGee`, `Re_omega`, `Gr_G`, and `Fr_L` all partly describe rotation / inertia / high-gravity effects; do not use several of them together unless the structure clearly separates their roles.
       - You may propose materially different compact structures; do not limit yourself to tiny edits of prior formulas.
{multi_species_guidance}    2) Fluid mechanics / mass-transfer correlation style
        - Use the functional forms you deem appropriate for this High-gravity CO2 Capture.
        - Avoid fragile cancellations (e.g., subtracting nearly equal large terms).
        - Avoid singularities and obviously unstable algebra.
Allowed operators / transforms (optional, not mandatory):
    - Basic operators: +, -, *, /
    - Power forms: x**a
    - Smooth transforms: np.sqrt(x), np.log(x), np.exp(x)
    - Prefer compact algebra over deep nesting.

Suggested structural patterns (optional inspiration, not templates):
    - Direct form: {output_col} = f(...)
    - Log form: log({output_col}) = f(...)
    - Multiplicative power-law form: {output_col} = C * product(x_i**a_i)
    - Power-law with one compact correction factor: {output_col} = base * g(...)
    - Rational compact form: {output_col} = numerator(...) / denominator(...)
    - Exponential compact form: {output_col} = exp(f(...))

Short commented style example (optional inspiration, not a template):
    # Hydrodynamic contribution
    hydrodynamics = params[0] + params[1] * np.log(Re_G) + params[2] * np.log(Re_L)
    # Diffusion and chemistry contribution
    transfer = params[3] * np.log(Sc_L) + params[4] * np.log(E)
    log_{output_col} = hydrodynamics + transfer
    return np.exp(log_{output_col})

Output format required (VERY IMPORTANT):
    - Your response MUST be only valid Python code for the BODY of the function `equation(...)`.
    - Do NOT repeat `def equation(...):`.
    - Do NOT output markdown fences like ```.
    - Short inline comments and physically meaningful intermediate variable names are encouraged when they help explain the formula.
    - If helpful, show a short reasoning path inside the code body, such as `hydrodynamics`, `diffusion`, `chemistry`, or `geometry`.
    - Keep the body concise: prefer either one `return ...` line, or at most 6 assignment lines plus one `return`.
    - Every line must be indented with 4 spaces.
    - The last line MUST be a `return ...` that returns a numpy array of predicted {output_col} values.

Implementation notes:
    - Inputs are numpy arrays; use element-wise numpy operations.
    - All selected symbolic-regression variables in this dataset are positive dimensionless numbers.
    - Lower complexity is preferred.
    - The current complexity proxy is:
      C(f) = sum_o w_o * n_o(f) + D(f) + N_const(f)
    - Here, n_o(f) is the count of operator o in the final mathematical expression,
      D(f) is the semantic expression-tree depth, and N_const(f) is the number of
      free fitted constants that actually appear in the formula.
    - Operator weights are:
      add/sub/mul/div = 1; neg = 1; pow/sqrt/inv = 2; exp/log/sin/cos = 3; tanh = 7.
    - Omitting unnecessary variables is encouraged when it improves the Pareto trade-off between fit quality and simplicity.
    - Return one finite numpy array with the same shape as the inputs.
"""'''

def render_evaluate_unpack_block(input_cols: list[str]) -> str:
    if len(input_cols) == 1:
        return (
            f"    {input_cols[0]} = inputs[:, 0]\n"
            f"    y_pred = equation({input_cols[0]}, p)\n"
        )

    lhs = ", ".join(input_cols)
    rhs = "".join(f"        inputs[:, {idx}],\n" for idx, _ in enumerate(input_cols))
    args = ", ".join(input_cols)
    return f"    {lhs} = (\n{rhs}    )\n    y_pred = equation({args}, p)\n"

def has_decorator(node: ast.FunctionDef, module: str, name: str) -> bool:
    for decorator in node.decorator_list:
        attribute = None
        if isinstance(decorator, ast.Attribute):
            attribute = decorator
        elif isinstance(decorator, ast.Call):
            attribute = decorator.func
        if (
            isinstance(attribute, ast.Attribute)
            and isinstance(attribute.value, ast.Name)
            and attribute.value.id == module
            and attribute.attr == name
        ):
            return True
    return False

def rewrite_equation_functions(template_text: str, input_cols: list[str]) -> str:
    selected_inputs = [str(col).strip() for col in input_cols if str(col).strip()]
    if not selected_inputs:
        return template_text
    reference_col = selected_inputs[0]
    tree = ast.parse(template_text)
    lines = template_text.splitlines()
    replacements: list[tuple[int, int, list[str]]] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if not (has_decorator(node, "equation", "evolve") or has_decorator(node, "equation", "seed")):
            continue

        rewritten_node = copy.deepcopy(node)
        original_inputs = [arg.arg for arg in node.args.args if arg.arg != "params"]
        existing_args = {arg.arg: copy.deepcopy(arg) for arg in node.args.args if arg.arg != "params"}
        params_arg = next((copy.deepcopy(arg) for arg in node.args.args if arg.arg == "params"),ast.arg(arg="params"),)
        rewritten_node.args.args = [
            existing_args.get(col, ast.arg(arg=col))
            for col in selected_inputs
        ] + [params_arg]

        insert_idx = 0
        if (
            rewritten_node.body
            and isinstance(rewritten_node.body[0], ast.Expr)
            and isinstance(getattr(rewritten_node.body[0], "value", None), ast.Constant)
            and isinstance(rewritten_node.body[0].value.value, str)
        ):
            insert_idx = 1

        missing_inputs = [col for col in original_inputs if col not in selected_inputs]
        missing_assignments = []
        for missing_col in missing_inputs:
            missing_assignments.append(
                ast.Assign(targets=[ast.Name(id=missing_col, ctx=ast.Store())],value=ast.Call(func=ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()),attr="ones_like",ctx=ast.Load(),),args=[ast.Name(id=reference_col, ctx=ast.Load())],keywords=[ast.keyword(arg="dtype", value=ast.Name(id="float", ctx=ast.Load()))],),)
            )
        rewritten_node.body = (rewritten_node.body[:insert_idx] + missing_assignments + rewritten_node.body[insert_idx:])
        rewritten_node = ast.fix_missing_locations(rewritten_node)
        replacement_lines = ast.unparse(rewritten_node).splitlines()
        start_lineno = min([decorator.lineno for decorator in node.decorator_list], default=node.lineno)
        replacements.append((start_lineno - 1, node.end_lineno - 1, replacement_lines))

    for start_idx, end_idx, replacement_lines in reversed(replacements):
        lines[start_idx : end_idx + 1] = replacement_lines

    rendered = "\n".join(lines)
    if template_text.endswith("\n"):
        rendered += "\n"
    return rendered

def post_chat_completions(url: str, headers: dict, model: str, messages: list[dict], max_output_tokens: int, timeout_s: float) -> requests.Response:
    payload = {"model": model, "messages": messages, "temperature": float(os.environ.get("LLMSR_LLM_TEMPERATURE", "0.0"))}
    payload["max_completion_tokens" if str(model or "").strip().lower().startswith("gpt-5") else "max_tokens"] = int(max_output_tokens)
    return requests.post(url, json=payload, headers=headers, timeout=float(timeout_s))

def api_test_chat_completions(api_key: str, api_base_url: str, model: str, retries: int | None = None, sleep_s: float | None = None, timeout_s: float = 30.0) -> tuple[bool, str]:
    if retries is None:
        retries = int(os.environ.get("LLMSR_API_MAX_RETRIES", "1"))
    if sleep_s is None:
        sleep_s = float(os.environ.get("LLMSR_API_RETRY_SLEEP_S", "0.0"))

    url = normalize_chat_completions_url(api_base_url)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages = [{"role": "user", "content": "Reply with exactly OK."}]

    last_err = ""
    for i in range(1, int(retries) + 1):
        try:
            r = post_chat_completions(
                url=url,
                headers=headers,
                model=model,
                messages=messages,
                max_output_tokens=160,
                timeout_s=timeout_s,
            )
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}: {(r.text or '')[:300]}"
            data = r.json()
            _ = data["choices"][0]["message"]["content"]
            return True, "OK"
        except Exception as e:
            last_err = repr(e)
            if i < retries:
                time.sleep(float(sleep_s))
            else:
                return False, last_err

    return False, last_err


def ensure_llmsr_on_syspath(llmsr_repo_dir: str | None = None) -> Path:
    repo = Path(llmsr_repo_dir) if llmsr_repo_dir else (Path(__file__).resolve().parent / "LLM-SR")
    repo = repo.resolve()
    if not repo.exists():
        raise FileNotFoundError(f"LLM-SR dir not found: {str(repo)}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo

ensure_llmsr_on_syspath()

from llmsr import config as llmsr_config  # noqa: E402
from llmsr import evaluator as llmsr_evaluator  # noqa: E402
from llmsr import pipeline as llmsr_pipeline  # noqa: E402
from llmsr import sampler as llmsr_sampler  # noqa: E402

def extract_body_from_response(sample: str) -> str:
    if not sample:
        return ""

    lines = sample.splitlines()

    # Strip markdown code fences anywhere in the response.
    cleaned = []
    for line in lines:
        if line.strip().startswith("```"):
            continue
        cleaned.append(line)
    lines = cleaned

    # Prefer extracting the body after a function header, but accept body-only responses.
    def_lineno = None
    for lineno, line in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(", line):
            def_lineno = lineno
            break

    body_lines = lines[def_lineno + 1 :] if def_lineno is not None else lines

    # Drop leading blank lines.
    while body_lines and not body_lines[0].strip():
        body_lines = body_lines[1:]

    # Ensure the body is indented so it can be parsed under a fake header.
    fixed = []
    for line in body_lines:
        if not line.strip():
            fixed.append("")
            continue
        if line.startswith("    ") or line.startswith("\t"):
            fixed.append(line)
        else:
            fixed.append("    " + line.lstrip())

    return "\n".join(fixed).rstrip() + "\n"

def canonicalize_equation_body(body: str) -> str:
    body = str(body or "")
    cleaned_lines = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned_lines.append(line.rstrip())
    cleaned_body = "\n".join(cleaned_lines).strip()
    if not cleaned_body:
        return ""

    try:
        wrapped = "def candidate(params):\n" + "\n".join(f"    {line}" for line in cleaned_body.splitlines())
        module = ast.parse(wrapped)

        class SkeletonNormalizer(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, (int, float, complex)):
                    return ast.copy_location(ast.Constant(value=0), node)
                return self.generic_visit(node)

            def visit_Subscript(self, node):
                node = self.generic_visit(node)
                if isinstance(node.value, ast.Name) and node.value.id == "params":
                    return ast.copy_location(ast.Subscript(value=ast.Name(id="params", ctx=ast.Load()),slice=ast.Constant(value=0),ctx=node.ctx,),node,)
                return node

        normalized = SkeletonNormalizer().visit(module)
        ast.fix_missing_locations(normalized)
        return ast.dump(normalized, annotate_fields=False, include_attributes=False)
    except Exception:
        compact = re.sub(r"params\s*\[\s*\d+\s*\]", "params[0]", cleaned_body)
        compact = re.sub(r"(?m)#.*$", "", compact)
        compact = re.sub(r"\s+", " ", compact).strip()
        compact = re.sub(r"(?<![A-Za-z0-9_])(?:\d+\.\d*|\d+|\.\d+)(?:[eE][+-]?\d+)?", "0", compact)
        return compact

class OpenAICompatibleLLM(llmsr_sampler.LLM):
    printed_api_info: bool = False
    seen_structure_signatures: set[str] = set()

    def __init__(self, samples_per_prompt: int, trim: bool = True) -> None:
        super().__init__(samples_per_prompt)
        self.instruction_prompt = ""
        self.trim = trim

    @classmethod
    def reset_tracking(cls) -> None:
        cls.printed_api_info = False
        cls.seen_structure_signatures = set()

    def draw_samples(self, prompt: str, config: llmsr_config.Config):
        if not config.use_api:
            raise ValueError("OpenAICompatibleLLM requires config.use_api=True.")

        api_key = os.environ.get("API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("Missing env var: API_KEY")

        base_url = os.environ.get("API_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        if base_url.endswith("/chat/completions"):
            url = base_url
        else:
            url = base_url + "/chat/completions"

        if not self.__class__.printed_api_info:
            print(f"[LLM-SR] API endpoint: {url}")
            print(f"[LLM-SR] API model   : {config.api_model}")
            self.__class__.printed_api_info = True

        full_prompt = "\n".join([self.instruction_prompt, prompt]).strip()
        headers = {"Authorization": f"Bearer {api_key}","Content-Type": "application/json",}

        max_retries = int(os.environ.get("LLMSR_API_MAX_RETRIES", "3"))
        retry_sleep_s = float(os.environ.get("LLMSR_API_RETRY_SLEEP_S", "1.0"))
        max_output_tokens = int(os.environ.get("LLMSR_MAX_OUTPUT_TOKENS", "4096"))
        request_timeout_s = float(os.environ.get("LLMSR_REQUEST_TIMEOUT_S", "30.0"))
        warn_missing_return = os.environ.get("LLMSR_WARN_MISSING_RETURN", "1") == "1"
        reject_duplicate_skeletons = os.environ.get("LLMSR_REJECT_DUPLICATE_SKELETONS", "1") == "1"
        duplicate_retry_limit = int(os.environ.get("LLMSR_DUPLICATE_RETRY_LIMIT", "2"))

        all_samples = []
        batch_structure_signatures: set[str] = set()
        for _ in range(self._samples_per_prompt):
            duplicate_attempts = 0
            duplicate_feedback = ""
            total_attempts = max_retries + max(0, duplicate_retry_limit)
            for attempt in range(1, total_attempts + 1):
                try:
                    request_prompt = full_prompt
                    if duplicate_feedback:
                        request_prompt = f"{full_prompt}\n\n{duplicate_feedback}"
                    messages = [{"role": "user", "content": request_prompt}]
                    resp = post_chat_completions(url=url,headers=headers,model=config.api_model,messages=messages,max_output_tokens=max_output_tokens,timeout_s=request_timeout_s,)
                    if resp.status_code != 200:
                        text = (resp.text or "").strip()
                        raise RuntimeError(f"HTTP {resp.status_code}: {text[:800]}")

                    data = resp.json()
                    try:
                        response = data["choices"][0]["message"]["content"]
                        finish_reason = data["choices"][0].get("finish_reason", None)
                    except Exception as e:
                        raise RuntimeError(
                            f"Unexpected response schema: {json.dumps(data, ensure_ascii=False)[:800]}"
                        ) from e

                    if self.trim:
                        body = extract_body_from_response(response)
                    else:
                        body = response

                    if warn_missing_return and not re.search(r"(?m)^[ \t]*return\b", body or ""):
                        head = (body or "").strip().replace("\n", "\\n")
                        print(
                            f"[LLM-SR] Warning: generated body has no return. "
                            f"finish_reason={finish_reason!r} head={head[:120]!r}"
                        )

                    if reject_duplicate_skeletons:
                        structure_signature = canonicalize_equation_body(body)
                        duplicate_found = (
                            structure_signature
                            and (
                                structure_signature in self.__class__.seen_structure_signatures
                                or structure_signature in batch_structure_signatures
                            )
                        )
                        if duplicate_found and duplicate_attempts < duplicate_retry_limit:
                            duplicate_attempts += 1
                            duplicate_feedback = (
                                "The previous candidate duplicated an existing equation skeleton. "
                                "Please propose a materially different structure with different grouping, "
                                "operator choices, or variable usage."
                            )
                            continue
                        if duplicate_found and duplicate_attempts >= duplicate_retry_limit:
                            print(
                                f"[LLM-SR] Warning: duplicate skeleton accepted after {duplicate_attempts} retries. "
                                "Consider increasing temperature or retry limits if you want more diversity."
                            )
                        if structure_signature:
                            self.__class__.seen_structure_signatures.add(structure_signature)
                            batch_structure_signatures.add(structure_signature)

                    all_samples.append(body)
                    break
                except Exception as e:
                    if attempt >= total_attempts:
                        raise RuntimeError(
                            f"LLM-SR API request failed after {total_attempts} attempts. url={url!r}, model={config.api_model!r}. "
                            f"Last error: {e!r}"
                        ) from e
                    time.sleep(retry_sleep_s)
        return all_samples

def run_llmsr_api(specification: str,llmsr_inputs: dict,api_model: str,log_dir: str,max_sample_nums: int = 200,max_wall_time_seconds: float | None = None,samples_per_prompt: int = 4,evaluate_timeout_seconds: int | None = None,num_samplers: int = 1,num_evaluators: int = 1,functions_per_prompt: int = 2,num_islands: int = 10,reset_period_seconds: int = 4 * 60 * 60,cluster_sampling_temperature_init: float = 0.1,cluster_sampling_temperature_period: int = 30_000,api_key_env: str = "API_KEY",api_base_url_env: str = "API_BASE_URL",) -> None:
    if not os.environ.get(api_key_env):
        raise EnvironmentError(f"Missing env var: {api_key_env}")

    experience_buffer = llmsr_config.ExperienceBufferConfig(functions_per_prompt=functions_per_prompt,num_islands=num_islands,reset_period=reset_period_seconds,cluster_sampling_temperature_init=cluster_sampling_temperature_init,cluster_sampling_temperature_period=cluster_sampling_temperature_period,)
    class_config = llmsr_config.ClassConfig(llm_class=OpenAICompatibleLLM,sandbox_class=llmsr_evaluator.LocalSandbox,)
    cfg = llmsr_config.Config(experience_buffer=experience_buffer,num_samplers=num_samplers,num_evaluators=num_evaluators,use_api=True,api_model=api_model,samples_per_prompt=samples_per_prompt,evaluate_timeout_seconds=evaluate_timeout_seconds,max_wall_time_seconds=max_wall_time_seconds,)
    llmsr_sampler.Sampler.reset_global_state()
    OpenAICompatibleLLM.reset_tracking()
    llmsr_pipeline.main(specification=specification,inputs=llmsr_inputs,config=cfg,max_sample_nums=max_sample_nums,class_config=class_config,log_dir=log_dir,)


def load_sample_logs(log_dir: str, sample_order_range: str | tuple[int, int] | list[int] | None = None) -> pd.DataFrame:
    sample_file_key = lambda path: (int(match.group(1)), path.name) if (match := re.search(r"samples_(\d+)\.json$", path.name)) else (10**12, path.name)
    log_path = Path(log_dir)
    sample_files = sorted(log_path.glob("samples_*.json"), key=sample_file_key)
    if not sample_files and (log_path / "samples").exists():
        sample_files = sorted((log_path / "samples").glob("samples_*.json"), key=sample_file_key)
    if not sample_files:
        return pd.DataFrame()

    records = []
    for path in sample_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data["path"] = str(path)
        records.append(data)

    if not records:
        return pd.DataFrame()

    samples_df = pd.DataFrame(records)
    if "sample_order" in samples_df.columns:
        samples_df = samples_df.sort_values("sample_order", kind="stable").reset_index(drop=True)
    if samples_df.empty or "sample_order" not in samples_df.columns:
        return samples_df
    start, end = None, None
    if isinstance(sample_order_range, str):
        text = sample_order_range.strip().lower()
        if text not in {"", "all"}:
            match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", text)
            if not match:
                raise ValueError("sample_order_range must be 'all' or like '10-50'.")
            start, end = int(match.group(1)), int(match.group(2))
    elif isinstance(sample_order_range, (tuple, list)) and len(sample_order_range) == 2:
        start = None if sample_order_range[0] is None else int(sample_order_range[0])
        end = None if sample_order_range[1] is None else int(sample_order_range[1])
    elif sample_order_range is not None:
        raise ValueError("sample_order_range must be None, 'all', 'start-end', or a 2-item tuple/list.")
    if start is not None and end is not None and start > end:
        start, end = end, start
    if start is None and end is None:
        return samples_df
    sample_orders = pd.to_numeric(samples_df["sample_order"], errors="coerce")
    mask = pd.Series(True, index=samples_df.index)
    if start is not None:
        mask &= sample_orders >= start
    if end is not None:
        mask &= sample_orders <= end
    return samples_df.loc[mask].reset_index(drop=True)

def summarize_run_logs(log_dir: str, sample_order_range: str | tuple[int, int] | list[int] | None = None, save_json: bool = True, output_name: str = "run_summary.json") -> dict:
    log_path = Path(log_dir)
    samples_df = load_sample_logs(log_dir, sample_order_range=sample_order_range)
    if samples_df.empty:
        summary = {
            "log_dir": str(log_dir),
            "sample_order_range": sample_order_range if sample_order_range is not None else "all",
            "n_samples_total": 0,
            "n_scored_samples": 0,
            "n_unscored_samples": 0,
            "total_sample_time_s": 0.0,
            "total_evaluate_time_s": 0.0,
            "total_recorded_time_s": 0.0,
            "best_train_sample_order": None,
            "best_train_mse": None,
            "best_train_objective": None,
            "best_validation_sample_order": None,
            "best_validation_mse": None,
            "best_validation_objective": None,
            "global_pareto_front_sample_orders": [],
            "samples": [],
        }
        if save_json and log_path.exists():
            log_path.joinpath(output_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    scored_mask = samples_df["mse"].notna() if "mse" in samples_df.columns else pd.Series(False, index=samples_df.index)
    sample_time_sum = pd.to_numeric(samples_df.get("sample_time"), errors="coerce").fillna(0.0).sum()
    evaluate_time_sum = pd.to_numeric(samples_df.get("evaluate_time"), errors="coerce").fillna(0.0).sum()
    samples_df = samples_df.assign(train_objective=samples_df.apply(lambda row: logged_objective_value(row, split="train"), axis=1),validation_objective=samples_df.apply(lambda row: logged_objective_value(row, split="validation"), axis=1),)
    best_train = None
    train_scored_mask = samples_df["train_objective"].notna() & samples_df["complexity"].notna()
    if train_scored_mask.any():
        best_train_row = samples_df.loc[train_scored_mask].sort_values(["train_objective", "complexity"], kind="stable").iloc[0]
        best_train = {
            "sample_order": int(best_train_row["sample_order"]) if pd.notna(best_train_row.get("sample_order")) else None,
            "objective_value": float(best_train_row["train_objective"]),
            "mse": float(best_train_row["mse"]),
            "rmse": float(best_train_row["rmse"]) if pd.notna(best_train_row.get("rmse")) else None,
            "r2": float(best_train_row["r2"]) if pd.notna(best_train_row.get("r2")) else None,
            "complexity": float(best_train_row["complexity"]) if pd.notna(best_train_row.get("complexity")) else None,
            "formula": best_train_row.get("formula"),
        }

    validation_records = []
    for _, row in samples_df.iterrows():
        objective_value = row.get("validation_objective")
        metrics = row.get("metrics")
        if objective_value is not None and pd.notna(objective_value) and isinstance(metrics, dict):
            validation_metrics = metrics.get("validation")
            if isinstance(validation_metrics, dict) and validation_metrics.get("mse") is not None:
                validation_records.append(
                    {
                        "sample_order": row.get("sample_order"),
                        "objective_value": float(objective_value),
                        "mse": float(validation_metrics["mse"]),
                        "rmse": float(validation_metrics["rmse"]) if validation_metrics.get("rmse") is not None else None,
                        "r2": float(validation_metrics["r2"]) if validation_metrics.get("r2") is not None else None,
                        "complexity": float(row["complexity"]) if pd.notna(row.get("complexity")) else None,
                        "formula": row.get("formula"),
                    }
                )
    best_validation = None
    if validation_records:
        validation_df = pd.DataFrame(validation_records).sort_values(["objective_value", "complexity"], kind="stable")
        best_validation_row = validation_df.iloc[0]
        best_validation = {
            "sample_order": int(best_validation_row["sample_order"]) if pd.notna(best_validation_row.get("sample_order")) else None,
            "objective_value": float(best_validation_row["objective_value"]),
            "mse": float(best_validation_row["mse"]),
            "rmse": float(best_validation_row["rmse"]) if pd.notna(best_validation_row.get("rmse")) else None,
            "r2": float(best_validation_row["r2"]) if pd.notna(best_validation_row.get("r2")) else None,
            "complexity": float(best_validation_row["complexity"]) if pd.notna(best_validation_row.get("complexity")) else None,
            "formula": best_validation_row.get("formula"),
        }

    pareto_df = recompute_sample_pareto(log_dir, per_island=False, split="train")
    pareto_front_orders = []
    if not pareto_df.empty:
        pareto_front_orders = (pareto_df.loc[pareto_df["final_pareto_rank"] == 0, "sample_order"].dropna().astype(int).sort_values(kind="stable").tolist())

    summary = {
        "log_dir": str(log_dir),
        "sample_order_range": sample_order_range if sample_order_range is not None else "all",
        "n_samples_total": int(len(samples_df)),
        "n_scored_samples": int(scored_mask.sum()),
        "n_unscored_samples": int((~scored_mask).sum()),
        "total_sample_time_s": float(sample_time_sum),
        "total_evaluate_time_s": float(evaluate_time_sum),
        "total_recorded_time_s": float(sample_time_sum + evaluate_time_sum),
        "best_train_sample_order": None if best_train is None else best_train["sample_order"],
        "best_train_mse": None if best_train is None else best_train["mse"],
        "best_train_objective": None if best_train is None else best_train["objective_value"],
        "best_validation_sample_order": None if best_validation is None else best_validation["sample_order"],
        "best_validation_mse": None if best_validation is None else best_validation["mse"],
        "best_validation_objective": None if best_validation is None else best_validation["objective_value"],
        "global_pareto_front_sample_orders": pareto_front_orders,
        "best_train": best_train,
        "best_validation": best_validation,
        "samples": samples_df.to_dict(orient="records"),
    }

    if save_json and log_path.exists():
        log_path.joinpath(output_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary

def pareto_front_indices(objectives: list[tuple[float, float]]) -> list[list[int]]:
    remaining = list(range(len(objectives)))
    fronts: list[list[int]] = []
    while remaining:
        front = []
        for idx in remaining:
            left = objectives[idx]
            dominated = any(
                (
                    objectives[other_idx][0] <= left[0]
                    and objectives[other_idx][1] <= left[1]
                    and (
                        objectives[other_idx][0] < left[0]
                        or objectives[other_idx][1] < left[1]
                    )
                )
                for other_idx in remaining
                if other_idx != idx
            )
            if not dominated:
                front.append(idx)
        fronts.append(front)
        front_set = set(front)
        remaining = [idx for idx in remaining if idx not in front_set]
    return fronts

def crowding_distance(objectives: list[tuple[float, float]], front: list[int]) -> dict[int, float]:
    if not front:
        return {}

    distances = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            distances[idx] = float("inf")
        return distances

    for axis in (0, 1):
        sorted_front = sorted(front, key=lambda idx: objectives[idx][axis])
        distances[sorted_front[0]] = float("inf")
        distances[sorted_front[-1]] = float("inf")
        min_value = objectives[sorted_front[0]][axis]
        max_value = objectives[sorted_front[-1]][axis]
        scale = max_value - min_value
        if scale <= 0:
            continue

        for pos in range(1, len(sorted_front) - 1):
            idx = sorted_front[pos]
            if np.isinf(distances[idx]):
                continue
            prev_value = objectives[sorted_front[pos - 1]][axis]
            next_value = objectives[sorted_front[pos + 1]][axis]
            distances[idx] += (next_value - prev_value) / scale

    return distances

def logged_objective_value(row: pd.Series | dict, split: str = "train") -> float | None:
    split = str(split).strip().lower()

    if isinstance(row, pd.Series):
        row = row.to_dict()

    metrics = row.get("metrics", {}) if isinstance(row, dict) else {}
    split_metrics = metrics.get(split) if isinstance(metrics, dict) else None
    if not isinstance(split_metrics, dict):
        split_metrics = {}

    value = split_metrics.get("mse")
    if value is None and isinstance(row, dict):
        value = row.get("mse")

    if value is None or pd.isna(value):
        return None
    return float(value)

def logged_split_metric(row: pd.Series | dict, split: str, key: str) -> float | None:
    row = row.to_dict() if isinstance(row, pd.Series) else row
    metrics = row.get("metrics", {}) if isinstance(row, dict) else {}
    split_metrics = metrics.get(split) if isinstance(metrics, dict) else None
    value = split_metrics.get(key) if isinstance(split_metrics, dict) else row.get(key)
    return float(value) if value is not None and pd.notna(value) else None

def print_llmsr_front_row(row: pd.Series | dict, split: str) -> None:
    row = row.to_dict() if isinstance(row, pd.Series) else row
    train_mse, train_rmse, train_r2 = logged_split_metric(row, "train", "mse"), logged_split_metric(row, "train", "rmse"), logged_split_metric(row, "train", "r2")
    validation_mse, validation_rmse, validation_r2 = logged_split_metric(row, "validation", "mse"), logged_split_metric(row, "validation", "rmse"), logged_split_metric(row, "validation", "r2")
    print(f"[sample {int(row['sample_order'])}] train mse={train_mse:.6g} rmse={train_rmse:.6g} r2={train_r2:.6g}")
    if validation_mse is not None:
        print(f"[sample {int(row['sample_order'])}] validation mse={validation_mse:.6g} rmse={validation_rmse:.6g} r2={validation_r2:.6g}")
    print(f"[sample {int(row['sample_order'])}] {split} objective={float(row[f'{split}_objective']):.6g}")
    print(f"[sample {int(row['sample_order'])}] complexity={int(row['complexity'])}")
    print(f"formula: {row['formula']}")

def recompute_sample_pareto(log_dir: str, per_island: bool = False, sample_order_range: str | tuple[int, int] | list[int] | None = None, split: str = "train") -> pd.DataFrame:
    samples_df = load_sample_logs(log_dir, sample_order_range=sample_order_range)
    if samples_df.empty:
        return pd.DataFrame()

    objective_values = samples_df.apply(
        lambda row: logged_objective_value(row, split=split),
        axis=1,
    )
    samples_df = samples_df.assign(objective_value=pd.to_numeric(objective_values, errors="coerce"))
    samples_df = samples_df.loc[samples_df["objective_value"].notna() & samples_df["complexity"].notna()].copy()
    if samples_df.empty:
        return pd.DataFrame()
    records_df = samples_df.loc[:, ["sample_order", "path", "objective_value", "complexity", "island_id", "formula"]].copy()
    records_df["objective_value"] = records_df["objective_value"].astype(float)
    records_df["complexity"] = records_df["complexity"].astype(float)
    group_cols = ["island_id"] if per_island else []
    results = []

    grouped = [((None,), records_df)] if not group_cols else records_df.groupby(group_cols, dropna=False, sort=False)
    for group_key, group_df in grouped:
        objectives = list(zip(group_df["objective_value"].tolist(), group_df["complexity"].tolist()))
        fronts = pareto_front_indices(objectives)
        rank_map = {}
        crowding_map = {}
        for rank, front in enumerate(fronts):
            for idx in front:
                rank_map[idx] = rank
            crowding_map.update(crowding_distance(objectives, front))

        group_df = group_df.copy()
        group_df["final_pareto_rank"] = [rank_map[idx] for idx in range(len(group_df))]
        group_df["final_crowding_distance"] = [crowding_map[idx] for idx in range(len(group_df))]
        group_df["pareto_scope"] = "per_island" if per_island else "global"
        group_df["objective_split"] = split
        results.append(group_df)

    return pd.concat(results, ignore_index=True).sort_values("sample_order", kind="stable").reset_index(drop=True)
