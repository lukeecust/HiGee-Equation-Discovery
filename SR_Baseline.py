# -*- coding: utf-8 -*-
from __future__ import annotations

import inspect
import re
import subprocess
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, implicit_multiplication_application, parse_expr, standard_transformations

import SR_LLM_Analysis as sr_analysis


def make_safe_feature_names(feature_names: list[str]) -> tuple[list[str], dict[str, str], dict[str, str]]:
    sympy_reserved_names = set(sp.__dict__)
    safe_names = []
    original_to_safe = {}
    safe_to_original = {}
    used_names = set()
    for original_name in feature_names:
        safe_name = re.sub(r"[^0-9A-Za-z_]", "_", original_name)
        if not safe_name or safe_name[0].isdigit():
            safe_name = f"x_{safe_name}"
        if safe_name in sympy_reserved_names:
            safe_name = f"{safe_name}_var"
        base_name = safe_name
        suffix = 1
        while safe_name in used_names or safe_name in sympy_reserved_names:
            safe_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(safe_name)
        safe_names.append(safe_name)
        original_to_safe[original_name] = safe_name
        safe_to_original[safe_name] = original_name
    return safe_names, original_to_safe, safe_to_original


def prepare_baseline_data(input_path, dimensionless_sheet, raw_sheet, selected_rpb_types, selected_species, selected_input_cols, selected_output_col, validation_ratio, test_ratio, random_state=None):
    import SR_LLM as sr_llm_module

    selected_df = sr_llm_module.filter_modeling_dataframe(sr_llm_module.load_modeling_dataframe(excel_path=input_path, dimensionless_sheet=dimensionless_sheet, raw_sheet=raw_sheet), selected_rpb_types=selected_rpb_types, selected_species=selected_species)
    train_df, validation_df, test_df = sr_llm_module.split_modeling_dataframe(selected_df, validation_ratio=validation_ratio, test_ratio=test_ratio, random_state=random_state, input_cols=selected_input_cols, output_col=selected_output_col)
    safe_input_cols, original_to_safe, safe_to_original = make_safe_feature_names(selected_input_cols)
    return SimpleNamespace(
        selected_df=selected_df,
        train_df=train_df,
        validation_df=validation_df,
        test_df=test_df,
        x_train=train_df[selected_input_cols].to_numpy(dtype=float),
        y_train=train_df[selected_output_col].to_numpy(dtype=float),
        x_validation=validation_df[selected_input_cols].to_numpy(dtype=float),
        y_validation=validation_df[selected_output_col].to_numpy(dtype=float),
        x_test=test_df[selected_input_cols].to_numpy(dtype=float),
        y_test=test_df[selected_output_col].to_numpy(dtype=float),
        safe_input_cols=safe_input_cols,
        original_to_safe=original_to_safe,
        safe_to_original=safe_to_original,
    )


def rename_formula_variables(formula_text, name_mapping: dict[str, str]) -> str:
    renamed_text = str(formula_text)
    expanded_mapping = dict(name_mapping)
    for source_name, target_name in list(name_mapping.items()):
        compact_source_name = str(source_name).replace("_", "")
        if compact_source_name and compact_source_name != source_name:
            expanded_mapping.setdefault(compact_source_name, target_name)
    for source_name, target_name in sorted(expanded_mapping.items(), key=lambda item: len(item[0]), reverse=True):
        renamed_text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(source_name)}(?![A-Za-z0-9_])", target_name, renamed_text)
    return renamed_text


def shorten_formula(formula_text, max_chars=160) -> str:
    text = str(formula_text).replace("\n", " ").strip()
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def run_with_heartbeat(target, label, interval_s=30, progress_callback=None):
    state = {"error": None, "traceback": None, "result": None}

    # Keep the main thread free for heartbeat logs.
    def runner():
        try:
            state["result"] = target()
        except Exception as exc:
            state["error"] = exc
            state["traceback"] = traceback.format_exc()

    thread = threading.Thread(target=runner, daemon=True)
    start_time = time.time()
    print(f"[{label}] started")
    thread.start()
    while thread.is_alive():
        thread.join(timeout=interval_s)
        if thread.is_alive():
            elapsed_s = time.time() - start_time
            message = f"[{label}] elapsed={elapsed_s:.1f}s"
            if progress_callback is not None:
                try:
                    extra = progress_callback()
                except Exception as exc:
                    extra = f"progress unavailable: {exc}"
                if extra:
                    message += f" | {extra}"
            print(message)
    elapsed_s = time.time() - start_time
    if state["error"] is not None:
        raise RuntimeError(f"{label} failed:\n{state['traceback']}") from state["error"]
    print(f"[{label}] finished in {elapsed_s:.1f}s")
    return state["result"], elapsed_s


def monitor_subprocess_with_grace(process, label, time_budget_s, grace_period_s=0, interval_s=30, progress_callback=None):
    start_time = time.time()
    entered_grace = False
    stopped_by_timeout = False
    forced_kill = False
    terminate_requested = False
    while True:
        try:
            process.wait(timeout=interval_s)
            break
        except subprocess.TimeoutExpired:
            elapsed_s = time.time() - start_time
            extra = None
            if progress_callback is not None:
                try:
                    extra = progress_callback()
                except Exception as exc:
                    extra = f"progress unavailable: {exc}"
            print(f"[{label}] elapsed={elapsed_s:.1f}s | pid={process.pid}" + (f" | {extra}" if extra else ""))
            if not terminate_requested and elapsed_s >= time_budget_s:
                entered_grace = True
                terminate_requested = True
                stopped_by_timeout = True
                print(f"[{label}] reached time budget ({time_budget_s:.0f}s). Sending terminate() and allowing grace period ({grace_period_s:.0f}s).")
                process.terminate()
            if terminate_requested and elapsed_s >= time_budget_s + grace_period_s:
                try:
                    process.wait(timeout=min(10, max(3, grace_period_s or 3)))
                except subprocess.TimeoutExpired:
                    forced_kill = True
                    print(f"[{label}] terminate did not finish in time. Forcing kill...")
                    process.kill()
                    process.wait()
                break
    return {
        "elapsed_s": float(time.time() - start_time),
        "entered_grace": bool(entered_grace),
        "stopped_by_timeout": bool(stopped_by_timeout),
        "forced_kill": bool(forced_kill),
        "terminate_requested": bool(terminate_requested),
        "returncode": process.returncode,
    }


def find_latest_hof_file(search_root, after_timestamp=None):
    search_root = Path(search_root)
    if not search_root.exists():
        return None
    candidates = sorted(search_root.glob("**/hall_of_fame.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if after_timestamp is None:
        return candidates[0] if candidates else None
    for candidate in candidates:
        if candidate.stat().st_mtime >= after_timestamp:
            return candidate
    return None


def read_pysr_progress(hof_path):
    hof_path = Path(hof_path)
    if not hof_path.exists() or hof_path.stat().st_size == 0:
        return None
    try:
        hof_df = pd.read_csv(hof_path)
    except Exception:
        return None
    if hof_df.empty:
        return None
    lower_to_original = {str(col).strip().lower(): col for col in hof_df.columns}
    loss_col = lower_to_original.get("loss")
    equation_col = lower_to_original.get("equation")
    complexity_col = lower_to_original.get("complexity")
    if loss_col is None or equation_col is None:
        return {"n_equations": int(len(hof_df)), "loss": None, "equation": None, "complexity": None, "columns": list(hof_df.columns)}
    last_row = hof_df.iloc[-1]
    return {
        "n_equations": int(len(hof_df)),
        "loss": float(last_row[loss_col]),
        "equation": str(last_row[equation_col]),
        "complexity": int(last_row[complexity_col]) if complexity_col is not None else None,
        "columns": list(hof_df.columns),
    }


def pysr_progress_message(search_root, after_timestamp=None) -> str:
    hof_path = find_latest_hof_file(search_root, after_timestamp=after_timestamp)
    if hof_path is None:
        return "waiting for hall_of_fame.csv"
    progress = read_pysr_progress(hof_path)
    if progress is None:
        return f"tracking={hof_path.parent.name} | hall_of_fame.csv created"
    if progress.get("loss") is None:
        return f"tracking={hof_path.parent.name} | equations={progress['n_equations']} | columns={progress.get('columns')}"
    complexity_text = progress.get("complexity")
    complexity_text = f" | complexity={complexity_text}" if complexity_text is not None else ""
    return f"tracking={hof_path.parent.name} | equations={progress['n_equations']} | best_loss={progress['loss']:.6g}{complexity_text} | eq={shorten_formula(progress['equation'])}"


def load_pysr_candidates_from_hof(hof_path, safe_to_original, selected_input_cols, x_train, y_train, x_validation, y_validation):
    hof_df = pd.read_csv(Path(hof_path))
    lower_to_original = {str(col).strip().lower(): col for col in hof_df.columns}
    formula_col = lower_to_original.get("sympy_format") or lower_to_original.get("equation")
    loss_col = lower_to_original.get("loss")
    complexity_col = lower_to_original.get("complexity")
    candidate_records = []
    for idx, row in enumerate(hof_df.itertuples(index=False), start=1):
        row_dict = row._asdict()
        formula_safe = str(row_dict.get(formula_col, "")).strip()
        if not formula_safe:
            continue
        formula = rename_formula_variables(formula_safe, safe_to_original)
        try:
            predictor, _, _ = formula_text_to_callable(formula, selected_input_cols)
            train_pred = predictor(x_train)
            validation_pred = predictor(x_validation)
            complexity_info = analyze_formula_complexity(formula, selected_input_cols)
            train_metrics = sr_analysis.regression_metrics(y_train, train_pred)
            validation_metrics = sr_analysis.regression_metrics(y_validation, validation_pred)
        except Exception:
            continue
        candidate_records.append(
            {
                "candidate_id": idx,
                "formula": formula,
                "train_mse": float(train_metrics["mse"]),
                "train_rmse": float(train_metrics["rmse"]),
                "train_r2": float(train_metrics["r2"]),
                "validation_mse": float(validation_metrics["mse"]),
                "validation_rmse": float(validation_metrics["rmse"]),
                "validation_r2": float(validation_metrics["r2"]),
                "complexity": int(complexity_info["complexity"]),
                "complexity_details": complexity_info["details"],
                "reported_loss": float(row_dict.get(loss_col)) if loss_col is not None and pd.notna(row_dict.get(loss_col)) else None,
                "reported_complexity": int(row_dict.get(complexity_col)) if complexity_col is not None and pd.notna(row_dict.get(complexity_col)) else None,
            }
        )
    return candidate_records


def filter_supported_kwargs(cls, kwargs):
    try:
        parameters = inspect.signature(cls).parameters
        return {key: value for key, value in kwargs.items() if key in parameters}
    except Exception:
        return {}


def patch_operon_fit_least_squares(operon_sklearn_module) -> None:
    if getattr(operon_sklearn_module.op.FitLeastSquares, "llmsr_operon_compat", False):
        return
    operon_fit_least_squares = operon_sklearn_module.op.FitLeastSquares
    def fit_least_squares_contiguous(y_pred, y_true):
        return operon_fit_least_squares(np.array(y_pred, dtype=np.float64, order="C", copy=True).reshape(-1), np.array(y_true, dtype=np.float64, order="C", copy=True).reshape(-1))
    fit_least_squares_contiguous.llmsr_operon_compat = True
    operon_sklearn_module.op.FitLeastSquares = fit_least_squares_contiguous


def try_get_formula(model_obj) -> str:
    # Ignore default object repr strings.
    def looks_like_object_repr(text):
        text = str(text).strip()
        return text.startswith("<") and text.endswith(">") and " object at " in text
    # Recursively search common formula fields and methods.
    def extract_formula_like(obj, seen_ids=None):
        seen_ids = set() if seen_ids is None else seen_ids
        if obj is None or id(obj) in seen_ids:
            return None
        seen_ids.add(id(obj))
        if isinstance(obj, str):
            return None if looks_like_object_repr(obj) else obj
        if isinstance(obj, dict):
            for key in ["formula", "expression", "model_string", "string", "equation", "infix", "model", "tree", "program"]:
                if key in obj:
                    extracted = extract_formula_like(obj[key], seen_ids)
                    if extracted:
                        return extracted
            for value in obj.values():
                extracted = extract_formula_like(value, seen_ids)
                if extracted:
                    return extracted
            return None
        if isinstance(obj, (list, tuple)):
            for value in obj:
                extracted = extract_formula_like(value, seen_ids)
                if extracted:
                    return extracted
            return None
        for method_name in ["get_model_string", "get_formula", "to_string", "ToString", "format", "Format", "infix", "InfixString"]:
            if hasattr(obj, method_name):
                try:
                    extracted = extract_formula_like(getattr(obj, method_name)(), seen_ids)
                    if extracted:
                        return extracted
                except Exception:
                    pass
        for attr_name in ["formula", "expression", "model_string", "string", "equation", "infix", "model", "tree", "program", "pareto_front_"]:
            if hasattr(obj, attr_name):
                try:
                    extracted = extract_formula_like(getattr(obj, attr_name), seen_ids)
                    if extracted:
                        return extracted
                except Exception:
                    pass
        if hasattr(obj, "sympify"):
            try:
                sympy_obj = obj.sympify(signif=6)
                return str(sympy_obj.as_expr()) if hasattr(sympy_obj, "as_expr") else str(sympy_obj)
            except Exception:
                pass
        text = str(obj)
        return None if looks_like_object_repr(text) else text
    extracted = extract_formula_like(model_obj)
    return extracted if extracted else str(model_obj)


def analyze_formula_complexity(formula_text, variable_names: list[str]) -> dict:
    return sr_analysis.analyze_formula_complexity(formula_text, variable_names=variable_names)

def simplify_literal_zero_products(expr):
    if getattr(expr, "is_Mul", False) and any(getattr(arg, "is_number", False) and bool(getattr(arg, "is_zero", False)) for arg in expr.args):
        return sp.Integer(0)
    if not getattr(expr, "args", ()):
        return expr
    simplified_args = [simplify_literal_zero_products(arg) for arg in expr.args]
    try:
        return expr.func(*simplified_args, evaluate=False)
    except TypeError:
        return expr.func(*simplified_args)

def formula_text_to_callable(formula_text, variable_names: list[str], output_name="Sh"):
    mode, rhs = sr_analysis.split_formula_text(formula_text, output_name=output_name)
    local_dict = {name: sp.Symbol(name) for name in variable_names}
    _, original_to_safe, _ = make_safe_feature_names(variable_names)
    for idx, original_name in enumerate(variable_names):
        symbol = local_dict[original_name]
        safe_name = original_to_safe[original_name]
        local_dict.setdefault(safe_name, symbol)
        local_dict.setdefault(f"X_{idx}", symbol)
        local_dict.setdefault(f"X{idx}", symbol)
        compact_original_name = str(original_name).replace("_", "")
        compact_safe_name = str(safe_name).replace("_", "")
        if compact_original_name and compact_original_name != original_name:
            local_dict.setdefault(compact_original_name, symbol)
        if compact_safe_name and compact_safe_name != safe_name:
            local_dict.setdefault(compact_safe_name, symbol)
    local_dict.update(
        {
            "sqrt": sp.sqrt,
            "log": sp.log,
            "exp": sp.exp,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "tanh": sp.tanh,
            "Abs": sp.Abs,
            "abs": sp.Abs,
            "Max": sp.Max,
            "Min": sp.Min,
            "max": sp.Max,
            "min": sp.Min,
            "add": lambda a, b: a + b,
            "multiply": lambda a, b: a * b,
            "sub": lambda a, b: a - b,
            "subtract": lambda a, b: a - b,
            "div": lambda a, b: a / b,
            "divide": lambda a, b: a / b,
            "inv": lambda x: 1 / x,
            "inverse": lambda x: 1 / x,
            "squared": lambda x: x**2,
            "n2": lambda x: x**2,
            "neg": lambda x: -x,
        }
    )
    expr = sp.simplify(simplify_literal_zero_products(parse_expr(rhs, local_dict=local_dict, transformations=standard_transformations + (implicit_multiplication_application, convert_xor), evaluate=False)))
    func = sp.lambdify([local_dict[name] for name in variable_names], expr, modules="numpy")

    # Direct formulas return Sh; log formulas return exp(logSh).
    def predict(x_data):
        x_data = np.asarray(x_data, dtype=float)
        values = np.asarray(func(*[x_data[:, idx] for idx in range(x_data.shape[1])]), dtype=float).reshape(-1)
        if values.size == 1 and x_data.shape[0] != 1:
            values = np.full(x_data.shape[0], float(values[0]))
        return np.exp(values) if mode == "log" else values
    return predict, expr, mode


def pareto_front_indices(objectives):
    remaining = list(range(len(objectives)))
    fronts = []
    while remaining:
        front = []
        for idx in remaining:
            left = objectives[idx]
            dominated = any(objectives[other_idx][0] <= left[0] and objectives[other_idx][1] <= left[1] and (objectives[other_idx][0] < left[0] or objectives[other_idx][1] < left[1]) for other_idx in remaining if other_idx != idx)
            if not dominated:
                front.append(idx)
        fronts.append(front)
        remaining = [idx for idx in remaining if idx not in set(front)]
    return fronts


def crowding_distance(objectives, front):
    if not front:
        return {}
    distances = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    for axis in (0, 1):
        sorted_front = sorted(front, key=lambda idx: objectives[idx][axis])
        distances[sorted_front[0]] = float("inf")
        distances[sorted_front[-1]] = float("inf")
        scale = objectives[sorted_front[-1]][axis] - objectives[sorted_front[0]][axis]
        if scale <= 0:
            continue
        for pos in range(1, len(sorted_front) - 1):
            idx = sorted_front[pos]
            if not np.isinf(distances[idx]):
                distances[idx] += (objectives[sorted_front[pos + 1]][axis] - objectives[sorted_front[pos - 1]][axis]) / scale
    return distances


def annotate_pareto_front(candidate_df: pd.DataFrame, mse_col="train_mse", complexity_col="complexity") -> pd.DataFrame:
    if candidate_df.empty:
        return candidate_df.copy()
    candidate_df = candidate_df.copy().reset_index(drop=True)
    objectives = list(zip(candidate_df[mse_col].astype(float).tolist(), candidate_df[complexity_col].astype(float).tolist()))
    fronts = pareto_front_indices(objectives)
    rank_map = {}
    crowding_map = {}
    for rank, front in enumerate(fronts):
        rank_map.update({idx: rank for idx in front})
        crowding_map.update(crowding_distance(objectives, front))
    candidate_df["pareto_rank"] = [rank_map[idx] for idx in range(len(candidate_df))]
    candidate_df["crowding_distance"] = [crowding_map[idx] for idx in range(len(candidate_df))]
    return candidate_df.sort_values(["pareto_rank", complexity_col, mse_col, "candidate_id"], kind="stable").reset_index(drop=True)


def baseline_pareto_summary(result: dict, selected_candidate_id: int | None = None) -> dict:
    candidate_df = result["candidate_df"].copy()
    train_front_df = annotate_pareto_front(candidate_df, mse_col="train_mse", complexity_col="complexity").query("pareto_rank == 0").copy().sort_values(["complexity", "train_mse", "candidate_id"], kind="stable")
    validation_front_df = annotate_pareto_front(candidate_df, mse_col="validation_mse", complexity_col="complexity").query("pareto_rank == 0").copy().sort_values(["complexity", "validation_mse", "candidate_id"], kind="stable")
    selected_candidate_id = result["recommended_candidate_id"] if selected_candidate_id is None else selected_candidate_id
    selected_row = candidate_df.loc[candidate_df["candidate_id"] == selected_candidate_id].iloc[[0]].copy()
    return {"result": result, "candidate_df": candidate_df, "train_front_df": train_front_df, "validation_front_df": validation_front_df, "selected_candidate_id": int(selected_candidate_id), "selected_row": selected_row}


def print_baseline_pareto_summary(summary: dict):
    result = summary["result"]
    print(f"Baseline                    : {result['name']}")
    print(f"Elapsed (s)                 : {result['elapsed_s']:.3f}")
    print(f"Candidates                  : {len(summary['candidate_df'])}")
    print(f"Train Pareto front size     : {len(summary['train_front_df'])}")
    print(f"Validation Pareto front size: {len(summary['validation_front_df'])}")
    print(f"Recommended cand.           : {result['recommended_candidate_id']}")
    print(f"Selected cand.              : {summary['selected_candidate_id']}")
    for line in result.get("extra_lines", []):
        print(line)
    for split, front_df in [("train", summary["train_front_df"]), ("validation", summary["validation_front_df"])]:
        print()
        print(f"Pareto-optimal solutions ({split}): {len(front_df)}")
        for _, row in front_df.iterrows():
            print(f"[candidate {int(row['candidate_id'])}] train mse={row['train_mse']:.6g} rmse={row['train_rmse']:.6g} r2={row['train_r2']:.6g}")
            print(f"[candidate {int(row['candidate_id'])}] validation mse={row['validation_mse']:.6g} rmse={row['validation_rmse']:.6g} r2={row['validation_r2']:.6g}")
            print(f"[candidate {int(row['candidate_id'])}] complexity={int(row['complexity'])}")
            print(f"formula: {row['formula']}")
            print("-" * 100)


def register_baseline_result(name: str, candidate_df: pd.DataFrame, elapsed_s: float, extra_lines=None) -> dict:
    candidate_df = candidate_df.copy()
    raw_candidate_count = int(len(candidate_df))
    finite_mask = np.isfinite(candidate_df["train_mse"].astype(float).to_numpy()) & np.isfinite(candidate_df["validation_mse"].astype(float).to_numpy()) & np.isfinite(candidate_df["complexity"].astype(float).to_numpy())
    candidate_df = candidate_df.loc[finite_mask].drop_duplicates(subset=["formula"], keep="first").reset_index(drop=True)
    candidate_df = candidate_df.sort_values(["train_mse", "complexity", "candidate_id"], kind="stable").reset_index(drop=True)
    annotated_df = annotate_pareto_front(candidate_df)
    front_df = annotated_df.loc[annotated_df["pareto_rank"] == 0].copy()
    recommended_candidate_id = int(front_df.sort_values(["validation_mse", "complexity", "candidate_id"], kind="stable").iloc[0]["candidate_id"])
    unknown_counter = Counter()
    if "complexity_details" in annotated_df.columns:
        for details in annotated_df["complexity_details"]:
            if isinstance(details, dict):
                unknown_counter.update(details.get("unknown_calls", {}) or {})
    return {"name": name, "candidate_df": annotated_df, "pareto_df": front_df, "elapsed_s": float(elapsed_s), "recommended_candidate_id": recommended_candidate_id, "extra_lines": list(extra_lines or []), "raw_candidate_count": raw_candidate_count, "unique_valid_candidate_count": int(len(annotated_df)), "unknown_operators": dict(unknown_counter)}


def evaluate_baseline_candidate_on_test(result: dict, x_test, y_test, selected_input_cols: list[str], selected_output_col: str, candidate_id: int | None = None) -> dict:
    candidate_id = int(result["recommended_candidate_id"] if candidate_id is None else candidate_id)
    chosen_row = result["candidate_df"].loc[result["candidate_df"]["candidate_id"] == candidate_id].iloc[0]
    predictor, _, formula_mode = formula_text_to_callable(chosen_row["formula"], selected_input_cols, selected_output_col)
    test_metrics = sr_analysis.regression_metrics(y_test, predictor(x_test))
    return {"baseline_name": result["name"], "candidate_id": candidate_id, "test_metrics": test_metrics, "row": chosen_row.to_dict(), "formula_mode": formula_mode}


def evaluate_operon_candidate_on_test(result: dict, operon_model, operon_front, x_test, y_test, candidate_id: int | None = None) -> dict:
    candidate_id = int(result["recommended_candidate_id"] if candidate_id is None else candidate_id)
    chosen_row = result["candidate_df"].loc[result["candidate_df"]["candidate_id"] == candidate_id].iloc[0]
    tree = list(operon_front)[candidate_id - 1].get("tree")
    y_pred = np.asarray(operon_model.evaluate_model(tree, np.ascontiguousarray(x_test, dtype=np.float64)), dtype=float).reshape(-1)
    return {"baseline_name": result["name"], "candidate_id": candidate_id, "test_metrics": sr_analysis.regression_metrics(y_test, y_pred), "row": chosen_row.to_dict(), "formula_mode": "operon_tree"}


def print_baseline_test_result(test_result: dict):
    chosen_row = test_result["row"]
    test_metrics = test_result["test_metrics"]
    print(f"Baseline   : {test_result['baseline_name']}")
    print(f"Candidate  : {test_result['candidate_id']}")
    print(f"Train      : mse={chosen_row['train_mse']:.6g} | rmse={chosen_row['train_rmse']:.6g} | r2={chosen_row['train_r2']:.6g}")
    print(f"Validation : mse={chosen_row['validation_mse']:.6g} | rmse={chosen_row['validation_rmse']:.6g} | r2={chosen_row['validation_r2']:.6g}")
    print(f"Test       : mse={test_metrics['mse']:.6g} | rmse={test_metrics['rmse']:.6g} | r2={test_metrics['r2']:.6g}")
    print(f"Complexity : {int(chosen_row['complexity'])}")
    print(f"Formula    : {chosen_row['formula']}")
