# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import math
import re
from collections import Counter
import numpy as np
import pandas as pd
import sympy as sp
from sklearn.base import BaseEstimator, RegressorMixin
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sympy.parsing.sympy_parser import convert_xor, implicit_multiplication_application, parse_expr, standard_transformations
from Properties import Density, Diffusion_Coefficient, Dimensionless_Numbers, Henry_Cofficient, Paper_Equations, Rate_Constant, Surface_Tension, Viscosity


complexity_weights = {"add": 1, "sub": 1, "mul": 1, "div": 1, "neg": 1, "pow": 2, "sqrt": 2, "inv": 2, "abs": 2, "max": 2, "min": 2, "linear": 2, "exp": 3, "log": 3, "sin": 3, "cos": 3, "tan": 3, "gaussian": 5, "tanh": 7, "where": 2, "len": 0}

def split_formula_text(formula_text, output_name: str = "Sh") -> tuple[str, str]:
    text = str(formula_text).strip().replace("np.", "")
    if "=" in text:
        lhs, rhs = text.split("=", 1)
        lhs = lhs.strip().replace(" ", "")
        rhs = rhs.strip()
    else:
        lhs = str(output_name)
        rhs = text
    normalized_lhs = lhs.lower()
    normalized_output = str(output_name).lower()
    if normalized_lhs in {f"log({normalized_output})", f"ln({normalized_output})"}:
        return "log", rhs
    return "direct", rhs

def make_safe_name(name: str) -> str:
    safe_name = re.sub(r"[^0-9A-Za-z_]", "_", str(name))
    if not safe_name or safe_name[0].isdigit():
        safe_name = f"x_{safe_name}"
    return safe_name

def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    mse = float(mean_squared_error(y_true, y_pred))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "r2": float(r2_score(y_true, y_pred))}

def regression_metrics_with_mae(y_true, y_pred) -> dict[str, float]:
    metrics = regression_metrics(y_true, y_pred)
    metrics["mae"] = float(mean_absolute_error(np.asarray(y_true, dtype=float).reshape(-1), np.asarray(y_pred, dtype=float).reshape(-1)))
    return metrics

def build_parse_locals(variable_names: list[str] | None) -> dict[str, object]:
    local_dict: dict[str, object] = {}
    variable_names = [str(name) for name in (variable_names or [])]
    for idx, original_name in enumerate(variable_names):
        symbol = sp.Symbol(original_name)
        local_dict.setdefault(original_name, symbol)
        safe_name = make_safe_name(original_name)
        local_dict.setdefault(safe_name, symbol)
        compact_original = original_name.replace("_", "")
        if compact_original and compact_original != original_name:
            local_dict.setdefault(compact_original, symbol)
        compact_safe = safe_name.replace("_", "")
        if compact_safe and compact_safe != safe_name:
            local_dict.setdefault(compact_safe, symbol)
        local_dict.setdefault(f"X_{idx}", symbol)
        local_dict.setdefault(f"X{idx}", symbol)

    local_dict.update(
        {
            "sqrt": sp.sqrt,
            "exp": sp.exp,
            "log": sp.log,
            "log1p": lambda value: sp.log(1 + value),
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "tanh": sp.tanh,
            "abs": sp.Abs,
            "Abs": sp.Abs,
            "max": sp.Max,
            "min": sp.Min,
            "Max": sp.Max,
            "Min": sp.Min,
            "maximum": sp.Max,
            "minimum": sp.Min,
            "clip": sp.Function("clip"),
            "where": sp.Function("where"),
            "isfinite": sp.Function("isfinite"),
            "ones_like": sp.Function("ones_like"),
            "zeros_like": sp.Function("zeros_like"),
            "pow": sp.Pow,
            "power": sp.Pow,
            "inv": sp.Function("inv"),
            "inverse": sp.Function("inverse"),
            "reciprocal": sp.Function("reciprocal"),
            "linear": sp.Function("linear"),
            "gaussian": sp.Function("gaussian"),
            "squared": sp.Function("squared"),
            "n2": sp.Function("n2"),
        }
    )
    return local_dict

def get_call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))
    return None

def param_index(node: ast.Subscript) -> int | None:
    index_node = node.slice
    if isinstance(index_node, ast.Constant) and isinstance(index_node.value, int):
        return index_node.value
    return None

def literal_number(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = literal_number(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return literal_number(node.operand)
    return None

def semantic_depth(node: ast.AST | None) -> int:
    if node is None:
        return 0
    if isinstance(node, (ast.Name, ast.Constant)):
        return 1
    if isinstance(node, ast.Subscript):
        return 1
    if isinstance(node, ast.UnaryOp):
        return 1 + semantic_depth(node.operand)
    if isinstance(node, ast.BinOp):
        return 1 + max(semantic_depth(node.left), semantic_depth(node.right))
    if isinstance(node, ast.Call):
        arg_depths = [semantic_depth(arg) for arg in node.args]
        return 1 + (max(arg_depths) if arg_depths else 0)
    child_depths = [semantic_depth(child) for child in ast.iter_child_nodes(node)]
    return max(child_depths, default=1)

class ComplexityVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.operator_counts = Counter()
        self.numeric_constants = 0
        self.param_indices: set[int] = set()
        self.unknown_calls = Counter()
        self.skip_node_ids: set[int] = set()

    def mark_skipped(self, node: ast.AST | None) -> None:
        if node is None:
            return
        self.skip_node_ids.add(id(node))
        for child in ast.iter_child_nodes(node):
            self.mark_skipped(child)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Div) and literal_number(node.left) == 1.0:
            self.operator_counts["inv"] += 1
            self.mark_skipped(node.left)
        elif isinstance(node.op, ast.Add):
            self.operator_counts["add"] += 1
        elif isinstance(node.op, ast.Sub):
            self.operator_counts["sub"] += 1
        elif isinstance(node.op, ast.Mult):
            self.operator_counts["mul"] += 1
        elif isinstance(node.op, ast.Div):
            self.operator_counts["div"] += 1
        elif isinstance(node.op, ast.Pow):
            exponent = literal_number(node.right)
            if exponent == 0.5:
                self.operator_counts["sqrt"] += 1
                self.mark_skipped(node.right)
            elif exponent == -1.0:
                self.operator_counts["inv"] += 1
                self.mark_skipped(node.right)
            else:
                self.operator_counts["pow"] += 1
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if id(node) in self.skip_node_ids:
            return
        if isinstance(node.op, ast.USub) and literal_number(node) is None:
            self.operator_counts["neg"] += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        call_name = get_call_name(node.func)
        if call_name in {"sqrt", "np.sqrt"}:
            self.operator_counts["sqrt"] += 1
        elif call_name in {"pow", "power", "np.power"}:
            exponent = literal_number(node.args[1]) if len(node.args) >= 2 else None
            if exponent == 0.5:
                self.operator_counts["sqrt"] += 1
                self.mark_skipped(node.args[1])
            elif exponent == -1.0:
                self.operator_counts["inv"] += 1
                self.mark_skipped(node.args[1])
            else:
                self.operator_counts["pow"] += 1
        elif call_name in {"exp", "np.exp"}:
            self.operator_counts["exp"] += 1
        elif call_name in {"logaddexp", "np.logaddexp"}:
            self.operator_counts["log"] += 1
            self.operator_counts["add"] += 1
            self.operator_counts["exp"] += 2
        elif call_name in {"log", "np.log", "log1p", "np.log1p"}:
            self.operator_counts["log"] += 1
        elif call_name in {"sin", "np.sin"}:
            self.operator_counts["sin"] += 1
        elif call_name in {"cos", "np.cos"}:
            self.operator_counts["cos"] += 1
        elif call_name in {"tan", "np.tan"}:
            self.operator_counts["tan"] += 1
        elif call_name in {"tanh", "np.tanh"}:
            self.operator_counts["tanh"] += 1
        elif call_name in {"abs", "np.abs", "Abs"}:
            self.operator_counts["abs"] += 1
        elif call_name in {"inv", "inverse", "reciprocal", "np.reciprocal"}:
            self.operator_counts["inv"] += 1
        elif call_name in {"squared", "n2"}:
            self.operator_counts["pow"] += 1
        elif call_name in {"linear"}:
            self.operator_counts["linear"] += 1
        elif call_name in {"gaussian"}:
            self.operator_counts["gaussian"] += 1
        elif call_name in {"len"}:
            self.operator_counts["len"] += 1
        elif call_name in {"max", "np.maximum", "maximum", "Max"}:
            self.operator_counts["max"] += 1
        elif call_name in {"min", "np.minimum", "minimum", "Min"}:
            self.operator_counts["min"] += 1
        elif call_name in {"clip", "np.clip"}:
            self.operator_counts["max"] += 1
            self.operator_counts["min"] += 1
        elif call_name in {"where", "np.where"}:
            self.operator_counts["where"] += 1
        elif call_name in {"isfinite", "np.isfinite"}:
            pass
        elif call_name in {"ones_like", "np.ones_like", "zeros_like", "np.zeros_like"}:
            pass
        elif call_name in {"asarray", "np.asarray"}:
            pass
        else:
            self.unknown_calls[call_name or "<unknown>"] += 1
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.value, ast.Name) and node.value.id == "params":
            idx = param_index(node)
            if idx is not None:
                self.param_indices.add(idx)
                return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if id(node) in self.skip_node_ids:
            return
        if isinstance(node.value, (int, float)):
            self.numeric_constants += 1

def analyze_expression_ast(expr_ast: ast.AST | None) -> dict:
    if expr_ast is None:
        details = {
            "operator_counts": {},
            "n_const": 0,
            "n_param_const": 0,
            "n_numeric_const": 0,
            "depth": 0,
            "weighted_sum": 0,
            "unknown_calls": {},
            "weights": dict(complexity_weights),
        }
        return {"complexity": None, "details": details}

    visitor = ComplexityVisitor()
    visitor.visit(expr_ast)
    weighted_sum = sum(complexity_weights.get(name, 0) * count for name, count in visitor.operator_counts.items())
    n_param_const = len(visitor.param_indices)
    n_numeric_const = int(visitor.numeric_constants)
    n_const = int(n_param_const + n_numeric_const)
    depth = semantic_depth(expr_ast)
    details = {
        "operator_counts": dict(visitor.operator_counts),
        "n_const": n_const,
        "n_param_const": n_param_const,
        "n_numeric_const": n_numeric_const,
        "depth": int(depth),
        "weighted_sum": int(weighted_sum),
        "unknown_calls": dict(visitor.unknown_calls),
        "weights": dict(complexity_weights),
    }
    return {"complexity": int(weighted_sum + n_const + depth), "details": details}

def parse_expression_ast(expr_text: str, variable_names: list[str] | None = None) -> ast.AST:
    cleaned = str(expr_text).strip().replace("np.", "")
    try:
        return ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        sympy_expr = parse_expr(cleaned, local_dict=build_parse_locals(variable_names), transformations=standard_transformations + (implicit_multiplication_application, convert_xor), evaluate=False,)
        normalized = sp.sstr(sympy_expr)
        return ast.parse(normalized, mode="eval").body

def analyze_formula_complexity(formula_text, variable_names: list[str] | None = None, output_name: str = "Sh") -> dict:
    _, rhs = split_formula_text(formula_text, output_name=output_name)
    return analyze_expression_ast(parse_expression_ast(rhs, variable_names=variable_names))

def format_formula_with_params(formula_text, params, function_code: str = "", precision: int = 6) -> str:
    params = np.asarray(params, dtype=float).reshape(-1)

    def number_text(value) -> str:
        text = f"{float(value):.{int(precision)}g}"
        return f"({text})" if text.startswith("-") else text

    def param_value(node: ast.AST):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "params":
            idx = param_index(node)
            if idx is not None and 0 <= idx < len(params):
                return float(params[idx])
        return None

    alias_values = {}
    if function_code:
        function_node = next((node for node in ast.parse(str(function_code)).body if isinstance(node, ast.FunctionDef)), None)
        if function_node is not None:
            for statement in function_node.body:
                if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                    target, value = statement.targets[0], statement.value
                    value_param = param_value(value)
                    if isinstance(target, ast.Name) and value_param is not None:
                        alias_values[target.id] = value_param
                    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts):
                        for target_item, value_item in zip(target.elts, value.elts):
                            value_param = param_value(value_item)
                            if isinstance(target_item, ast.Name) and value_param is not None:
                                alias_values[target_item.id] = value_param

    text = re.sub(r"params\s*\[\s*(\d+)\s*\]", lambda match: number_text(params[int(match.group(1))]) if int(match.group(1)) < len(params) else match.group(0), str(formula_text))
    for name, value in sorted(alias_values.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(rf"\b{re.escape(name)}\b", number_text(value), text)
    return text


def combine_llmsr_splits(train_df: pd.DataFrame, validation_df: pd.DataFrame, test_df: pd.DataFrame, input_cols: list[str]) -> pd.DataFrame:
    source_df = pd.concat([train_df.assign(split="train"), validation_df.assign(split="validation"), test_df.assign(split="test"),], axis=0, ignore_index=True,).copy()
    finite_mask = np.isfinite(source_df[input_cols].to_numpy(dtype=float)).all(axis=1)
    return source_df.loc[finite_mask].reset_index(drop=True)

def build_formula_predictor(equation, params, input_cols: list[str]):
    params = np.asarray(params, dtype=float)
    def predict(x_array) -> np.ndarray:
        x_array = np.asarray(x_array, dtype=float)
        if x_array.ndim != 2 or x_array.shape[1] != len(input_cols):
            raise ValueError(f"Expected X shape (n_samples, {len(input_cols)}), got {x_array.shape}.")
        with np.errstate(all="ignore"):
            y_pred = equation(*[x_array[:, idx] for idx in range(len(input_cols))], params)
        return np.asarray(y_pred, dtype=float).reshape(-1)
    return predict

def evaluate_formula_dataframe(equation, params, df: pd.DataFrame, input_cols: list[str], output_col: str) -> dict:
    x_array = df[input_cols].to_numpy(dtype=float)
    y_true = df[output_col].to_numpy(dtype=float)
    y_pred = np.asarray(equation(*[x_array[:, idx] for idx in range(len(input_cols))], np.asarray(params, dtype=float)), dtype=float).reshape(-1)
    return {"x": x_array, "y_true": y_true, "y_pred": y_pred, "species": df["specie"].astype(str).to_numpy() if "specie" in df.columns else None, "metrics": regression_metrics(y_true, y_pred)}

def summarize_pdp_ale_grid(matrix_name, method, dimension, region, feature_x, feature_y, x_grid, values, y_grid=None) -> dict:
    value_array = np.asarray(values, dtype=float).reshape(-1)
    finite_values = value_array[np.isfinite(value_array)]
    x_array = np.asarray(x_grid, dtype=float).reshape(-1)
    y_array = np.asarray(y_grid, dtype=float).reshape(-1) if y_grid is not None else np.asarray([], dtype=float)
    if finite_values.size == 0:
        raise ValueError(f"No finite {method} values for {matrix_name}: {feature_x}, {feature_y}.")
    return {"matrix": matrix_name, "method": method, "dimension": dimension, "region": region, "feature_x": feature_x, "feature_y": feature_y if feature_y is not None else "", "n_x": int(x_array.size), "n_y": int(y_array.size) if y_grid is not None else 1, "n_values": int(finite_values.size), "x_min": float(np.nanmin(x_array)), "x_max": float(np.nanmax(x_array)), "y_min": float(np.nanmin(y_array)) if y_grid is not None else np.nan, "y_max": float(np.nanmax(y_array)) if y_grid is not None else np.nan, "value_min": float(np.nanmin(finite_values)), "value_q05": float(np.nanquantile(finite_values, 0.05)), "value_median": float(np.nanmedian(finite_values)), "value_q95": float(np.nanquantile(finite_values, 0.95)), "value_max": float(np.nanmax(finite_values)), "value_mean": float(np.nanmean(finite_values)), "value_std": float(np.nanstd(finite_values)), "value_range": float(np.nanmax(finite_values) - np.nanmin(finite_values)), "abs_value_mean": float(np.nanmean(np.abs(finite_values))), "abs_value_max": float(np.nanmax(np.abs(finite_values)))}

def predict_fixed_formula(equation, x_array, params_for_fit):
    x_array = np.asarray(x_array, dtype=float)
    return np.asarray(equation(*[x_array[:, idx] for idx in range(x_array.shape[1])], np.asarray(params_for_fit, dtype=float)), dtype=float).reshape(-1)

def fit_fixed_formula_structure(train_df: pd.DataFrame, input_cols: list[str], output_col: str, equation, initial_params, param_regularization: float = 100.0, param_scale_floor: float = 1.0, optimizer_max_nfev: int = 3000):
    x_train = train_df[input_cols].to_numpy(dtype=float)
    y_train = train_df[output_col].to_numpy(dtype=float)
    initial_params = np.asarray(initial_params, dtype=float)
    p_scale = np.maximum(np.abs(initial_params), float(param_scale_floor))
    y_scale = max(float(np.std(y_train)), 1e-12)
    data_residual = lambda params_for_fit: (predict_fixed_formula(equation, x_train, params_for_fit) - y_train) / y_scale

    def residual(params_for_fit):
        scaled_residual = np.nan_to_num(np.clip(data_residual(params_for_fit), -1e6, 1e6), nan=1e6, posinf=1e6, neginf=-1e6)
        if float(param_regularization) <= 0:
            return scaled_residual
        param_residual = np.sqrt(float(param_regularization)) * (np.asarray(params_for_fit, dtype=float) - initial_params) / p_scale
        return np.concatenate([scaled_residual, param_residual])

    return least_squares(residual, initial_params, max_nfev=int(optimizer_max_nfev), method="trf")

def evaluate_fixed_structure_case(source_df: pd.DataFrame, train_idx, test_idx, input_cols: list[str], output_col: str, equation, initial_params, validation_strategy: str, split_unit: str, order: int, heldout_device: str = "", heldout_ref: str = "", min_test_rows: int = 1, param_regularization: float = 100.0, param_scale_floor: float = 1.0, optimizer_max_nfev: int = 3000) -> dict:
    train_df = source_df.iloc[np.asarray(train_idx, dtype=int)].copy()
    test_df = source_df.iloc[np.asarray(test_idx, dtype=int)].copy()
    if len(test_df) < int(min_test_rows):
        raise ValueError(f"{validation_strategy} {split_unit} order={order}: test rows < {min_test_rows}.")
    fit_result = fit_fixed_formula_structure(train_df, input_cols, output_col, equation, initial_params, param_regularization=param_regularization, param_scale_floor=param_scale_floor, optimizer_max_nfev=optimizer_max_nfev)
    fitted_params = np.asarray(fit_result.x, dtype=float)
    train_metrics = regression_metrics_with_mae(train_df[output_col].to_numpy(dtype=float), predict_fixed_formula(equation, train_df[input_cols].to_numpy(dtype=float), fitted_params))
    test_metrics = regression_metrics_with_mae(test_df[output_col].to_numpy(dtype=float), predict_fixed_formula(equation, test_df[input_cols].to_numpy(dtype=float), fitted_params))
    return {"validation_strategy": validation_strategy, "split_unit": split_unit, "order": int(order), "heldout_device": str(heldout_device), "heldout_ref": str(heldout_ref), "n_train": int(len(train_df)), "n_test": int(len(test_df)), "train_mse": train_metrics["mse"], "train_rmse": train_metrics["rmse"], "train_mae": train_metrics["mae"], "test_mse": test_metrics["mse"], "test_rmse": test_metrics["rmse"], "test_mae": test_metrics["mae"]}

def compute_local_elasticity(predict_fn, feature_df: pd.DataFrame, input_cols: list[str], step: float = 1e-4) -> pd.DataFrame:
    x_base = feature_df[input_cols].to_numpy(dtype=float)
    y_base = predict_fn(x_base)
    result = pd.DataFrame(index=feature_df.index)

    for feature_idx, feature_name in enumerate(input_cols):
        x_plus = x_base.copy()
        x_minus = x_base.copy()
        x0 = x_base[:, feature_idx].copy()

        positive_x = np.isfinite(x0) & (x0 > 0)
        x_plus[positive_x, feature_idx] = x0[positive_x] * np.exp(step)
        x_minus[positive_x, feature_idx] = x0[positive_x] * np.exp(-step)

        additive_step = np.maximum(np.abs(x0[~positive_x]) * step, step)
        x_plus[~positive_x, feature_idx] = x0[~positive_x] + additive_step
        x_minus[~positive_x, feature_idx] = x0[~positive_x] - additive_step

        y_plus = predict_fn(x_plus)
        y_minus = predict_fn(x_minus)
        elasticity = np.full(len(x_base), np.nan, dtype=float)

        log_ok = positive_x & np.isfinite(y_plus) & np.isfinite(y_minus) & (y_plus > 0) & (y_minus > 0)
        elasticity[log_ok] = (np.log(y_plus[log_ok]) - np.log(y_minus[log_ok])) / (2.0 * step)

        fallback_ok = ~log_ok
        denom = x_plus[fallback_ok, feature_idx] - x_minus[fallback_ok, feature_idx]
        valid_fallback = (
            np.isfinite(denom)
            & (denom != 0)
            & np.isfinite(y_plus[fallback_ok])
            & np.isfinite(y_minus[fallback_ok])
            & np.isfinite(y_base[fallback_ok])
            & (y_base[fallback_ok] != 0)
        )
        fallback_values = np.full(np.count_nonzero(fallback_ok), np.nan, dtype=float)
        fallback_values[valid_fallback] = (
            x0[fallback_ok][valid_fallback]
            / y_base[fallback_ok][valid_fallback]
            * (y_plus[fallback_ok][valid_fallback] - y_minus[fallback_ok][valid_fallback])
            / denom[valid_fallback]
        )
        elasticity[fallback_ok] = fallback_values
        result[feature_name] = elasticity

    return result

def summarize_local_elasticity(local_wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    for feature_name in local_wide.columns:
        values = local_wide[feature_name].to_numpy(dtype=float)
        finite_values = values[np.isfinite(values)]
        abs_values = np.abs(finite_values)
        if len(finite_values) == 0:
            records.append(
                {
                    "feature": feature_name,
                    "mean_abs_elasticity": np.nan,
                    "median_abs_elasticity": np.nan,
                    "iqr_abs_elasticity": np.nan,
                    "q05_abs_elasticity": np.nan,
                    "q95_abs_elasticity": np.nan,
                    "signed_mean_elasticity": np.nan,
                    "signed_median_elasticity": np.nan,
                    "positive_ratio": np.nan,
                    "negative_ratio": np.nan,
                    "dominant_sign": "NA",
                    "dominant_sign_ratio": np.nan,
                    "n_valid": 0,
                }
            )
            continue

        q25, q75 = np.nanpercentile(abs_values, [25, 75])
        positive_ratio = float(np.mean(finite_values > 0))
        negative_ratio = float(np.mean(finite_values < 0))
        if positive_ratio > negative_ratio:
            dominant_sign = "positive"
            dominant_sign_ratio = positive_ratio
        elif negative_ratio > positive_ratio:
            dominant_sign = "negative"
            dominant_sign_ratio = negative_ratio
        else:
            dominant_sign = "tie"
            dominant_sign_ratio = positive_ratio
        records.append(
            {
                "feature": feature_name,
                "mean_abs_elasticity": float(np.nanmean(abs_values)),
                "median_abs_elasticity": float(np.nanmedian(abs_values)),
                "iqr_abs_elasticity": float(q75 - q25),
                "q05_abs_elasticity": float(np.nanpercentile(abs_values, 5)),
                "q95_abs_elasticity": float(np.nanpercentile(abs_values, 95)),
                "signed_mean_elasticity": float(np.nanmean(finite_values)),
                "signed_median_elasticity": float(np.nanmedian(finite_values)),
                "positive_ratio": positive_ratio,
                "negative_ratio": negative_ratio,
                "dominant_sign": dominant_sign,
                "dominant_sign_ratio": dominant_sign_ratio,
                "n_valid": int(len(finite_values)),
            }
        )

    summary_df = pd.DataFrame(records).sort_values("median_abs_elasticity", ascending=False).reset_index(drop=True)
    long_df = local_wide.reset_index(names="sample_index").melt(id_vars="sample_index",var_name="feature",value_name="elasticity",)
    long_df["abs_elasticity"] = np.abs(long_df["elasticity"].astype(float))
    return summary_df, long_df

class SympyEquationBuildError(ValueError):
    """Raised when a logged LLM-SR function cannot be converted to SymPy."""

def sympy_call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = sympy_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""

def sympy_parse_subscript_index(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Index):  # pragma: no cover - py<3.9 compatibility
        return sympy_parse_subscript_index(node.value)
    raise SympyEquationBuildError(f"Only constant integer params indices are supported; got {ast.dump(node)}")

def is_zero_number(expr: sp.Expr) -> bool:
    return bool(getattr(expr, "is_number", False) and getattr(expr, "is_zero", False))

def ast_to_sympy(node: ast.AST, env: dict[str, sp.Expr], x_symbols: dict[str, sp.Symbol], p_symbols: list[sp.Symbol]) -> sp.Expr:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return sp.Float(node.value) if isinstance(node.value, float) else sp.Integer(node.value)
        raise SympyEquationBuildError(f"Unsupported constant in formula: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in x_symbols:
            return x_symbols[node.id]
        if node.id in {"True", "False"}:
            return sp.true if node.id == "True" else sp.false
        raise SympyEquationBuildError(f"Unsupported name in formula: {node.id}")

    if isinstance(node, ast.Subscript):
        base_name = sympy_call_name(node.value)
        if base_name != "params":
            raise SympyEquationBuildError(f"Only params[i] subscripts are supported; got {ast.dump(node)}")
        idx = sympy_parse_subscript_index(node.slice)
        if idx >= len(p_symbols):
            raise SympyEquationBuildError(f"Formula references params[{idx}], but only {len(p_symbols)} params were requested.")
        return p_symbols[idx]

    if isinstance(node, ast.UnaryOp):
        value = ast_to_sympy(node.operand, env, x_symbols, p_symbols)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise SympyEquationBuildError(f"Unsupported unary operator: {ast.dump(node.op)}")

    if isinstance(node, ast.BinOp):
        left = ast_to_sympy(node.left, env, x_symbols, p_symbols)
        right = ast_to_sympy(node.right, env, x_symbols, p_symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return sp.Integer(0) if is_zero_number(left) or is_zero_number(right) else left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise SympyEquationBuildError(f"Unsupported binary operator: {ast.dump(node.op)}")

    if isinstance(node, ast.Call):
        call_name = sympy_call_name(node.func)
        args = [ast_to_sympy(arg, env, x_symbols, p_symbols) for arg in node.args]
        if call_name in {"np.asarray", "numpy.asarray", "asarray"}:
            if not args:
                raise SympyEquationBuildError("np.asarray call without a value is unsupported.")
            return args[0]
        if call_name in {"np.log1p", "numpy.log1p", "log1p"}:
            return sp.log(1 + args[0])
        if call_name in {"np.log", "numpy.log", "log"}:
            return sp.log(args[0])
        if call_name in {"np.exp", "numpy.exp", "exp"}:
            return sp.exp(args[0])
        if call_name in {"np.sqrt", "numpy.sqrt", "sqrt"}:
            return sp.sqrt(args[0])
        if call_name in {"np.tanh", "numpy.tanh", "tanh"}:
            return sp.tanh(args[0])
        if call_name in {"np.power", "numpy.power", "power"}:
            if len(args) != 2:
                raise SympyEquationBuildError("np.power requires exactly two arguments.")
            return args[0] ** args[1]
        if call_name in {"np.maximum", "numpy.maximum", "maximum", "max"}:
            return sp.Max(*args)
        if call_name in {"np.minimum", "numpy.minimum", "minimum", "min"}:
            return sp.Min(*args)
        if call_name in {"abs", "np.abs", "numpy.abs"}:
            return sp.Abs(args[0])
        raise SympyEquationBuildError(f"Unsupported function call in formula: {call_name}")

    raise SympyEquationBuildError(f"Unsupported formula syntax: {ast.dump(node)}")

def build_selected_equation_sympy(function_code: str, input_cols: list[str], n_params: int) -> tuple[sp.Expr, dict[str, sp.Symbol], list[sp.Symbol]]:
    """Build a SymPy expression from the logged selected LLM-SR equation function."""
    tree = ast.parse(str(function_code))
    function_nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "equation"]
    if not function_nodes:
        raise SympyEquationBuildError("No function definition named 'equation' was found in function_code.")

    function_node = function_nodes[0]
    x_symbols = {name: sp.Symbol(name, positive=True, real=True) for name in input_cols}
    p_symbols = list(sp.symbols(f"p0:{int(n_params)}", real=True))
    env: dict[str, sp.Expr] = dict(x_symbols)

    for statement in function_node.body:
        if isinstance(statement, ast.Assign):
            if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                raise SympyEquationBuildError(f"Only simple assignments are supported; got {ast.dump(statement)}")
            env[statement.targets[0].id] = ast_to_sympy(statement.value, env, x_symbols, p_symbols)
            continue
        if isinstance(statement, ast.Expr):
            # Docstrings and standalone params[i] expressions can be ignored.
            continue
        if isinstance(statement, ast.Return):
            y_expr = ast_to_sympy(statement.value, env, x_symbols, p_symbols)
            return y_expr, x_symbols, p_symbols
        raise SympyEquationBuildError(f"Unsupported statement in equation function: {ast.dump(statement)}")

    raise SympyEquationBuildError("The equation function does not contain a return statement.")

def build_analytic_log_elasticity_expressions(y_expr: sp.Expr, x_symbols: dict[str, sp.Symbol], input_cols: list[str]) -> dict[str, sp.Expr]:
    elasticity_exprs = {}
    for feature_name in input_cols:
        x_symbol = x_symbols[feature_name]
        elasticity_exprs[feature_name] = sp.simplify(x_symbol / y_expr * sp.diff(y_expr, x_symbol))
    return elasticity_exprs

def evaluate_analytic_log_elasticity(elasticity_exprs: dict[str, sp.Expr], x_symbols: dict[str, sp.Symbol], p_symbols: list[sp.Symbol], feature_df: pd.DataFrame, input_cols: list[str], params) -> pd.DataFrame:
    params = np.asarray(params, dtype=float)
    symbol_order = [x_symbols[name] for name in input_cols] + list(p_symbols)
    arg_values = [feature_df[name].to_numpy(dtype=float) for name in input_cols] + [params[idx] for idx in range(len(p_symbols))]
    result = pd.DataFrame(index=feature_df.index)

    for feature_name in input_cols:
        expr = elasticity_exprs[feature_name]
        try:
            fn = sp.lambdify(symbol_order, expr, modules="numpy")
            values = fn(*arg_values)
        except Exception as exc:
            raise SympyEquationBuildError(f"Failed to lambdify/evaluate elasticity for {feature_name}: {expr}") from exc
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            values = np.full(len(feature_df), float(values), dtype=float)
        values = values.reshape(-1)
        if len(values) != len(feature_df):
            raise ValueError(
                f"Analytic elasticity for {feature_name} returned shape {values.shape}; "
                f"expected scalar or length {len(feature_df)}."
            )
        values = np.where(np.isfinite(values), values, np.nan)
        result[feature_name] = values
    return result

class LLMSRFormulaRegressor(RegressorMixin, BaseEstimator):
    """Small sklearn-compatible wrapper around an explicit LLM-SR formula."""

    def __init__(self, predict_fn, input_cols: list[str]):
        self.predict_fn = predict_fn
        self.input_cols = list(input_cols)
        self.feature_names_in_ = np.asarray(self.input_cols, dtype=object)
        self.n_features_in_ = len(self.input_cols)
        self.is_fitted_ = True

    def fit(self, X=None, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def predict(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            x_array = X.loc[:, self.input_cols].to_numpy(dtype=float)
        else:
            x_array = np.asarray(X, dtype=float)
        return self.predict_fn(x_array)


def feature_bounds_from_data(feature_df: pd.DataFrame, input_cols: list[str], low_q: float = 0.02, high_q: float = 0.98) -> dict[str, tuple[float, float]]:
    bounds = {}
    for feature_name in input_cols:
        values = feature_df[feature_name].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(values) == 0:
            bounds[feature_name] = (0.0, 1.0)
            continue
        lo, hi = np.nanquantile(values, [low_q, high_q])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo = float(np.nanmin(values))
            hi = float(np.nanmax(values))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            span = max(abs(float(lo)) if np.isfinite(lo) else 1.0, 1.0)
            lo = float(lo) - 0.05 * span if np.isfinite(lo) else 0.0
            hi = float(hi) + 0.05 * span if np.isfinite(hi) else 1.0
        bounds[feature_name] = (float(lo), float(hi))
    return bounds

def partial_dependence_result_values(result):
    if hasattr(result, "grid_values"):
        grids = result.grid_values
    else:
        grids = result["grid_values"] if "grid_values" in result else result["values"]
    average = result.average if hasattr(result, "average") else result["average"]
    return grids, np.asarray(average, dtype=float)

def compute_1d_pdp_sklearn(estimator, feature_df: pd.DataFrame, feature_name: str, grid_resolution: int = 80, percentiles: tuple[float, float] = (0.02, 0.98)) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.inspection import partial_dependence
    result = partial_dependence(estimator,feature_df,features=[feature_name],feature_names=list(feature_df.columns),percentiles=percentiles,grid_resolution=grid_resolution,kind="average",method="brute",)
    grids, average = partial_dependence_result_values(result)
    values = np.asarray(average.reshape(-1), dtype=float)
    return np.asarray(grids[0], dtype=float), values - np.nanmean(values)

def compute_2d_pdp_sklearn(estimator, feature_df: pd.DataFrame, feature_x: str, feature_y: str, grid_resolution: int = 80, percentiles: tuple[float, float] = (0.02, 0.98)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.inspection import partial_dependence
    idx_x = list(feature_df.columns).index(feature_x)
    idx_y = list(feature_df.columns).index(feature_y)
    result = partial_dependence(estimator,feature_df,features=[(idx_x, idx_y)],feature_names=list(feature_df.columns),percentiles=percentiles,grid_resolution=grid_resolution,kind="average",method="brute",)
    grids, average = partial_dependence_result_values(result)
    x_grid = np.asarray(grids[0], dtype=float)
    y_grid = np.asarray(grids[1], dtype=float)
    surface = np.asarray(average[0], dtype=float)
    if surface.shape == (len(x_grid), len(y_grid)):
        surface = surface.T
    elif surface.shape != (len(y_grid), len(x_grid)):
        raise ValueError(
            f"Unexpected sklearn 2D PDP surface shape {surface.shape}; "
            f"expected {(len(y_grid), len(x_grid))} or {(len(x_grid), len(y_grid))}."
        )
    return x_grid, y_grid, surface - np.nanmean(surface)

def compute_1d_ale_pyale(estimator, feature_df: pd.DataFrame, feature_name: str, grid_size: int = 30) -> tuple[np.ndarray, np.ndarray]:
    from PyALE import ale
    ale_df = ale(X=feature_df,model=estimator,feature=[feature_name],feature_type="continuous",grid_size=grid_size,include_CI=False,plot=False,)
    x_values = np.asarray(ale_df.index.to_numpy(dtype=float), dtype=float)
    effects = np.asarray(ale_df["eff"].to_numpy(dtype=float), dtype=float)
    return x_values, effects - np.nanmean(effects)

def compute_2d_ale_pyale(estimator, feature_df: pd.DataFrame, feature_x: str, feature_y: str, grid_size: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from PyALE import ale
    ale_grid = ale(X=feature_df,model=estimator,feature=[feature_x, feature_y],grid_size=grid_size,impute_empty_cells=True,plot=False,contour=False,)
    x_values = np.asarray(ale_grid.index.to_numpy(dtype=float), dtype=float)
    y_values = np.asarray(ale_grid.columns.to_numpy(dtype=float), dtype=float)
    surface = np.asarray(ale_grid.to_numpy(dtype=float), dtype=float).T
    return x_values, y_values, surface - np.nanmean(surface)

def infer_salib_sampling_spaces(features: list[str], bounds: dict[str, tuple[float, float]], log_ratio_threshold: float = 10.0, force_linear_features: tuple[str, ...] = ("pH",)) -> dict[str, str]:
    spaces = {}
    for feature_name in features:
        lo, hi = bounds[feature_name]
        if (feature_name not in set(force_linear_features) and np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi / lo >= float(log_ratio_threshold)):
            spaces[feature_name] = "log"
        else:
            spaces[feature_name] = "linear"
    return spaces

def salib_problem(features: list[str], bounds: dict[str, tuple[float, float]], sampling_spaces: dict[str, str] | None = None) -> dict:
    sampling_spaces = sampling_spaces or {name: "linear" for name in features}
    problem_bounds = []
    for name in features:
        lo, hi = bounds[name]
        if sampling_spaces.get(name) == "log":
            if lo <= 0 or hi <= 0:
                raise ValueError(f"Log-space SALib sampling requires positive bounds for {name}; got {(lo, hi)}.")
            problem_bounds.append([float(np.log(lo)), float(np.log(hi))])
        else:
            problem_bounds.append([float(lo), float(hi)])
    return {
        "num_vars": len(features),
        "names": list(features),
        "bounds": problem_bounds,
    }

def salib_predict_samples(predict_fn, samples: np.ndarray, features: list[str], base_feature_df: pd.DataFrame, input_cols: list[str], sampling_spaces: dict[str, str] | None = None) -> np.ndarray:
    sampling_spaces = sampling_spaces or {name: "linear" for name in features}
    row_idx = np.arange(len(samples)) % len(base_feature_df)
    x_eval = base_feature_df.iloc[row_idx].loc[:, input_cols].to_numpy(dtype=float).copy()
    for local_idx, feature_name in enumerate(features):
        sampled_values = samples[:, local_idx]
        if sampling_spaces.get(feature_name) == "log":
            sampled_values = np.exp(sampled_values)
        x_eval[:, input_cols.index(feature_name)] = sampled_values
    y_pred = predict_fn(x_eval)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    finite_mask = np.isfinite(y_pred)
    if not finite_mask.all():
        bad_ratio = float(1.0 - np.mean(finite_mask)) if len(y_pred) else 1.0
        raise ValueError(
            f"SALib sampled points produced non-finite predictions for {bad_ratio:.2%} of samples. "
            "Check sampling bounds/log-space settings or formula domain guards."
        )
    return y_pred

def sobol_analysis(predict_fn,feature_df: pd.DataFrame,input_cols: list[str],bounds: dict[str, tuple[float, float]],features: list[str],n_samples: int = 512,random_state: int | None = None,calc_second_order: bool = False,sampling_spaces: dict[str, str] | None = None,) -> pd.DataFrame:
    if not features:
        return pd.DataFrame(columns=["feature", "S1", "S1_conf", "ST", "ST_conf"])
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample
    sampling_spaces = sampling_spaces or infer_salib_sampling_spaces(features, bounds)
    problem = salib_problem(features, bounds, sampling_spaces=sampling_spaces)
    seed = None if random_state is None else int(random_state)
    samples = sobol_sample.sample(problem,N=int(n_samples),calc_second_order=bool(calc_second_order),seed=seed,)
    y_pred = salib_predict_samples(predict_fn, samples, features, feature_df, input_cols, sampling_spaces=sampling_spaces)
    result = sobol_analyze.analyze(problem,y_pred,calc_second_order=bool(calc_second_order),print_to_console=False,seed=seed,)
    sobol_df = pd.DataFrame(
        {
            "feature": problem["names"],
            "S1": result["S1"],
            "S1_conf": result["S1_conf"],
            "ST": result["ST"],
            "ST_conf": result["ST_conf"],
        }
    )
    sobol_df["sampling_space"] = sobol_df["feature"].map(sampling_spaces)
    return sobol_df.sort_values("ST", ascending=False).reset_index(drop=True)

# Paper-equation comparison helpers.
paper_equation_specs = [
    {
        "label": "Tung et al. (1985)",
        "kind": "KGa",
        "kLa_ref": "Tung_1985",
        "kGa_ref": "Chen_2011",
        "plot_order": 1985,
        "show_original": True,
        "show_refit": True,
    },
    {
        "label": "Liu et al. (1996)",
        "kind": "Sh",
        "Sh_ref": "Liu_1996",
        "plot_order": 1996,
        "show_original": False,
        "show_refit": True,
    },
    {
        "label": "Chen & Liu (2002)",
        "kind": "Sh",
        "Sh_ref": "Chen_2002",
        "plot_order": 2002,
        "show_original": True,
        "show_refit": True,
    },
    {
        "label": "Lin et al. (2004)",
        "kind": "Sh",
        "Sh_ref": "Lin_2004",
        "plot_order": 2004,
        "show_original": True,
        "show_refit": True,
    },
    {
        "label": "Chen et al. (2005)",
        "kind": "KGa",
        "kLa_ref": "Chen_2005",
        "kGa_ref": "Chen_2011",
        "plot_order": 2005,
        "show_original": True,
        "show_refit": True,
    },
    {
        "label": "Chen et al. (2006)",
        "kind": "KGa",
        "kLa_ref": "Chen_2006",
        "kGa_ref": "Chen_2011",
        "plot_order": 2006,
        "show_original": True,
        "show_refit": True,
    },
    {
        "label": "Qian et al. (2009)",
        "kind": "KGa",
        "kLa_ref": "Qian_2009",
        "kGa_ref": "Chen_2011",
        "plot_order": 2009,
        "show_original": True,
        "show_refit": True,
        "fit_kla": False,
    },
    {
        "label": "Yi et al. (2009)",
        "kind": "KGa",
        "kLa_ref": "Yi_2009",
        "kGa_ref": "Chen_2011",
        "plot_order": 2009.5,
        "show_original": True,
        "show_refit": True,
        "fit_kla": False,
    },
    {
        "label": "Zhang et al. (2011)",
        "kind": "KGa",
        "kLa_ref": "Zhang_2011",
        "kGa_ref": "Chen_2011",
        "plot_order": 2011,
        "show_original": True,
        "show_refit": True,
        "fit_kla": False,
    },
    {
        "label": "Hilpert et al. (2021)",
        "kind": "KGa",
        "kLa_ref": "Hilpert_2021",
        "kGa_ref": "Chen_2011",
        "plot_order": 2021,
        "show_original": True,
        "show_refit": True,
    },
]

paper_direct_sh_models = {
    "Liu et al. (1996)",
    "Chen & Liu (2002)",
    "Lin et al. (2004)",
}
paper_diffusion_reaction_models = {
    "Qian et al. (2009)",
    "Yi et al. (2009)",
}

paper_direct_complexity_expressions = {
    "Liu et al. (1996)": "3.111e-3 * Re_Ga**1.63 * Re_La**0.631 * Gr_G**0.25",
    "Chen & Liu (2002)": "0.077 * Re_G**0.323 * Re_L**0.328 * Gr_G**0.18 * H_y**(-0.27)",
    "Lin et al. (2004)": "0.061 * Re_G**0.712 * Re_L**0.507 * Gr_G**0.326 * H_y**(-0.315)",
}

paper_kla_complexity_expressions = {
    "Tung et al. (1985)": (
        "0.919 * D_L * a_t * a_ratio / d_p * (1 / a_ratio)**(1 / 3) "
        "* Sc_L**0.5 * Re_L**(2 / 3) * Gr_L**(1 / 6)"
    ),
    "Chen et al. (2005)": (
        "0.6 * Sc_L**0.5 * Re_L**0.17 * Gr_L**0.3 * We_L**0.3 "
        "* D_L * a_t / (d_p * correction_l)"
    ),
    "Chen et al. (2006)": (
        "0.35 * Sc_L**0.5 * Re_L**0.17 * Gr_L**0.3 * We_L**0.3 "
        "* (a_t / a_p)**(-0.5) * (sigma_c / sigma_L)**0.14 "
        "* D_L * a_t / (d_p * correction_l)"
    ),
    "Qian et al. (2009)": (
        "6 * epsilon_L * sqrt(k1_app * D_L) / (d * t_bar) * "
        "(t_bar * erf(sqrt(k1_app * t_bar)) + "
        "sqrt(t_bar / (pi * k1_app)) * exp(-k1_app * t_bar) + "
        "erf(sqrt(k1_app * t_bar)) / (2 * k1_app))"
    ),
    "Yi et al. (2009)": (
        "6 * epsilon_L * D_L / d * "
        "(sqrt(k1_app / D_L) / tanh(sqrt(k1_app / D_L) * d / 2) - 2 / d)"
    ),
    "Zhang et al. (2011)": "6 * epsilon_L / d * sqrt(D_L * S)",
    "Hilpert et al. (2021)": (
        "0.77 * Re_L_empty**0.918 * Re_G_empty**0.308 * Ga_L_empty**0.13 "
        "* D_L / (r2 - r1)**2 * Sc_L**0.5 + "
        "4.01e-5 * Re_L**1.22 * Ga_L**0.688 * exp(-6.3e-7 * Ga_L) "
        "* a_t**2 * D_L * Sc_L**0.5"
    ),
}

paper_kla_complexity_extra_expressions = {
    "Tung et al. (1985)": (
        "1 - exp(-1.45 * (sigma_c / sigma_L)**0.75 * Re_L**0.1 "
        "* We_L**0.2 * Fr_L**(-0.05))"
    ),
}

paper_kga_complexity_expression = (
    "0.023 * Re_G**1.13 * Re_L**0.14 * Gr_G**0.31 * We_L**0.07 "
    "* (a_t / a_p)**1.4 * D_G * a_t**2 / correction_g"
)

paper_two_film_coupling_complexity_expression = (
    "1 / (1 / kGa + H_conc / (E * kLa)) / (D_G * a_t**2)"
)


def paper_equation_expression_complexity(expr_text: str) -> int:
    return int(analyze_expression_ast(parse_expression_ast(expr_text, variable_names=None))["complexity"])


def paper_equation_formula_complexity(spec: dict) -> int:
    label = spec["label"]
    if spec["kind"] == "Sh":
        return paper_equation_expression_complexity(paper_direct_complexity_expressions[label])

    kla_complexity = paper_equation_expression_complexity(paper_kla_complexity_expressions[label])
    extra_exprs = paper_kla_complexity_extra_expressions.get(label, ())
    if isinstance(extra_exprs, str):
        extra_exprs = (extra_exprs,)
    for extra_expr in extra_exprs:
        kla_complexity += paper_equation_expression_complexity(extra_expr)
    kga_complexity = paper_equation_expression_complexity(paper_kga_complexity_expression)
    coupling_complexity = paper_equation_expression_complexity(paper_two_film_coupling_complexity_expression)
    return int(kla_complexity + kga_complexity + coupling_complexity)


def paper_equation_kwargs(row):
    w_value = pd.to_numeric(row.get("w_mass"), errors="coerce")
    w_value = None if not np.isfinite(w_value) else float(w_value)
    return {
        "RPB_type": str(row["RPB-type"]),
        "r1": float(row["r1_m"]),
        "r2": float(row["r2_m"]),
        "h": float(row["h_m"]),
        "a_t": float(row["a_t"]),
        "epsilon": float(row["epsilon"]),
        "T": float(row["T_K"]),
        "P": float(row["P_Pa"]),
        "Q_G": float(row["Q_G_m3_h"]) / 3600.0,
        "Q_L": float(row["Q_L_m3_h"]) / 3600.0,
        "omega": float(row["omega_rad_s"]),
        "y": float(row["y_CO2_in"]),
        "specie": str(row["specie"]),
        "M": float(row["M_mol_per_L"]),
        "w": w_value,
        "solute": "CO2",
    }


def predict_paper_equation_sh(row, spec):
    try:
        kwargs = paper_equation_kwargs(row)
        numeric_values = [
            kwargs["r1"],
            kwargs["r2"],
            kwargs["h"],
            kwargs["a_t"],
            kwargs["epsilon"],
            kwargs["T"],
            kwargs["P"],
            kwargs["Q_G"],
            kwargs["Q_L"],
            kwargs["omega"],
            kwargs["y"],
            kwargs["M"],
        ]
        if not np.isfinite(np.asarray(numeric_values, dtype=float)).all():
            return np.nan
        if spec["kind"] == "Sh":
            return float(Paper_Equations(Sh_ref=spec["Sh_ref"], **kwargs))
        kga = float(Paper_Equations(kLa_ref=spec["kLa_ref"], kGa_ref=spec["kGa_ref"], **kwargs))
        d_g = float(Diffusion_Coefficient("Gas", "CO2", "CO2", kwargs["T"], P=kwargs["P"]))
        return kga / (d_g * kwargs["a_t"] ** 2)
    except Exception:
        return np.nan


def paper_equation_metrics_row(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n_valid = int(finite_mask.sum())
    if n_valid == 0:
        return {"n": 0, "R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "MSE": np.nan, "MAPE_%": np.nan}
    yt = y_true[finite_mask]
    yp = y_pred[finite_mask]
    err = yp - yt
    metrics = regression_metrics_with_mae(yt, yp)
    nonzero_mask = np.abs(yt) > 0.0
    mape = float(np.mean(np.abs(err[nonzero_mask] / yt[nonzero_mask])) * 100.0) if nonzero_mask.any() else np.nan
    return {"n": n_valid, "R2": metrics["r2"], "RMSE": metrics["rmse"], "MAE": metrics["mae"], "MSE": metrics["mse"], "MAPE_%": mape}


def prepare_paper_equation_true_eval_df(
    *,
    excel_path,
    dimensionless_sheet,
    raw_sheet,
    selected_rpb_types,
    selected_species,
    selected_input_cols,
    selected_output_col,
):
    from SR_LLM import filter_modeling_dataframe, load_modeling_dataframe

    true_modeling_df = load_modeling_dataframe(
        excel_path=excel_path,
        dimensionless_sheet=dimensionless_sheet,
        raw_sheet=raw_sheet,
    )
    true_eval_df = filter_modeling_dataframe(
        true_modeling_df,
        selected_rpb_types=selected_rpb_types,
        selected_species=selected_species,
    )
    true_eval_cols = list(selected_input_cols) + [selected_output_col]
    true_eval_numeric = true_eval_df[true_eval_cols].apply(pd.to_numeric, errors="coerce")
    true_eval_df = true_eval_df.loc[np.isfinite(true_eval_numeric.to_numpy(dtype=float)).all(axis=1)].copy()
    true_eval_df.reset_index(drop=True, inplace=True)

    raw_dataset_df = pd.read_excel(excel_path, sheet_name=raw_sheet)
    epsilon_col = raw_dataset_df.columns[6]
    raw_paper_inputs_df = raw_dataset_df[[
        "Number",
        "r1(m)",
        "r2(m)",
        "h(m)",
        "a(m-1)",
        epsilon_col,
        "G(m3/h)",
        "L(m3/h)",
        "omega(rad/s)",
    ]].rename(columns={
        "r1(m)": "r1_m",
        "r2(m)": "r2_m",
        "h(m)": "h_m",
        "a(m-1)": "a_t",
        epsilon_col: "epsilon",
        "G(m3/h)": "Q_G_m3_h",
        "L(m3/h)": "Q_L_m3_h",
        "omega(rad/s)": "omega_rad_s",
    })

    return true_eval_df.merge(raw_paper_inputs_df, on="Number", how="left", validate="many_to_one")


def _paper_safe_positive(*values):
    arr = np.asarray(values, dtype=float)
    return np.isfinite(arr).all() and (arr > 0.0).all()


def _paper_formula_design(spec, df):
    n_rows = len(df)
    label = spec["label"]

    def _direct_design(param_defs, term_builder):
        log_terms = np.full((n_rows, len(param_defs) - 1), np.nan, dtype=float)
        for row_idx, (_, row) in enumerate(df.iterrows()):
            try:
                terms = term_builder(row)
                if _paper_safe_positive(*terms):
                    log_terms[row_idx, :] = np.log(np.asarray(terms, dtype=float))
            except Exception:
                pass
        return {
            "kind": "direct",
            "model": label,
            "param_defs": param_defs,
            "x0": np.asarray([param["x0"] for param in param_defs], dtype=float),
            "log_terms": log_terms,
        }

    if spec["kind"] == "Sh" and spec.get("Sh_ref") == "Liu_1996":
        def _liu_terms(row):
            kwargs = paper_equation_kwargs(row)
            if kwargs["RPB_type"] == "Counter":
                u_gf = kwargs["Q_G"] / (2.0 * np.pi * kwargs["h"] * (kwargs["r2"] - kwargs["r1"])) * np.log(kwargs["r2"] / kwargs["r1"])
            elif kwargs["RPB_type"] == "Cross":
                u_gf = kwargs["Q_G"] / (np.pi * (kwargs["r2"] ** 2 - kwargs["r1"] ** 2))
            else:
                raise ValueError("RPB_type must be Counter or Cross")
            u_lf = kwargs["Q_L"] / (2.0 * np.pi * kwargs["h"] * (kwargs["r2"] - kwargs["r1"])) * np.log(kwargs["r2"] / kwargs["r1"])
            rho_g = Density("Gas", kwargs["solute"], P=kwargs["P"], T=kwargs["T"], y=kwargs["y"])
            rho_l = Density("Liquid", kwargs["specie"], T=kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1000.0
            mu_g = Viscosity("Dynamic", "Gas", kwargs["solute"], kwargs["T"], y=kwargs["y"])
            mu_l = Viscosity("Dynamic", "Liquid", kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1e-3
            nu_g = Viscosity("Kinematic", "Gas", kwargs["solute"], kwargs["T"], P=kwargs["P"], y=kwargs["y"])
            r_avg = np.sqrt((kwargs["r1"] ** 2 + kwargs["r2"] ** 2) / 2.0)
            d_p = 6.0 * (1.0 - kwargs["epsilon"]) / kwargs["a_t"]
            re_ga = rho_g * u_gf / (kwargs["a_t"] * mu_g)
            re_la = rho_l * u_lf / (kwargs["a_t"] * mu_l)
            gr_g = (d_p ** 2) * (kwargs["omega"] ** 2) * r_avg / (nu_g ** 2)
            return re_ga, re_la, gr_g
        return _direct_design([
            {"name": "C", "x0": np.log(3.111e-3), "display": "exp"},
            {"name": "Re_Ga exponent", "x0": 1.63, "display": "identity"},
            {"name": "Re_La exponent", "x0": 0.631, "display": "identity"},
            {"name": "Gr_G exponent", "x0": 0.25, "display": "identity"},
        ], _liu_terms)

    if spec["kind"] == "Sh" and spec.get("Sh_ref") in {"Chen_2002", "Lin_2004"}:
        init = [0.077, 0.323, 0.328, 0.18, -0.27] if spec["Sh_ref"] == "Chen_2002" else [0.061, 0.712, 0.507, 0.326, -0.315]

        def _chen_lin_terms(row):
            kwargs = paper_equation_kwargs(row)
            h_y = Henry_Cofficient(kwargs["solute"], kwargs["specie"], "mole", kwargs["T"], P=kwargs["P"], M=kwargs["M"], w=kwargs["w"])
            re_g = Dimensionless_Numbers("Reynolds_Gas_Chen", RPB_type=kwargs["RPB_type"], r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_G=kwargs["Q_G"], T=kwargs["T"], P=kwargs["P"], y=kwargs["y"])
            re_l = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_L=kwargs["Q_L"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
            gr_g = Dimensionless_Numbers("Grashof_Gas_Chen", r1=kwargs["r1"], r2=kwargs["r2"], omega=kwargs["omega"], a_t=kwargs["a_t"], epsilon=kwargs["epsilon"], T=kwargs["T"], P=kwargs["P"], y=kwargs["y"])
            return re_g, re_l, gr_g, h_y
        return _direct_design([
            {"name": "C", "x0": np.log(init[0]), "display": "exp"},
            {"name": "Re_G exponent", "x0": init[1], "display": "identity"},
            {"name": "Re_L exponent", "x0": init[2], "display": "identity"},
            {"name": "Gr_G exponent", "x0": init[3], "display": "identity"},
            {"name": "H_y exponent", "x0": init[4], "display": "identity"},
        ], _chen_lin_terms)

    if spec["kind"] != "KGa":
        raise ValueError(f"Unsupported formula spec: {spec}")

    fit_kla = bool(spec.get("fit_kla", True))
    if not fit_kla:
        kla_param_defs = []
    elif spec["kLa_ref"] == "Tung_1985":
        kla_param_defs = [
            {"name": "kLa C", "x0": np.log(0.919), "display": "exp"},
            {"name": "kLa (1/a_ratio) exponent", "x0": 1.0 / 3.0, "display": "identity"},
            {"name": "kLa Sc_L exponent", "x0": 0.5, "display": "identity"},
            {"name": "kLa Re_L exponent", "x0": 2.0 / 3.0, "display": "identity"},
            {"name": "kLa Gr_L exponent", "x0": 1.0 / 6.0, "display": "identity"},
        ]
    elif spec["kLa_ref"] == "Chen_2005":
        kla_param_defs = [
            {"name": "kLa C", "x0": np.log(0.65), "display": "exp"},
            {"name": "kLa Sc_L exponent", "x0": 0.5, "display": "identity"},
            {"name": "kLa Re_L exponent", "x0": 0.17, "display": "identity"},
            {"name": "kLa Gr_L exponent", "x0": 0.3, "display": "identity"},
            {"name": "kLa We_L exponent", "x0": 0.3, "display": "identity"},
        ]
    elif spec["kLa_ref"] == "Chen_2006":
        kla_param_defs = [
            {"name": "kLa C", "x0": np.log(0.35), "display": "exp"},
            {"name": "kLa Sc_L exponent", "x0": 0.5, "display": "identity"},
            {"name": "kLa Re_L exponent", "x0": 0.17, "display": "identity"},
            {"name": "kLa Gr_L exponent", "x0": 0.3, "display": "identity"},
            {"name": "kLa We_L exponent", "x0": 0.3, "display": "identity"},
            {"name": "kLa a_t/a_p exponent", "x0": -0.5, "display": "identity"},
            {"name": "kLa sigma_c/sigma_L exponent", "x0": 0.14, "display": "identity"},
        ]
    elif spec["kLa_ref"] == "Hilpert_2021":
        kla_param_defs = [
            {"name": "kLa empty C", "x0": np.log(0.7698), "display": "exp"},
            {"name": "kLa empty Re_L_empty exponent", "x0": 0.918, "display": "identity"},
            {"name": "kLa empty Re_G_empty exponent", "x0": 0.3083, "display": "identity"},
            {"name": "kLa empty Ga_L_empty exponent", "x0": 0.1297, "display": "identity"},
            {"name": "kLa empty Sc_L exponent", "x0": 0.5, "display": "identity"},
            {"name": "kLa packing C", "x0": np.log(4.014e-5), "display": "exp"},
            {"name": "kLa packing Re_L exponent", "x0": 1.216, "display": "identity"},
            {"name": "kLa packing Ga_L exponent", "x0": 0.6876, "display": "identity"},
            {"name": "kLa packing Ga_L exp coefficient", "x0": -6.298e-7, "display": "identity"},
            {"name": "kLa packing Sc_L exponent", "x0": 0.5, "display": "identity"},
        ]
    else:
        raise ValueError(f"Unsupported kLa_ref: {spec['kLa_ref']}")

    kga_param_defs = [
        {"name": "kGa C", "x0": np.log(0.023), "display": "exp"},
        {"name": "kGa Re_G exponent", "x0": 1.13, "display": "identity"},
        {"name": "kGa Re_L exponent", "x0": 0.14, "display": "identity"},
        {"name": "kGa Gr_G exponent", "x0": 0.31, "display": "identity"},
        {"name": "kGa We_L exponent", "x0": 0.07, "display": "identity"},
        {"name": "kGa a_t/a_p exponent", "x0": 1.4, "display": "identity"},
    ]

    kla_fixed = np.full(n_rows, np.nan, dtype=float)
    kla_log_terms = np.full((n_rows, max(len(kla_param_defs) - 1, 0)), np.nan, dtype=float)
    kga_fixed = np.full(n_rows, np.nan, dtype=float)
    kga_log_terms = np.full((n_rows, len(kga_param_defs) - 1), np.nan, dtype=float)
    h_conc = np.full(n_rows, np.nan, dtype=float)
    enhancement = np.full(n_rows, np.nan, dtype=float)
    d_gas = np.full(n_rows, np.nan, dtype=float)
    a_t_values = np.full(n_rows, np.nan, dtype=float)
    hilpert_term1_fixed = np.full(n_rows, np.nan, dtype=float)
    hilpert_term1_log_terms = np.full((n_rows, 4), np.nan, dtype=float)
    hilpert_term2_fixed = np.full(n_rows, np.nan, dtype=float)
    hilpert_term2_log_terms = np.full((n_rows, 3), np.nan, dtype=float)
    hilpert_ga_l = np.full(n_rows, np.nan, dtype=float)

    for row_idx, (_, row) in enumerate(df.iterrows()):
        try:
            kwargs = paper_equation_kwargs(row)
            a_p = 3000.0
            sigma_c = 0.075
            r_c = 8.0 * kwargs["r2"] / 5.0
            v_i = np.pi * kwargs["r1"] ** 2 * kwargs["h"]
            v_o = np.pi * (r_c ** 2 - kwargs["r2"] ** 2) * kwargs["h"]
            v_t = np.pi * r_c ** 2 * kwargs["h"]
            h_conc_val = Henry_Cofficient(kwargs["solute"], kwargs["specie"], "conc", kwargs["T"], P=kwargs["P"], M=kwargs["M"], w=kwargs["w"])
            e_val = Dimensionless_Numbers("E", Q_L=kwargs["Q_L"], omega=kwargs["omega"], r1=kwargs["r1"], r2=kwargs["r2"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"], solute=kwargs["solute"])
            liquid_enhancement_val = e_val
            d_l = Diffusion_Coefficient("Liquid", kwargs["solute"], kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
            d_g = Diffusion_Coefficient("Gas", kwargs["solute"], kwargs["solute"], kwargs["T"], P=kwargs["P"])

            correction_g = 1.0 - 0.9 * v_o / v_t
            re_g_g = Dimensionless_Numbers("Reynolds_Gas_Chen", RPB_type=kwargs["RPB_type"], r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_G=kwargs["Q_G"], T=kwargs["T"], P=kwargs["P"], y=kwargs["y"])
            re_l_g = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_L=kwargs["Q_L"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
            gr_g_g = Dimensionless_Numbers("Grashof_Gas_Chen", r1=kwargs["r1"], r2=kwargs["r2"], omega=kwargs["omega"], a_t=kwargs["a_t"], epsilon=kwargs["epsilon"], T=kwargs["T"], P=kwargs["P"], y=kwargs["y"])
            we_l_g = Dimensionless_Numbers("Weber_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_L=kwargs["Q_L"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
            kga_terms = [re_g_g, re_l_g, gr_g_g, we_l_g, kwargs["a_t"] / a_p]
            kga_fixed_value = d_g * kwargs["a_t"] ** 2 / correction_g

            if not fit_kla and spec["kLa_ref"] in {"Yi_2009", "Zhang_2011", "Qian_2009"}:
                u_lf = kwargs["Q_L"] / (2.0 * np.pi * kwargs["h"] * (kwargs["r2"] - kwargs["r1"])) * np.log(kwargs["r2"] / kwargs["r1"])
                r_avg = np.sqrt((kwargs["r1"] ** 2 + kwargs["r2"] ** 2) / 2.0)
                nu_l = Viscosity("Kinematic", "Liquid", kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
                rho_l = Density("Liquid", kwargs["specie"], T=kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1000.0
                sigma_l = Surface_Tension(kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
                holdup_base = 0.039 * (((kwargs["omega"] ** 2) * r_avg / 100.0) ** -0.5) * ((nu_l / (10.0e-6)) ** 0.22)
                epsilon_l = (holdup_base * ((u_lf / 0.01) ** 0.6)) ** (1.0 / 1.6)
                d_drop = 0.7284 * np.sqrt(sigma_l / ((kwargs["omega"] ** 2) * kwargs["r2"] * rho_l))
                a_eff = 6.0 * epsilon_l / d_drop
                if spec["kLa_ref"] == "Zhang_2011":
                    u_liquid = u_lf / epsilon_l
                    n_s = (kwargs["r2"] - kwargs["r1"]) / 5.2e-3
                    s_val = u_liquid * n_s / (kwargs["r2"] - kwargs["r1"])
                    kla_fixed_value = np.sqrt(d_l * s_val) * a_eff
                elif spec["kLa_ref"] == "Qian_2009":
                    r_val = r_avg
                    d_drop = 12.84 * (sigma_l / ((kwargs["omega"] ** 2) * r_val * rho_l)) ** 0.630 * (kwargs["Q_L"] ** 0.201)
                    a_eff = 6.0 * epsilon_l / d_drop
                    k1_app = Rate_Constant(kwargs["specie"], kwargs["T"], kwargs["M"], w=kwargs["w"])
                    n_s = (kwargs["r2"] - kwargs["r1"]) / 5.2e-3
                    u_surface = 0.02107 * (kwargs["Q_L"] ** 0.2279) * (((kwargs["omega"] ** 2) * r_avg) ** 0.5448)
                    s_val = u_surface * n_s / (kwargs["r2"] - kwargs["r1"])
                    t_bar = 1.0 / s_val
                    root = np.sqrt(k1_app * t_bar)
                    bracket = t_bar * math.erf(root) + np.sqrt(t_bar / (np.pi * k1_app)) * np.exp(-k1_app * t_bar) + 0.5 / k1_app * math.erf(root)
                    kla_fixed_value = np.sqrt(k1_app * d_l) / t_bar * bracket * a_eff
                    liquid_enhancement_val = 1.0
                else:
                    k1_app = Rate_Constant(kwargs["specie"], kwargs["T"], kwargs["M"], w=kwargs["w"])
                    reaction_root = np.sqrt(k1_app / d_l)
                    kla_fixed_value = d_l * (reaction_root / np.tanh(reaction_root * d_drop / 2.0) - 2.0 / d_drop) * a_eff
                    liquid_enhancement_val = 1.0
                kla_terms = []
            elif spec["kLa_ref"] == "Tung_1985":
                u_lf = kwargs["Q_L"] / (2.0 * np.pi * kwargs["h"] * (kwargs["r2"] - kwargs["r1"])) * np.log(kwargs["r2"] / kwargs["r1"])
                r_avg = np.sqrt((kwargs["r1"] ** 2 + kwargs["r2"] ** 2) / 2.0)
                nu_l = Viscosity("Kinematic", "Liquid", kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
                rho_l = Density("Liquid", kwargs["specie"], T=kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1000.0
                sigma_l = Surface_Tension(kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
                d_p = 6.0 * (1.0 - kwargs["epsilon"]) / kwargs["a_t"]
                g_c = kwargs["omega"] ** 2 * r_avg
                sc_l = nu_l / d_l
                re_l = u_lf / (kwargs["a_t"] * nu_l)
                gr_l = d_p ** 3 * g_c / (nu_l ** 2)
                we_l = rho_l * u_lf ** 2 / (kwargs["a_t"] * sigma_l)
                fr_l = u_lf ** 2 * kwargs["a_t"] / g_c
                a_ratio = 1.0 - np.exp(-1.45 * ((sigma_c / sigma_l) ** 0.75) * (re_l ** 0.1) * (we_l ** 0.2) * (fr_l ** -0.05))
                kla_terms = [1.0 / a_ratio, sc_l, re_l, gr_l]
                kla_fixed_value = d_l * kwargs["a_t"] * a_ratio / d_p
            elif spec["kLa_ref"] in {"Chen_2005", "Chen_2006"}:
                correction_l = 1.0 - 0.93 * v_o / v_t - 1.13 * v_i / v_t
                d_p = 6.0 * (1.0 - kwargs["epsilon"]) / (kwargs["a_t"] * 0.11)
                sc_l = Dimensionless_Numbers("Schmidt_Liquid", T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"], solute=kwargs["solute"])
                re_l = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_L=kwargs["Q_L"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
                gr_l = Dimensionless_Numbers("Grashof_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], omega=kwargs["omega"], a_t=kwargs["a_t"], epsilon=kwargs["epsilon"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
                we_l = Dimensionless_Numbers("Weber_Liquid_Chen", r1=kwargs["r1"], r2=kwargs["r2"], h=kwargs["h"], a_t=kwargs["a_t"], Q_L=kwargs["Q_L"], T=kwargs["T"], specie=kwargs["specie"], M=kwargs["M"], w=kwargs["w"])
                if spec["kLa_ref"] == "Chen_2005":
                    kla_terms = [sc_l, re_l, gr_l, we_l]
                else:
                    sigma_l = Surface_Tension(kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"])
                    kla_terms = [sc_l, re_l, gr_l, we_l, kwargs["a_t"] / a_p, sigma_c / sigma_l]
                kla_fixed_value = d_l * kwargs["a_t"] / (d_p * correction_l)
            elif spec["kLa_ref"] == "Hilpert_2021":
                radial_gap = kwargs["r2"] - kwargs["r1"]
                a_p_h = kwargs["a_t"]
                rho_l = Density("Liquid", kwargs["specie"], T=kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1000.0
                rho_g = Density("Gas", kwargs["solute"], P=kwargs["P"], T=kwargs["T"], y=kwargs["y"])
                mu_l = Viscosity("Dynamic", "Liquid", kwargs["specie"], kwargs["T"], M=kwargs["M"], w=kwargs["w"]) * 1e-3
                mu_g = Viscosity("Dynamic", "Gas", kwargs["solute"], kwargs["T"], y=kwargs["y"])
                r_avg = np.sqrt((kwargs["r1"] ** 2 + kwargs["r2"] ** 2) / 2.0)
                re_l_h = rho_l * kwargs["Q_L"] / (a_p_h * 2.0 * np.pi * r_avg * kwargs["h"] * mu_l)
                re_g_empty = rho_g * radial_gap * kwargs["Q_G"] / (2.0 * np.pi * r_avg * kwargs["h"] * mu_g)
                re_l_empty = rho_l * radial_gap * kwargs["Q_L"] / (2.0 * np.pi * r_avg * kwargs["h"] * mu_l)
                ga_l = rho_l ** 2 * r_avg * kwargs["omega"] ** 2 / (a_p_h ** 3 * mu_l ** 2)
                ga_l_empty = rho_l ** 2 * radial_gap ** 3 * r_avg * kwargs["omega"] ** 2 / (mu_l ** 2)
                sc_l = mu_l / (rho_l * d_l)
                term1_fixed = d_l / (radial_gap ** 2)
                term2_fixed = (a_p_h ** 2) * d_l
                term1 = 0.7698 * (re_l_empty ** 0.918) * (re_g_empty ** 0.3083) * (ga_l_empty ** 0.1297) * term1_fixed * (sc_l ** 0.5)
                term2 = 4.014e-5 * (re_l_h ** 1.216) * (ga_l ** 0.6876) * np.exp(-6.298e-7 * ga_l) * term2_fixed * (sc_l ** 0.5)
                kla_fixed_value = term1 + term2
                kla_terms = [1.0] * (len(kla_param_defs) - 1)
                hilpert_term1_fixed[row_idx] = term1_fixed
                hilpert_term1_log_terms[row_idx, :] = np.log(np.asarray([re_l_empty, re_g_empty, ga_l_empty, sc_l], dtype=float))
                hilpert_term2_fixed[row_idx] = term2_fixed
                hilpert_term2_log_terms[row_idx, :] = np.log(np.asarray([re_l_h, ga_l, sc_l], dtype=float))
                hilpert_ga_l[row_idx] = ga_l
            else:
                raise ValueError(f"Unsupported kLa_ref: {spec['kLa_ref']}")

            if _paper_safe_positive(kla_fixed_value, kga_fixed_value, h_conc_val, liquid_enhancement_val, d_g, kwargs["a_t"], *kla_terms, *kga_terms):
                kla_fixed[row_idx] = kla_fixed_value
                kla_log_terms[row_idx, :] = np.log(np.asarray(kla_terms, dtype=float))
                kga_fixed[row_idx] = kga_fixed_value
                kga_log_terms[row_idx, :] = np.log(np.asarray(kga_terms, dtype=float))
                h_conc[row_idx] = h_conc_val
                enhancement[row_idx] = liquid_enhancement_val
                d_gas[row_idx] = d_g
                a_t_values[row_idx] = kwargs["a_t"]
        except Exception:
            pass

    return {
        "kind": "two_film",
        "model": label,
        "param_defs": kla_param_defs + kga_param_defs,
        "x0": np.asarray([param["x0"] for param in kla_param_defs + kga_param_defs], dtype=float),
        "n_kla_params": len(kla_param_defs),
        "kla_fixed": kla_fixed,
        "kla_log_terms": kla_log_terms,
        "kga_fixed": kga_fixed,
        "kga_log_terms": kga_log_terms,
        "H_conc": h_conc,
        "E": enhancement,
        "D_G": d_gas,
        "a_t": a_t_values,
        "fit_kla": fit_kla,
        "kla_mode": "hilpert_sum" if spec.get("kLa_ref") == "Hilpert_2021" else "product",
        "hilpert_term1_fixed": hilpert_term1_fixed,
        "hilpert_term1_log_terms": hilpert_term1_log_terms,
        "hilpert_term2_fixed": hilpert_term2_fixed,
        "hilpert_term2_log_terms": hilpert_term2_log_terms,
        "hilpert_ga_l": hilpert_ga_l,
        "liquid_enhancement_text": "1" if spec.get("kLa_ref") in {"Yi_2009", "Qian_2009"} else "E",
    }


def _predict_paper_refit_design(design, p):
    p = np.asarray(p, dtype=float)
    if design["kind"] == "direct":
        log_terms = design["log_terms"]
        pred = np.full(log_terms.shape[0], np.nan, dtype=float)
        mask = np.isfinite(log_terms).all(axis=1)
        pred[mask] = np.exp(np.clip(p[0] + log_terms[mask] @ p[1:], -80.0, 80.0))
        return pred

    n_kla = int(design["n_kla_params"])
    kla_p = p[:n_kla]
    kga_p = p[n_kla:]
    kla_mode = design.get("kla_mode", "product")
    pred = np.full(len(design["a_t"]), np.nan, dtype=float)
    mask = (
        np.isfinite(design["kla_fixed"])
        & np.isfinite(design["kga_fixed"])
        & np.isfinite(design["kla_log_terms"]).all(axis=1)
        & np.isfinite(design["kga_log_terms"]).all(axis=1)
        & np.isfinite(design["H_conc"])
        & np.isfinite(design["E"])
        & np.isfinite(design["D_G"])
        & np.isfinite(design["a_t"])
    )
    if kla_mode == "hilpert_sum":
        mask = mask & np.isfinite(design["hilpert_term1_fixed"]) & np.isfinite(design["hilpert_term1_log_terms"]).all(axis=1)
        mask = mask & np.isfinite(design["hilpert_term2_fixed"]) & np.isfinite(design["hilpert_term2_log_terms"]).all(axis=1) & np.isfinite(design["hilpert_ga_l"])
    if mask.any():
        if n_kla == 0:
            k_l_a = design["kla_fixed"][mask]
        elif kla_mode == "hilpert_sum":
            term1 = design["hilpert_term1_fixed"][mask] * np.exp(np.clip(kla_p[0] + design["hilpert_term1_log_terms"][mask] @ kla_p[1:5], -80.0, 80.0))
            term2_log = kla_p[5] + design["hilpert_term2_log_terms"][mask][:, 0] * kla_p[6] + design["hilpert_term2_log_terms"][mask][:, 1] * kla_p[7] + design["hilpert_ga_l"][mask] * kla_p[8] + design["hilpert_term2_log_terms"][mask][:, 2] * kla_p[9]
            term2 = design["hilpert_term2_fixed"][mask] * np.exp(np.clip(term2_log, -80.0, 80.0))
            k_l_a = term1 + term2
        else:
            k_l_a = design["kla_fixed"][mask] * np.exp(np.clip(kla_p[0] + design["kla_log_terms"][mask] @ kla_p[1:], -80.0, 80.0))
        k_g_a = design["kga_fixed"][mask] * np.exp(np.clip(kga_p[0] + design["kga_log_terms"][mask] @ kga_p[1:], -80.0, 80.0))
        k_g_a_overall = 1.0 / ((1.0 / k_g_a) + (design["H_conc"][mask] / (design["E"][mask] * k_l_a)))
        pred[mask] = k_g_a_overall / (design["D_G"][mask] * design["a_t"][mask] ** 2)
    return pred


def _fit_paper_refit_formula(y_true, design, *, refit_maxiter=2000):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    x0 = np.asarray(design["x0"], dtype=float)
    base_pred = _predict_paper_refit_design(design, x0)
    fit_mask = np.isfinite(y_true) & np.isfinite(base_pred)
    if int(fit_mask.sum()) == 0:
        return np.full_like(y_true, np.nan, dtype=float), np.full_like(x0, np.nan, dtype=float), None
    yt = y_true[fit_mask]
    scale = max(float(np.std(yt)), 1e-12)

    def _residuals(p):
        pred = _predict_paper_refit_design(design, p)[fit_mask]
        if not np.isfinite(pred).all():
            return np.full_like(yt, 1e15, dtype=float)
        return np.clip((pred - yt) / scale, -1e6, 1e6)

    opt = least_squares(_residuals, x0=x0, max_nfev=int(refit_maxiter))
    fitted_params = np.asarray(opt.x, dtype=float) if opt is not None else np.full_like(x0, np.nan, dtype=float)
    return _predict_paper_refit_design(design, fitted_params), fitted_params, opt


def _fit_paper_refit_two_film_shared_kga(y_true, two_film_designs, *, refit_maxiter=2000):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    two_film_designs = list(two_film_designs)
    if not two_film_designs:
        return {}, None, None, None

    kga_param_defs = None
    kga_x0 = None
    x0_parts = []
    kla_slices = {}
    offset = 0
    for design in two_film_designs:
        n_kla = int(design["n_kla_params"])
        model = design["model"]
        kla_slices[model] = slice(offset, offset + n_kla)
        if n_kla > 0:
            x0_parts.append(design["x0"][:n_kla])
            offset += n_kla
        this_kga_defs = design["param_defs"][n_kla:]
        this_kga_x0 = design["x0"][n_kla:]
        if kga_param_defs is None:
            kga_param_defs = this_kga_defs
            kga_x0 = this_kga_x0
        elif [param["name"] for param in this_kga_defs] != [param["name"] for param in kga_param_defs]:
            raise ValueError("Two-film designs do not share the same Chen2011 kGa parameter definition.")

    kga_slice = slice(offset, offset + len(kga_x0))
    x0_parts.append(np.asarray(kga_x0, dtype=float))
    x0 = np.concatenate(x0_parts) if x0_parts else np.asarray([], dtype=float)

    def _full_params(design, packed_params):
        kla_params = packed_params[kla_slices[design["model"]]]
        kga_params = packed_params[kga_slice]
        return np.concatenate([kla_params, kga_params])

    fit_masks = {}
    for design in two_film_designs:
        base_pred = _predict_paper_refit_design(design, _full_params(design, x0))
        fit_masks[design["model"]] = np.isfinite(y_true) & np.isfinite(base_pred)

    if not any(mask.any() for mask in fit_masks.values()):
        empty_results = {}
        for design in two_film_designs:
            full_x0 = _full_params(design, x0)
            empty_results[design["model"]] = (np.full_like(y_true, np.nan, dtype=float), np.full_like(full_x0, np.nan, dtype=float), None)
        return empty_results, kga_param_defs, np.full_like(kga_x0, np.nan, dtype=float), None

    finite_y = y_true[np.isfinite(y_true)]
    scale = max(float(np.std(finite_y)), 1e-12) if finite_y.size else 1.0

    def _residuals(packed_params):
        residual_parts = []
        for design in two_film_designs:
            mask = fit_masks[design["model"]]
            if not mask.any():
                continue
            pred = _predict_paper_refit_design(design, _full_params(design, packed_params))[mask]
            if not np.isfinite(pred).all():
                residual_parts.append(np.full(int(mask.sum()), 1e15, dtype=float))
            else:
                residual_parts.append(np.clip((pred - y_true[mask]) / scale, -1e6, 1e6))
        return np.concatenate(residual_parts) if residual_parts else np.asarray([1e15], dtype=float)

    opt = least_squares(_residuals, x0=x0, max_nfev=int(refit_maxiter))
    fitted_packed = np.asarray(opt.x, dtype=float) if opt is not None else np.full_like(x0, np.nan, dtype=float)
    fitted_results = {}
    for design in two_film_designs:
        fitted_params = _full_params(design, fitted_packed)
        fitted_results[design["model"]] = (_predict_paper_refit_design(design, fitted_params), fitted_params, opt)
    return fitted_results, kga_param_defs, fitted_packed[kga_slice], opt


def _paper_display_param_value(param_def, raw_value):
    value = float(raw_value)
    if param_def.get("display") == "exp":
        value = float(np.exp(value)) if np.isfinite(value) else np.nan
    return value


def _paper_fmt_value(value):
    return "nan" if not np.isfinite(value) else f"{value:.5g}"


def format_paper_equation_refit_formula(design, fitted_params):
    params_array = np.asarray(fitted_params, dtype=float)
    values = [_paper_display_param_value(param_def, params_array[idx]) for idx, param_def in enumerate(design["param_defs"])]
    names = [param_def["name"] for param_def in design["param_defs"]]
    value_by_name = dict(zip(names, values))

    if design["kind"] == "direct":
        term_labels = [name.replace(" exponent", "") for name in names[1:]]
        pieces = [f"{_paper_fmt_value(values[0])}"]
        pieces += [f"{term}^{_paper_fmt_value(exp)}" for term, exp in zip(term_labels, values[1:])]
        return "Sh = " + " * ".join(pieces)

    if int(design.get("n_kla_params", 0)) == 0:
        if "Yi et al. (2009)" in design["model"]:
            kla = "kLa = fixed Yi et al. (2009) liquid-film reaction-diffusion correlation"
        elif "Qian et al. (2009)" in design["model"]:
            kla = "kLa = fixed Qian et al. (2009) surface-renewal reaction correlation"
        elif "Zhang et al. (2011)" in design["model"]:
            kla = "kLa = fixed Zhang et al. (2011) surface-renewal correlation"
        else:
            kla = "kLa = fixed original liquid-film correlation"
    elif "Tung et al. (1985)" in design["model"]:
        kla = (
            f"kLa = {_paper_fmt_value(value_by_name['kLa C'])} * D_L*a_t*a_ratio/d_p "
            f"* (1/a_ratio)^{_paper_fmt_value(value_by_name['kLa (1/a_ratio) exponent'])} "
            f"* Sc_L^{_paper_fmt_value(value_by_name['kLa Sc_L exponent'])} "
            f"* Re_L^{_paper_fmt_value(value_by_name['kLa Re_L exponent'])} "
            f"* Gr_L^{_paper_fmt_value(value_by_name['kLa Gr_L exponent'])}"
        )
    elif "Hilpert et al. (2021)" in design["model"]:
        kla = (
            f"kLa = {_paper_fmt_value(value_by_name['kLa empty C'])} * Re_L_empty^{_paper_fmt_value(value_by_name['kLa empty Re_L_empty exponent'])} "
            f"* Re_G_empty^{_paper_fmt_value(value_by_name['kLa empty Re_G_empty exponent'])} "
            f"* Ga_L_empty^{_paper_fmt_value(value_by_name['kLa empty Ga_L_empty exponent'])} "
            f"* D_L/(r_o-r_i)^2 * Sc_L^{_paper_fmt_value(value_by_name['kLa empty Sc_L exponent'])} "
            f"+ {_paper_fmt_value(value_by_name['kLa packing C'])} * Re_L^{_paper_fmt_value(value_by_name['kLa packing Re_L exponent'])} "
            f"* Ga_L^{_paper_fmt_value(value_by_name['kLa packing Ga_L exponent'])} "
            f"* exp({_paper_fmt_value(value_by_name['kLa packing Ga_L exp coefficient'])} * Ga_L) "
            f"* a_p^2*D_L * Sc_L^{_paper_fmt_value(value_by_name['kLa packing Sc_L exponent'])}"
        )
    elif "Chen et al. (2005)" in design["model"]:
        kla = (
            f"kLa = {_paper_fmt_value(value_by_name['kLa C'])} * Sc_L^{_paper_fmt_value(value_by_name['kLa Sc_L exponent'])} "
            f"* Re_L^{_paper_fmt_value(value_by_name['kLa Re_L exponent'])} "
            f"* Gr_L^{_paper_fmt_value(value_by_name['kLa Gr_L exponent'])} "
            f"* We_L^{_paper_fmt_value(value_by_name['kLa We_L exponent'])} "
            f"* D_L*a_t/(d_p*correction)"
        )
    else:
        kla = (
            f"kLa = {_paper_fmt_value(value_by_name['kLa C'])} * Sc_L^{_paper_fmt_value(value_by_name['kLa Sc_L exponent'])} "
            f"* Re_L^{_paper_fmt_value(value_by_name['kLa Re_L exponent'])} "
            f"* Gr_L^{_paper_fmt_value(value_by_name['kLa Gr_L exponent'])} "
            f"* We_L^{_paper_fmt_value(value_by_name['kLa We_L exponent'])} "
            f"* (a_t/a_p)^{_paper_fmt_value(value_by_name['kLa a_t/a_p exponent'])} "
            f"* (sigma_c/sigma_L)^{_paper_fmt_value(value_by_name['kLa sigma_c/sigma_L exponent'])} "
            f"* D_L*a_t/(d_p*correction)"
        )
    kga = (
        f"kGa = {_paper_fmt_value(value_by_name['kGa C'])} * Re_G^{_paper_fmt_value(value_by_name['kGa Re_G exponent'])} "
        f"* Re_L^{_paper_fmt_value(value_by_name['kGa Re_L exponent'])} "
        f"* Gr_G^{_paper_fmt_value(value_by_name['kGa Gr_G exponent'])} "
        f"* We_L^{_paper_fmt_value(value_by_name['kGa We_L exponent'])} "
        f"* (a_t/a_p)^{_paper_fmt_value(value_by_name['kGa a_t/a_p exponent'])} "
        f"* D_G*a_t^2/correction_g"
    )
    enhancement_text = str(design.get("liquid_enhancement_text", "E"))
    if enhancement_text == "1":
        kga_formula = "KGa = 1/(1/kGa + H_conc/kLa); Sh = KGa/(D_G*a_t^2)"
    else:
        kga_formula = f"KGa = 1/(1/kGa + H_conc/({enhancement_text}*kLa)); Sh = KGa/(D_G*a_t^2)"
    return kla + "\n" + kga + "\n" + kga_formula


def paper_equation_refit_pareto_front(metrics_df: pd.DataFrame) -> pd.DataFrame:
    plot_df = metrics_df.loc[
        np.isfinite(metrics_df["complexity"].to_numpy(dtype=float))
        & np.isfinite(metrics_df["R2"].to_numpy(dtype=float))
    ].copy()
    if plot_df.empty:
        return plot_df
    front_indices = []
    complexities = plot_df["complexity"].to_numpy(dtype=float)
    r2_values = plot_df["R2"].to_numpy(dtype=float)
    original_indices = plot_df.index.to_numpy()
    for local_idx, (complexity_value, r2_value) in enumerate(zip(complexities, r2_values)):
        dominates = (
            (complexities <= complexity_value)
            & (r2_values >= r2_value)
            & ((complexities < complexity_value) | (r2_values > r2_value))
        )
        if not bool(dominates.any()):
            front_indices.append(original_indices[local_idx])
    return plot_df.loc[front_indices].sort_values(
        ["complexity", "R2", "plot_order"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)


def run_paper_equation_refit_analysis(
    *,
    excel_path,
    dimensionless_sheet,
    raw_sheet,
    selected_rpb_types,
    selected_species,
    selected_input_cols,
    selected_output_col,
    sr_equation,
    sr_params,
    llmsr_complexity=None,
    refit_maxiter=2000,
) -> dict:
    if selected_output_col != "Sh":
        raise ValueError("Paper_Equations comparison is defined for Sh only. Set selected_output_col = 'Sh'.")

    true_eval_df = prepare_paper_equation_true_eval_df(
        excel_path=excel_path,
        dimensionless_sheet=dimensionless_sheet,
        raw_sheet=raw_sheet,
        selected_rpb_types=selected_rpb_types,
        selected_species=selected_species,
        selected_input_cols=selected_input_cols,
        selected_output_col=selected_output_col,
    )
    y_true_sh = true_eval_df[selected_output_col].to_numpy(dtype=float)
    prediction_df = true_eval_df[["Number", "specie", "RPB-type", selected_output_col]].copy()
    complexity_by_model = {spec["label"]: paper_equation_formula_complexity(spec) for spec in paper_equation_specs}
    llmsr_complexity_value = np.nan if llmsr_complexity is None else int(llmsr_complexity)

    x_values = true_eval_df[list(selected_input_cols)].to_numpy(dtype=float)
    sr_pred = np.asarray(
        sr_equation(*[x_values[:, idx] for idx in range(x_values.shape[1])], np.asarray(sr_params, dtype=float)),
        dtype=float,
    ).reshape(-1)
    prediction_df["LLM-SR"] = sr_pred
    metric_rows = [{
        "model": "LLM-SR",
        "plot_order": 0,
        "complexity": llmsr_complexity_value,
        **paper_equation_metrics_row(y_true_sh, sr_pred),
    }]
    base_prediction_cache = {}
    for spec in paper_equation_specs:
        pred = np.asarray([predict_paper_equation_sh(row, spec) for _, row in true_eval_df.iterrows()], dtype=float)
        base_prediction_cache[spec["label"]] = pred
        prediction_df[spec["label"]] = pred
        if spec.get("show_original", True):
            metric_rows.append({
                "model": spec["label"],
                "plot_order": spec["plot_order"],
                "complexity": complexity_by_model[spec["label"]],
                **paper_equation_metrics_row(y_true_sh, pred),
            })

    true_metrics_df = pd.DataFrame(metric_rows).sort_values(
        "plot_order", ascending=True, na_position="last"
    ).reset_index(drop=True)

    refit_metric_rows = [{
        "model": "LLM-SR",
        "plot_order": 0,
        "complexity": llmsr_complexity_value,
        "n_params": 0,
        "refit_success": np.nan,
        **paper_equation_metrics_row(y_true_sh, sr_pred),
    }]
    refit_formula_texts = []
    refit_designs = []
    for spec in paper_equation_specs:
        if spec.get("show_refit", True):
            refit_designs.append((spec, _paper_formula_design(spec, true_eval_df)))

    shared_kga_results = {}
    shared_kga_param_defs = None
    shared_kga_params = None
    shared_kga_opt = None
    two_film_designs = [design for _, design in refit_designs if design["kind"] == "two_film"]
    shared_kga_results, shared_kga_param_defs, shared_kga_params, shared_kga_opt = _fit_paper_refit_two_film_shared_kga(y_true_sh, two_film_designs, refit_maxiter=refit_maxiter)

    refit_label = "least_squares"
    for spec, design in refit_designs:
        if design["kind"] == "two_film":
            fitted_pred, fitted_params, opt = shared_kga_results[design["model"]]
        else:
            fitted_pred, fitted_params, opt = _fit_paper_refit_formula(
                y_true_sh,
                design,
                refit_maxiter=refit_maxiter,
            )
        prediction_df[f"{spec['label']} ({refit_label})"] = fitted_pred
        refit_metric_rows.append({
            "model": spec["label"],
            "plot_order": spec["plot_order"],
            "complexity": complexity_by_model[spec["label"]],
            "n_params": int(len(fitted_params)),
            "refit_success": bool(opt.success) if opt is not None else False,
            **paper_equation_metrics_row(y_true_sh, fitted_pred),
        })
        refit_formula_texts.append(f"{spec['label']}\n{format_paper_equation_refit_formula(design, fitted_params)}")

    refit_metrics_df = pd.DataFrame(refit_metric_rows).sort_values(
        "plot_order", ascending=True, na_position="last"
    ).reset_index(drop=True)

    return {
        "true_eval_df": true_eval_df,
        "sr_paper_equation_true_metrics_df": true_metrics_df,
        "sr_paper_equation_refit_metrics_df": refit_metrics_df,
        "sr_paper_equation_true_predictions_df": prediction_df,
        "sr_paper_equation_refit_predictions_df": prediction_df,
        "sr_paper_equation_refit_pareto_df": paper_equation_refit_pareto_front(refit_metrics_df),
        "base_prediction_cache": base_prediction_cache,
        "paper_equation_complexity_by_model": complexity_by_model,
        "refit_formula_texts": refit_formula_texts,
        "refit_designs": refit_designs,
        "shared_kga_results": shared_kga_results,
        "shared_kga_param_defs": shared_kga_param_defs,
        "shared_kga_params": shared_kga_params,
        "shared_kga_opt": shared_kga_opt,
    }
