# Units:
# - T: K (when a formula uses t, t = T - 273.15 in degC)
# - P: Pa
# - M: mol/L
# - y: CO2 mole fraction in gas (0-1)

import math
import json
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from scipy.optimize import root_scalar
from xgboost import XGBRegressor

molar_mass = {"H2O": 18.015, "NaOH": 40.0, "MEA": 61.09, "DEA": 105.14, "MDEA": 119.17, "DETA": 103.17}
xgb_model_cache = {}
xgb_model_specs = {
    "sigma": {
        "sheet_name": "sigma",
        "model_filename": "_sigma_model.json",
        "meta_attr_name": "sigma_meta",
        "target_col": "sigma",
        "species_order": ("MEA", "DETA", "DEA", "MDEA"),
    },
    "rho": {
        "sheet_name": "rho",
        "model_filename": "_rho_model.json",
        "meta_attr_name": "rho_meta",
        "target_col": "rho",
        "y_transform": lambda s: 1.0 / (s * 1e6),
    },
    "mu": {
        "sheet_name": "mu",
        "model_filename": "_mu_model.json",
        "meta_attr_name": "mu_meta",
        "target_col": "mu",
        "rename_map": {"T": "t", "x1": "x"},
        "y_transform": lambda s: s / 1e6,
    },
    "pH": {
        "sheet_name": "pH",
        "model_filename": "_pH_model.json",
        "meta_attr_name": "pH_meta",
        "target_col": "pH",
        "species_order": ("NaOH", "MEA", "MDEA", "DETA"),
        "rename_map": {"T": "t", "x1": "x"},
    },
}

def Mass_Fraction_to_Molarity(specie, w, T):
    return 1000.0 * Density("Liquid", specie, T=T, w=w) * w / molar_mass[specie]  # mol/L

def Concentration_to_Faction(kind, specie, M=None, w=None, T=None):
    if kind == "Mass":  # M (mol/L) -> w (mass fraction, 0-1)
        if M is None or T is None:
            raise ValueError("Need M (mol/L) and T (K).")
        if M == 0:
            return 0.0

        def f(w_):
            return w_ - (M * molar_mass[specie]) / (1000.0 * Density("Liquid", specie, T=T, w=w_))
        if f(0.0) == 0:
            return 0.0
        if f(0.999999) == 0:
            return 0.999999
        if f(0.0) * f(0.999999) > 0:
            raise ValueError("M is too large (no solution for mass fraction w in [0,1]).")
        return float(root_scalar(f, bracket=(0.0, 0.999999), method="brentq", xtol=1e-12, rtol=1e-12, maxiter=200).root)

    if kind == "Molar":  # w (mass fraction, 0-1) -> x (mole fraction, 0-1)
        if w is None:
            raise ValueError("Need w (mass fraction).")
        return (w / molar_mass[specie]) / (w / molar_mass[specie] + (1 - w) / molar_mass["H2O"])
    raise ValueError(f"Unsupported kind for Concentration_to_Faction: {kind}")

def Viscosity(kind, phase, specie, T, P=None, y=None, M=None, w=None):
    # kind == "Dynamic":
    # - Liquid: returns mu in mPa.s
    # - Gas: returns mu in Pa.s
    # kind == "Kinematic": returns nu in m^2/s
    if kind == "Dynamic":
        if phase == "Gas":
            if specie != "CO2":
                raise ValueError(f"Unsupported specie for gas viscosity: {specie}")
            if y is None:
                raise ValueError("Gas viscosity needs y (CO2 mole fraction).")
            y = max(0.0, min(1.0, float(y)))
            mu_CO2 = 1.37e-5 * (T / 273.0) ** 1.5 * 495.0 / (T + 222.0)
            mu_N2 = 1.663e-5 * (T / 273.0) ** 1.5 * 380.0 / (T + 107.0)
            phi_CO2_N2 = (1.0 + 0.8932 * math.sqrt(mu_CO2 / mu_N2)) ** 2 / math.sqrt(0.5685)
            phi_N2_CO2 = (1.0 + 1.1196 * math.sqrt(mu_N2 / mu_CO2)) ** 2 / math.sqrt(3.0921)
            return (y * mu_CO2) / (y + (1.0 - y) * phi_CO2_N2) + ((1.0 - y) * mu_N2) / ((1.0 - y) + y * phi_N2_CO2)  # Pa.s

        if phase == "Liquid":
            t = T - 273.15
            if specie == "H2O":
                return (246 + t) / ((5.59e-2 * t + 5.28) * t + 137.37)  # t: degC, output: mPa.s
            mu_w = Viscosity("Dynamic", "Liquid", "H2O", T)  # mPa.s
            if specie == "NaOH":
                if w is None:
                    w = Concentration_to_Faction("Mass", "NaOH", M=M, T=T)
                exponent = ((448.46 * w ** (8.71e-3) - 431.97) / (1 + 0.016 * t)) / (1 + 104.01 * w**4.64)
                return (mu_w ** (1 - w)) * (math.exp(exponent) ** w)  # mPa.s
            if specie == "MEA":
                if w is None:
                    w = Concentration_to_Faction("Mass", "MEA", M=M, T=T)
                Omega = 100.0 * w
                return math.exp(((21.186 * Omega + 2373.0) * Omega) / (T**2)) * mu_w  # mPa.s
            if specie == "DEA":
                if w is None:
                    w = Concentration_to_Faction("Mass", "DEA", M=M, T=T)
                Omega = 100.0 * w
                return math.exp((((-0.0724 * Omega - 3.4363) * T + (54.319 * Omega + 3628.0)) * Omega) / (T**2)) * mu_w  # mPa.s
            if specie == "MDEA":
                if w is None:
                    w = Concentration_to_Faction("Mass", "MDEA", M=M, T=T)
                Omega = 100.0 * w
                return math.exp((((0.4315 - 0.1944 * Omega) * T + (80.684 * Omega + 2889.1)) * Omega) / (T**2)) * mu_w  # mPa.s
            if specie == "DETA":
                if w is None:
                    w = Concentration_to_Faction("Mass", "DETA", M=M, T=T)
                x = Concentration_to_Faction("Molar", "DETA", w=w)
                return predict_xgb_property("mu", t=t, x=x)  # mPa.s
            raise ValueError(f"Unsupported specie for Viscosity(kind='Dynamic', phase='Liquid'): {specie}")
        raise ValueError(f"Unsupported phase for Viscosity(kind='Dynamic'): {phase}")
    if kind == "Kinematic":
        if phase == "Gas":
            if P is None or y is None:
                raise ValueError("Gas kinematic viscosity needs P (Pa) and y (CO2 mole fraction).")
            mu = Viscosity("Dynamic", "Gas", specie, T, y=y)  # Pa.s
            rho = Density("Gas", specie, P=P, T=T, y=y)  # kg/m^3
            return mu / rho  # m^2/s
        if phase == "Liquid":
            mu = Viscosity("Dynamic", "Liquid", specie, T, M=M, w=w)  # mPa.s
            rho = Density("Liquid", specie, T=T, M=M, w=w)  # g/mL
            return (mu / rho) * 1e-6  # m^2/s
        raise ValueError(f"Unsupported phase for Viscosity(kind='Kinematic'): {phase}")
    raise ValueError(f"Unsupported kind for Viscosity: {kind}")

def Density(phase, specie, P=None, T=None, y=None, M=None, w=None):
    if phase == "Gas":
        if P is None or T is None or y is None:
            raise ValueError("Gas density needs P (Pa), T (K) and y (-).")
        if specie == "CO2":
            # CO2/N2 mixture density (kg/m^3), y is CO2 mole fraction
            return P * (28.0134 + 16.0 * y) / (8314.46 * T)
        if specie == "H2S":
            # H2S/N2 mixture density (kg/m^3), y is H2S mole fraction
            return P * (28.0134 + 6.0676 * y) / (8314.46 * T)
    if phase == "Liquid":
        t = T - 273.15
        if specie == "H2O":
            return ((((((-2.81e-10 * t + 1.06e-7) * t - 4.62e-5) * t - 0.008) * t + 16.945) * t + 999.839)) / ((1 + 0.01687985 * t) * 1e3)  # t: degC output: g/mL
        rho_w = Density("Liquid", "H2O", T=T)  # g/mL
        if specie == "NaOH":
            if w is None:
                w = Concentration_to_Faction("Mass", "NaOH", M=M, T=T)
            denom = (319.02 * w + 528.59) * math.exp((t + 765.97) ** 2 * 1e-6) * w - 0.1 + 3.5e-4 * t
            return 1.0 / ((1.0 - w) / rho_w + w / denom)  # g/mL
        if specie == "MEA":
            if w is None:
                w = Concentration_to_Faction("Mass", "MEA", M=M, T=T)
            x = Concentration_to_Faction("Molar", "MEA", w=w)
            rho_MEA = -5.35e-7 * T**2 - 4.51e-4 * T + 1.19451
            return (61.09 * x + 18.015 * (1 - x)) / (x * 61.09 / rho_MEA + (1 - x) * 18.015 / rho_w - 1.8218 * x * (1 - x))  # g/mL
        if specie == "DEA":
            if w is None:
                w = Concentration_to_Faction("Mass", "DEA", M=M, T=T)
            x = Concentration_to_Faction("Molar", "DEA", w=w)
            rho_DEA = -6.91e-7 * T**2 - 2.07e-4 * T + 1.21708
            return (105.14 * x + 18.015 * (1 - x)) / (x * 105.14 / rho_DEA + (1 - x) * 18.015 / rho_w - 2.9657 * x * (1 - x))  # g/mL
        if specie == "MDEA":
            if w is None:
                w = Concentration_to_Faction("Mass", "MDEA", M=M, T=T)
            x = Concentration_to_Faction("Molar", "MDEA", w=w)
            rho_MDEA = -4.86e-7 * T**2 - 4.25e-4 * T + 1.20528
            return (119.17 * x + 18.015 * (1 - x)) / (x * 119.17 / rho_MDEA + (1 - x) * 18.015 / rho_w - 6.65 * x * (1 - x))  # g/mL
        if specie == "DETA":
            if w is None:
                w = Concentration_to_Faction("Mass", "DETA", M=M, T=T)
            x = Concentration_to_Faction("Molar", "DETA", w=w)
            return predict_xgb_property("rho", t=t, x=x)  # g/mL
    raise ValueError(f"Unsupported (phase, specie) for Density: ({phase}, {specie})")

def fit_xgb_model(features, target):
    model = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.05, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0, objective="reg:squarederror", random_state=0)
    model.fit(features, target)
    prediction = model.predict(features)
    train_metrics = {"r2": float(r2_score(target, prediction)), "rmse": float(root_mean_squared_error(target, prediction))}
    return model, train_metrics

def load_xgb_model(sheet_name, model_filename, meta_attr_name, target_col, species_order=None, rename_map=None, y_transform=None):
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "propertiesdata.xlsx")
    model_path = os.path.join(base_dir, model_filename)

    def model_is_fresh(path):
        if not os.path.exists(path):
            return False
        return os.path.getmtime(path) >= os.path.getmtime(data_path)
    def apply_meta(meta):
        if species_order is None:
            x_bounds = (float(meta["x"][0]), float(meta["x"][1]))
            t_bounds = (float(meta["t"][0]), float(meta["t"][1]))
            return x_bounds, t_bounds, meta.get("train_metrics", None)
        order = tuple(meta.get("species_order", []))
        if order != tuple(species_order):
            raise ValueError(f"{meta_attr_name} species_order mismatch: {order} vs {tuple(species_order)}")
        x_bounds = {}
        t_bounds = {}
        for specie in species_order:
            if specie not in meta:
                raise KeyError(f"{meta_attr_name} missing specie bounds: {specie}")
            x_min, x_max = meta[specie]["x"]
            t_min, t_max = meta[specie]["t"]
            x_bounds[specie] = (float(x_min), float(x_max))
            t_bounds[specie] = (float(t_min), float(t_max))
        return x_bounds, t_bounds, meta.get("train_metrics", None)
    if model_is_fresh(model_path):
        try:
            model = XGBRegressor()
            model.load_model(model_path)
            meta = json.loads(model.get_booster().attr(meta_attr_name))
            x_bounds, t_bounds, train_metrics = apply_meta(meta)
            return model, x_bounds, t_bounds, train_metrics
        except Exception as e:
            warnings.warn(f"Failed to load cached {sheet_name} XGB model; will retrain. Reason: {e!r}")
    df = pd.read_excel(data_path, sheet_name=sheet_name)
    if rename_map is not None:
        df = df.rename(columns=rename_map)
    required_cols = {"t", "x", target_col}
    if species_order is not None:
        required_cols.add("specie")
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        raise ValueError(f"{sheet_name} sheet missing columns: {sorted(missing_cols)}")
    target = df[target_col].astype(float)
    if y_transform is not None:
        target = y_transform(target)
    target = target.to_numpy()
    if species_order is None:
        features = df[["t", "x"]].astype(float).to_numpy()
        x_bounds = (float(df["x"].min()), float(df["x"].max()))
        t_bounds = (float(df["t"].min()), float(df["t"].max()))
        meta = {"x": [x_bounds[0], x_bounds[1]], "t": [t_bounds[0], t_bounds[1]]}
    else:
        onehot = pd.get_dummies(df["specie"])
        missing_species = [specie for specie in species_order if specie not in onehot.columns]
        if missing_species:
            raise ValueError(f"{sheet_name} sheet missing specie rows for: {missing_species}")
        onehot = onehot[list(species_order)].astype(float)
        features = pd.concat([df[["t", "x"]].astype(float), onehot], axis=1).to_numpy()
        x_bounds = {}
        t_bounds = {}
        meta = {"species_order": list(species_order)}
        for specie in species_order:
            sub = df[df["specie"] == specie]
            x_range = (float(sub["x"].min()), float(sub["x"].max()))
            t_range = (float(sub["t"].min()), float(sub["t"].max()))
            x_bounds[specie] = x_range
            t_bounds[specie] = t_range
            meta[specie] = {"x": [x_range[0], x_range[1]], "t": [t_range[0], t_range[1]]}
    model, train_metrics = fit_xgb_model(features, target)
    meta["train_metrics"] = train_metrics
    try:
        model.get_booster().set_attr(**{meta_attr_name: json.dumps(meta, ensure_ascii=True)})
        model.save_model(model_path)
    except Exception as e:
        warnings.warn(f"Failed to save {sheet_name} XGB model to {model_path!r}. Reason: {e!r}")
    return model, x_bounds, t_bounds, train_metrics

def get_xgb_bundle(name):
    if name not in xgb_model_cache:
        if name not in xgb_model_specs:
            raise ValueError(f"Unsupported XGBoost property model: {name}")
        spec = xgb_model_specs[name]
        model, x_bounds, t_bounds, train_metrics = load_xgb_model(**spec)
        xgb_model_cache[name] = {
            "model": model,
            "x_bounds": x_bounds,
            "t_bounds": t_bounds,
            "train_metrics": train_metrics,
            "species_order": spec.get("species_order"),
        }
    return xgb_model_cache[name]

def predict_xgb_property(name, t, x, specie=None):
    bundle = get_xgb_bundle(name)
    model = bundle["model"]
    species_order = bundle["species_order"]

    if species_order is None:
        t = max(bundle["t_bounds"][0], min(bundle["t_bounds"][1], t))
        x = max(bundle["x_bounds"][0], min(bundle["x_bounds"][1], x))
        return float(model.predict([[t, x]])[0])
    if specie not in species_order:
        raise ValueError(f"{name} model does not support specie: {specie}")
    t_min, t_max = bundle["t_bounds"][specie]
    x_min, x_max = bundle["x_bounds"][specie]
    t = max(t_min, min(t_max, t))
    x = max(x_min, min(x_max, x))
    onehot = [1.0 if specie == item else 0.0 for item in species_order]
    return float(model.predict([[t, x, *onehot]])[0])

def Surface_Tension(specie, T, M=None, w=None, x=None):
    if specie in ("H2O", "NaOH"):
        return 0.2358 * (1 - T / 647.096) ** 1.256 * (1 - 0.625 * (1 - T / 647.096))  # N/m
    if specie in ("MEA", "DEA", "MDEA", "DETA"):
        if x is None:
            if w is None:
                if M is None:
                    raise ValueError("Amine surface tension needs M (mol/L), w (mass fraction) or x (mole fraction).")
                w = Concentration_to_Faction("Mass", specie, M=M, T=T)
            x = Concentration_to_Faction("Molar", specie, w=w)
        t = T - 273.15
        return predict_xgb_property("sigma", t=t, x=x, specie=specie)  # N/m
    raise ValueError(f"Unsupported specie for Surface_Tension: {specie}")

def Diffusion_Coefficient(phase, solute, specie, T, P=None, M=None, w=None):
    if phase == "Gas":
        if specie == "CO2":
            if P is None:
                raise ValueError("Gas diffusion needs P (Pa).")
            return (0.00143 * T**1.75 * math.sqrt(1 / 44.01 + 1 / 28.013)) / ((P / 101325) * ((math.sqrt(6.9) + math.sqrt(7.9)) ** 2)) * 1e-4  # m^2/s
    if phase == "Liquid":
        if solute == "CO2":
            if specie == "H2O":
                return 2.35e-6 * math.exp(-2119 / T)  # m^2/s
            if specie == "NaOH":
                if M is None and w is None:
                    raise ValueError("NaOH diffusion needs M (mol/L) or w (mass fraction).")
                mu_NaOH = Viscosity("Dynamic", "Liquid", "NaOH", T, M=M, w=w)  # mPa.s
                return 13.26e-9 / (mu_NaOH**1.14 * (34.5**0.589))  # m^2/s
            if specie in ("MEA", "DEA", "MDEA"):
                if M is None:
                    raise ValueError("Amine diffusion needs M (mol/L).")
                D_L_H2O = 2.35e-6 * math.exp(-2119 / T)  # m^2/s, CO2 in H2O
                D_N2O_H2O = 5.07e-6 * math.exp(-2371 / T)  # m^2/s, N2O in H2O
                if specie == "MEA":
                    D_N2O_i = (5.07e-6 + 8.65e-7 * M + 2.78e-7 * M**2) * math.exp(-(2371 + 93.4 * M) / T)
                elif specie == "DEA":
                    D_N2O_i = (5.07e-6 + 2.17e-6 * M + 2.29e-6 * M**2) * math.exp(-(2371 + 292 * M) / T)
                else:  # MDEA
                    D_N2O_i = (5.07e-6 + 1.31e-6 * M + 8.73e-8 * M**2) * math.exp(-(2371 + 150 * M) / T)
                return (D_L_H2O * D_N2O_i) / D_N2O_H2O  # m^2/s
            if specie == "DETA":
                if M is None and w is None:
                    raise ValueError("DETA diffusion needs M (mol/L) or w (mass fraction).")
                D_L_H2O = 2.35e-6 * math.exp(-2119 / T)  # m^2/s, CO2 in H2O
                mu_H2O = Viscosity("Dynamic", "Liquid", "H2O", T)  # mPa.s
                mu_DETA = Viscosity("Dynamic", "Liquid", "DETA", T, M=M, w=w)  # mPa.s
                return D_L_H2O * (mu_H2O / mu_DETA) ** 0.8  # m^2/s
        if solute == "H2S":
            if specie == "H2O":
                mu_H2O = Viscosity("Dynamic", "Liquid", "H2O", T) * 1e-3  # Pa.s
                D_H2S_H2O_cm2_s = 2.1999e-9 * T / (mu_H2O**0.725)  # cm^2/s
                return D_H2S_H2O_cm2_s * 1e-4  # m^2/s
            if specie == "MDEA":
                if M is None and w is None:
                    raise ValueError("MDEA diffusion needs M (mol/L) or w (mass fraction).")
                D_H2S_H2O = Diffusion_Coefficient("Liquid", "H2S", "H2O", T)  # m^2/s
                mu_H2O = Viscosity("Dynamic", "Liquid", "H2O", T)  # mPa.s
                mu_MDEA = Viscosity("Dynamic", "Liquid", "MDEA", T, M=M, w=w)  # mPa.s
                return D_H2S_H2O * (mu_H2O / mu_MDEA) ** 0.8  # m^2/s
        raise ValueError(f"Unsupported (solute, specie) for liquid diffusion: ({solute}, {specie})")
    raise ValueError(f"Unsupported (phase, specie) for Diffusion_Coefficient: ({phase}, {specie})")

def Henry_Cofficient(solute, specie, basis, T, P=None, M=None, w=None):
    if solute == "H2S":
        Hscp = 1.0e-3 * math.exp(2100.0 * (1.0 / T - 1.0 / 298.15))  # Hscp: C_L* = Hscp*p, mol/(m^3·Pa)
        if basis == "conc":
            return 1.0 / (8.314462618 * T * Hscp)  # H = C_G*/C_L*, dimensionless
        if basis == "mole":
            if specie == "H2O":
                rho = Density("Liquid", "H2O", T=T)  # g/mL
                C_total = 1.0e6 * rho / molar_mass["H2O"]  # mol/m3
            else:
                if w is None:
                    w = Concentration_to_Faction("Mass", specie, M=M, T=T)
                rho = Density("Liquid", specie, T=T, M=M, w=w)  # g/mL
                C_total = 1.0e6 * rho * (w / molar_mass[specie] + (1.0 - w) / molar_mass["H2O"])  # mol/m3
            return C_total / (P * Hscp)  # Hy = y*/x, dimensionless

    if solute == "CO2":
        k_H = 0.035 * math.exp(2400.0 * (1.0 / T - 1.0 / 298.15))  # k_H: molality = k_H*p_bar, mol/(kg water·bar)
        if basis == "conc":
            return 1.0 / (0.01 * 8.314462618 * T * k_H)  # H = C_G*/C_L*, dimensionless
        if basis == "mole":
            if specie == "H2O":
                rho = Density("Liquid", "H2O", T=T)  # g/mL
                C_total = 1.0e6 * rho / molar_mass["H2O"]  # mol/m3
                water_kg_m3 = 1000.0 * rho  # kg water/m3
            else:
                if w is None:
                    w = Concentration_to_Faction("Mass", specie, M=M, T=T)
                rho = Density("Liquid", specie, T=T, M=M, w=w)  # g/mL
                C_total = 1.0e6 * rho * (w / molar_mass[specie] + (1.0 - w) / molar_mass["H2O"])  # mol/m3
                water_kg_m3 = 1000.0 * rho * (1.0 - w)  # kg water/m3
            return C_total / (water_kg_m3 * k_H * (P / 1.0e5))  # Hy = y*/x, dimensionless
    raise ValueError(f"Unsupported solute for Henry_Cofficient: {solute}")

def Rate_Constant(specie, T, M, w=None):
    # First-order rate constant k1,app (1/s)
    if M == 0:
        return 0.0
    if specie == "NaOH":
        return (10 ** (0.221 * M - 0.016 * M**2)) * (10 ** (11.895 - 2382 / T)) * M
    if specie == "MEA":
        if w is None:
            w = Concentration_to_Faction("Mass", "MEA", M=M, T=T)
        rho = Density("Liquid", "MEA", T=T, w=w)  # g/mL
        c_H2O = (1 - w) * 1000.0 * rho / 18.015  # mol/L
        k_MEA = 4.61e9 * math.exp(-4412 / T)
        k_H2O = 4.55e6 * math.exp(-3287 / T)
        return (k_MEA * M + k_H2O * c_H2O) * M
    if specie == "DEA":
        return math.exp(24.515 - 5411.3 / T) * M
    if specie == "MDEA":
        return 1.78e10 * math.exp(-6441.9 / T) * M
    if specie == "DETA":
        if w is None:
            w = Concentration_to_Faction("Mass", "DETA", M=M, T=T)
        rho = Density("Liquid", "DETA", T=T, w=w)  # g/mL
        c_H2O = (1 - w) * 1000.0 * rho / 18.015  # mol/L
        k_DETA = 7.4692e9 * math.exp(-3869.3 / T)
        k_H2O = 2.0384e7 * math.exp(-3450.4 / T)
        return (k_DETA * M + k_H2O * c_H2O) * M
    raise ValueError(f"Unsupported specie for Rate_Constant: {specie}")

def Dimensionless_Numbers(kind, RPB_type=None, r1=None, r2=None, h=None, a_t=None, epsilon=None, T=None, P=None, Q_G=None, Q_L=None, omega=None, y=None, KGa=None, specie=None, M=None, w=None, x=None, solute="CO2"):
    """Dimensionless numbers (by kind).

    Required input units:
    - r1, r2, h: m
    - a_t: 1/m
    - epsilon: -
    - T: K
    - P: Pa
    - Q_G, Q_L: m^3/s
    - omega: rad/s
    - y: CO2 mole fraction in inlet gas (0-1)
    - KGa: 1/s
    - M: absorbent concentration c_L (mol/L)
    - w: absorbent mass fraction (0-1). Optional but recommended to avoid repeated root solving.
    - x: absorbent mole fraction (0-1). Optional.
    - solute: solute species in liquid diffusivity calculations, default "CO2"
    """
    if kind == "Reynolds_Gas":
        if any(v is None for v in (RPB_type, r1, r2, h, a_t, epsilon, Q_G, T, P, y)):
            raise ValueError("Reynolds_Gas needs RPB_type, r1, r2, h, a_t, epsilon, Q_G, T, P, y.")
        d_e = 4.0 * epsilon / a_t  # m
        if RPB_type == "Counter":
            u_Gf = Q_G / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        elif RPB_type == "Cross":
            u_Gf = Q_G / (math.pi * (r2**2 - r1**2))  # m/s
        else:
            raise ValueError("RPB_type must be 'Counter' or 'Cross'.")
        u_G = u_Gf / epsilon  # m/s
        nu_G = Viscosity("Kinematic", "Gas", "CO2", T, P=P, y=y)  # m^2/s
        return d_e * u_G / nu_G
    if kind == "Reynolds_Gas_Chen":
        if any(v is None for v in (RPB_type, r1, r2, h, a_t, Q_G, T, P, y)):
            raise ValueError("Reynolds_Gas_Chen needs RPB_type, r1, r2, h, a_t, Q_G, T, P, y.")
        if RPB_type == "Counter":
            u_Gf = Q_G / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        elif RPB_type == "Cross":
            u_Gf = Q_G / (math.pi * (r2**2 - r1**2))  # m/s
        else:
            raise ValueError("RPB_type must be 'Counter' or 'Cross'.")
        rho_G = Density("Gas", "CO2", P=P, T=T, y=y)  # kg/m^3
        G = rho_G * u_Gf  # kg/(m^2*s)
        mu_G = Viscosity("Dynamic", "Gas", "CO2", T, y=y)  # Pa.s
        return G / (a_t * mu_G)
    if kind == "Reynolds_Liquid_Chen":
        if any(v is None for v in (r1, r2, h, a_t, Q_L, T, specie, M)):
            raise ValueError("Reynolds_Liquid_Chen needs r1, r2, h, a_t, Q_L, T, specie, M.")
        u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
        L = rho_L * u_Lf  # kg/(m^2*s)
        mu_L = Viscosity("Dynamic", "Liquid", specie, T, M=M, w=w) * 1e-3  # Pa.s
        return L / (a_t * mu_L)
    if kind == "Reynolds_Liquid":
        if any(v is None for v in (r1, r2, h, a_t, epsilon, Q_L, T, specie, M)):
            raise ValueError("Reynolds_Liquid needs r1, r2, h, a_t, epsilon, Q_L, T, specie, M.")
        d_e = 4.0 * epsilon / a_t  # m
        u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        u_L = u_Lf / epsilon  # m/s
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        return d_e * u_L / nu_L
    if kind == "Reynolds_omega":
        if any(v is None for v in (r1, r2, omega, T, specie, M)):
            raise ValueError("Reynolds_omega needs r1, r2, omega, T, specie, M.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        return omega * (r_avg**2) / nu_L
    if kind == "Schmidt_Liquid":
        if T is None or specie is None or M is None:
            raise ValueError("Schmidt_Liquid needs T, specie, M.")
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        D_L = Diffusion_Coefficient("Liquid", solute, specie, T, M=M, w=w)  # m^2/s
        return nu_L / D_L
    if kind == "Schmidt_Gas":
        if any(v is None for v in (T, P, y)):
            raise ValueError("Schmidt_Gas needs T, P, y.")
        nu_G = Viscosity("Kinematic", "Gas", "CO2", T, P=P, y=y)  # m^2/s
        D_G = Diffusion_Coefficient("Gas", "CO2", "CO2", T, P=P)  # m^2/s
        return nu_G / D_G
    if kind == "pH":
        if any(v is None for v in (T, specie)):
            raise ValueError("pH needs T and specie.")
        if specie not in ("NaOH", "MEA", "MDEA", "DETA"):
            raise ValueError(f"Unsupported specie for pH: {specie}")
        if x is None:
            if w is None:
                if M is None:
                    raise ValueError("pH needs M (mol/L), w (mass fraction) or x (mole fraction).")
                w = Concentration_to_Faction("Mass", specie, M=M, T=T)
            x = Concentration_to_Faction("Molar", specie, w=w)
        t = T - 273.15  # degC
        return predict_xgb_property("pH", t=t, x=x, specie=specie)  # -
    if kind == "Weber_Liquid":
        if any(v is None for v in (r1, r2, h, a_t, epsilon, Q_L, T, specie, M)):
            raise ValueError("Weber_Liquid needs r1, r2, h, a_t, epsilon, Q_L, T, specie, M.")
        d_e = 4.0 * epsilon / a_t  # m
        u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        u_L = u_Lf / epsilon  # m/s
        rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
        sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
        return rho_L * (u_L**2) * d_e / sigma_L
    if kind in ("Laplace_Liquid", "La_L"):
        if any(v is None for v in (a_t, epsilon, T, specie, M)):
            raise ValueError("Laplace_Liquid needs a_t, epsilon, T, specie, M.")
        d_e = 4.0 * epsilon / a_t  # m
        rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
        return sigma_L * d_e / (rho_L * (nu_L**2))
    if kind == "Weber_Liquid_Chen":
        if any(v is None for v in (r1, r2, h, a_t, Q_L, T, specie, M)):
            raise ValueError("Weber_Liquid_Chen needs r1, r2, h, a_t, Q_L, T, specie, M.")
        u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
        L = rho_L * u_Lf  # kg/(m^2*s)
        sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
        return (L**2) / (rho_L * a_t * sigma_L)
    if kind == "Grashof":
        if any(v is None for v in (r1, r2, omega, T, P, y)):
            raise ValueError("Grashof needs r1, r2, omega, T, P, y.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        nu_G = Viscosity("Kinematic", "Gas", "CO2", T, P=P, y=y)  # m^2/s
        return (omega**2) * r_avg * ((r2 - r1) ** 3) / (nu_G**2)
    if kind == "Grashof_Gas_Chen":
        if any(v is None for v in (r1, r2, omega, a_t, epsilon, T, P, y)):
            raise ValueError("Grashof_Gas_Chen needs r1, r2, omega, a_t, epsilon, T, P, y.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        d_p = 6.0 * (1.0 - epsilon) / (a_t * 0.11)  # m
        nu_G = Viscosity("Kinematic", "Gas", "CO2", T, P=P, y=y)  # m^2/s
        return (d_p**3) * (omega**2) * r_avg / (nu_G**2)
    if kind == "Grashof_Liquid_Chen":
        if any(v is None for v in (r1, r2, omega, a_t, epsilon, T, specie, M)):
            raise ValueError("Grashof_Liquid_Chen needs r1, r2, omega, a_t, epsilon, T, specie, M.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        d_p = 6.0 * (1.0 - epsilon) / (a_t * 0.11)  # m
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        return (d_p**3) * (omega**2) * r_avg / (nu_L**2)
    if kind == "Mr":
        if any(v is None for v in (Q_L, Q_G, M, P, T, y)):
            raise ValueError("Mr needs Q_L, Q_G, M, P, T, y.")
        R = 8.31446  # J/(mol*K)
        c_G = y * P / (R * T) / 1000.0  # mol/L
        return (Q_L * M) / (Q_G * c_G)
    if kind == "gamma":
        if any(v is None for v in (r1, r2)):
            raise ValueError("gamma needs r1, r2.")
        return (r2 - r1) / r1
    if kind == "Ha":
        if any(v is None for v in (Q_L, omega, r1, r2, T, specie, M)):
            raise ValueError("Ha needs Q_L, omega, r1, r2, T, specie, M.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        D_L = Diffusion_Coefficient("Liquid", solute, specie, T, M=M, w=w)  # m^2/s
        k1_app = Rate_Constant(specie, T, M, w=w)  # 1/s
        delta = (3.0 * (Q_L / (2.0 * math.pi * r_avg)) * (nu_L / (omega * (r_avg**2)))) ** (1.0 / 3.0)  # m
        return delta * math.sqrt(k1_app / D_L)
    if kind == "E":
        Ha = Dimensionless_Numbers("Ha", Q_L=Q_L, omega=omega, r1=r1, r2=r2, T=T, specie=specie, M=M, w=w)
        if abs(Ha) < 1e-12:
            return 1.0
        return Ha / math.tanh(Ha)
    if kind == "Sherwood":
        if any(v is None for v in (KGa, a_t, T, P)):
            raise ValueError("Sherwood needs KGa, a_t, T, P.")
        D_G = Diffusion_Coefficient("Gas", "CO2", "CO2", T, P=P)  # m^2/s
        return KGa / (D_G * (a_t**2))
    if kind == "Da":
        if any(v is None for v in (Q_L, omega, r1, r2, T, specie, M)):
            raise ValueError("Da needs Q_L, omega, r1, r2, T, specie, M.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        k1_app = Rate_Constant(specie, T, M, w=w)  # 1/s
        epsilon_mix = 0.0044 * (omega**3.09) * (r_avg**0.48) * (Q_L**0.23) * ((1.0 / nu_L) ** 0.16)
        t_r = 1.0 / k1_app  # s
        t_m = 17.24 * math.sqrt(nu_L / epsilon_mix)  # s
        return t_r / t_m
    if kind == "Ka":
        if any(v is None for v in (r1, r2, omega, T, specie, M)):
            raise ValueError("Ka needs r1, r2, omega, T, specie, M.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        mu_L = Viscosity("Dynamic", "Liquid", specie, T, M=M, w=w) * 1e-3  # Pa.s
        rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
        sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
        return (mu_L**4) * (omega**2) * r_avg / (rho_L * (sigma_L**3))
    if kind == "HiGee_Factor":
        if any(v is None for v in (r1, r2, omega)):
            raise ValueError("HiGee_Factor needs r1, r2, omega.")
        return 2.0 * (omega**2) * (r1**2 + r1 * r2 + r2**2) / (3.0 * (r1 + r2) * 9.81)
    if kind == "Froude_Liquid":
        if any(v is None for v in (r1, r2, h, a_t, epsilon, Q_L, omega)):
            raise ValueError("Froude_Liquid needs r1, r2, h, a_t, epsilon, Q_L, omega.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        d_p = 6.0 * (1.0 - epsilon) / a_t  # m
        return (Q_L**2) / ((((omega**2) * r_avg)**2) * ((2.0 * math.pi * r_avg * h) ** 2) * d_p)
    if kind == "Absorption_Factor":
        if any(v is None for v in (Q_L, Q_G, T, P, specie, M)):
            raise ValueError("Absorption_Factor needs Q_L, Q_G, T, P, specie, M.")
        H_y = Henry_Cofficient(solute, specie, "mole", T, P=P, M=M, w=w)  # y*/x, dimensionless
        return Q_L / (H_y * Q_G)
    if kind == "Euler":
        if any(v is None for v in (RPB_type, r1, r2, h, a_t, epsilon, Q_G, Q_L, omega, T, P, y, specie, M)):
            raise ValueError("Euler needs RPB_type, r1, r2, h, a_t, epsilon, Q_G, Q_L, omega, T, P, y, specie, M.")
        if RPB_type == "Counter":
            u_Gf = Q_G / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        elif RPB_type == "Cross":
            u_Gf = Q_G / (math.pi * (r2**2 - r1**2))  # m/s
        else:
            raise ValueError("RPB_type must be 'Counter' or 'Cross'.")
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        rho_G = Density("Gas", "CO2", P=P, T=T, y=y)  # kg/m^3
        nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
        u = 0.02107 * (Q_L**0.2279) * (((omega**2) * r_avg) ** 0.5448)
        epsilon_L = 0.039 * ((((omega**2) * r_avg) / 100.0) ** (-0.5)) * ((u / 0.01) ** 0.6) * ((nu_L / 1.0e-6) ** 0.22)
        d = 4.0 * (1.0 - epsilon) / a_t  # m
        deltaP_m = 0.5 * rho_G * ((Q_G / (2.0 * math.pi * h * epsilon_L)) ** 2) * (1.0 / (r1**2) - 1.0 / (r2**2))  # Pa
        deltaP_c = 0.657645 * rho_G * (omega**2) * (r2**2 - r1**2)  # Pa
        deltaP_f = (1.75 * (1.0 - epsilon) * rho_G / (d * (epsilon**3))) * ((Q_G / (2.0 * math.pi * h)) ** 2) * (1.0 / r1 - 1.0 / r2)  # Pa
        deltaP = deltaP_m + deltaP_c + deltaP_f  # Pa
        return deltaP / (rho_G * (u_Gf**2))
    raise ValueError(f"Unsupported kind for Dimensionless_Numbers: {kind}")

def Paper_Equations(Sh_ref=None, kLa_ref=None, kGa_ref=None, RPB_type=None, r1=None, r2=None, h=None, a_t=None, epsilon=None, T=None, P=None, Q_G=None, Q_L=None, omega=None, y=None, specie=None, M=None, w=None, solute="CO2"):
    """Traditional mass-transfer correlations from papers.

    Sh_ref returns Sh from direct Sherwood correlations.
    kLa_ref and kGa_ref return overall KGa from the two-film model.
    """
    if Sh_ref is not None and (kLa_ref is not None or kGa_ref is not None):
        raise ValueError("Use either Sh_ref or kLa_ref/kGa_ref, not both.")
    if Sh_ref is not None:
        if any(v is None for v in (RPB_type, r1, r2, h, a_t, epsilon, T, P, Q_G, Q_L, omega, y, specie, M)):
            raise ValueError("Sh_ref needs RPB_type, r1, r2, h, a_t, epsilon, T, P, Q_G, Q_L, omega, y, specie, M.")
        if Sh_ref == "Liu_1996":
            if RPB_type == "Counter":
                u_Gf = Q_G / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
            elif RPB_type == "Cross":
                u_Gf = Q_G / (math.pi * (r2**2 - r1**2))  # m/s
            else:
                raise ValueError("RPB_type must be 'Counter' or 'Cross'.")
            u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
            rho_G = Density("Gas", solute, P=P, T=T, y=y)  # kg/m^3
            rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
            mu_G = Viscosity("Dynamic", "Gas", solute, T, y=y)  # Pa.s
            mu_L = Viscosity("Dynamic", "Liquid", specie, T, M=M, w=w) * 1e-3  # Pa.s
            nu_G = Viscosity("Kinematic", "Gas", solute, T, P=P, y=y)  # m^2/s
            r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
            d_p = 6.0 * (1.0 - epsilon) / a_t  # m
            Re_Ga = (rho_G * u_Gf) / (a_t * mu_G)
            Re_La = (rho_L * u_Lf) / (a_t * mu_L)
            Gr_G = (d_p**2) * (omega**2) * r_avg / (nu_G**2)
            return 3.111e-3 * (Re_Ga**1.63) * (Re_La**0.631) * (Gr_G**0.25)
        if Sh_ref in ("Chen_2002", "Lin_2004"):
            H_y = Henry_Cofficient(solute, specie, "mole", T, P=P, M=M, w=w)
            Re_G = Dimensionless_Numbers("Reynolds_Gas_Chen", RPB_type=RPB_type, r1=r1, r2=r2, h=h, a_t=a_t, Q_G=Q_G, T=T, P=P, y=y)
            Re_L = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=r1, r2=r2, h=h, a_t=a_t, Q_L=Q_L, T=T, specie=specie, M=M, w=w)
            Gr_G = Dimensionless_Numbers("Grashof_Gas_Chen", r1=r1, r2=r2, omega=omega, a_t=a_t, epsilon=epsilon, T=T, P=P, y=y)
            if Sh_ref == "Chen_2002":
                return 0.077 * (Re_G**0.323) * (Re_L**0.328) * (Gr_G**0.18) / (H_y**0.27)
            return 0.061 * (Re_G**0.712) * (Re_L**0.507) * (Gr_G**0.326) * (H_y**-0.315)
        raise ValueError(f"Unsupported Sh_ref for paper_equations: {Sh_ref}")
    if kLa_ref is not None or kGa_ref is not None:
        if any(v is None for v in (kLa_ref, kGa_ref, RPB_type, r1, r2, h, a_t, epsilon, T, P, Q_G, Q_L, omega, y, specie, M)):
            raise ValueError("KGa needs kLa_ref, kGa_ref, RPB_type, r1, r2, h, a_t, epsilon, T, P, Q_G, Q_L, omega, y, specie, M.")
        H_conc = Henry_Cofficient(solute, specie, "conc", T, P=P, M=M, w=w)
        E = Dimensionless_Numbers("E", Q_L=Q_L, omega=omega, r1=r1, r2=r2, T=T, specie=specie, M=M, w=w, solute=solute)
        if H_conc <= 0.0 or E <= 0.0:
            raise ValueError("KGa needs positive H_conc and E.")
        liquid_enhancement = E
        u_Lf = Q_L / (2.0 * math.pi * h * (r2 - r1)) * math.log(r2 / r1)  # m/s
        r_avg = math.sqrt((r1**2 + r2**2) / 2.0)  # m
        D_L = Diffusion_Coefficient("Liquid", solute, specie, T, M=M, w=w)  # m^2/s
        def liquid_holdup_and_velocity():
            nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
            rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
            sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
            if u_Lf <= 0.0 or nu_L <= 0.0 or rho_L <= 0.0 or sigma_L <= 0.0 or omega <= 0.0 or r_avg <= 0.0:
                raise ValueError("Liquid holdup correlation needs positive physical inputs.")
            holdup_base = 0.039 * (((omega**2) * r_avg / 100.0) ** -0.5) * ((nu_L / (10.0e-6)) ** 0.22)
            epsilon_L = (holdup_base * ((u_Lf / 0.01) ** 0.6)) ** (1.0 / 1.6)
            if epsilon_L <= 0.0:
                raise ValueError("Liquid holdup is non-positive.")
            u_liquid = u_Lf / epsilon_L
            return epsilon_L, u_liquid, rho_L, sigma_L
        if kLa_ref == "Zhang_2011":
            epsilon_L, u_liquid, rho_L, sigma_L = liquid_holdup_and_velocity()
            d_drop = 0.7284 * math.sqrt(sigma_L / ((omega**2) * r2 * rho_L))  # m
            n_s = (r2 - r1) / 5.2e-3
            S = u_liquid * n_s / (r2 - r1)
            if d_drop <= 0.0 or S <= 0.0:
                raise ValueError("Zhang_2011 needs positive droplet diameter and renewal rate.")
            a_eff = 6.0 * epsilon_L / d_drop
            k_L = math.sqrt(D_L * S)
            kLa = k_L * a_eff  # 1/s
        elif kLa_ref == "Qian_2009":
            epsilon_L, _, rho_L, sigma_L = liquid_holdup_and_velocity()
            d_drop = 12.84 * (sigma_L / ((omega**2) * r_avg * rho_L)) ** 0.630 * (Q_L**0.201)  # m
            a_eff = 6.0 * epsilon_L / d_drop
            k1_app = Rate_Constant(specie, T, M, w=w)  # 1/s
            n_s = (r2 - r1) / 5.2e-3
            u = 0.02107 * (Q_L**0.2279) * (((omega**2) * r_avg) ** 0.5448)
            S = u * n_s / (r2 - r1)
            if d_drop <= 0.0 or k1_app <= 0.0 or S <= 0.0:
                raise ValueError("Qian_2009 needs positive droplet diameter, reaction rate and renewal rate.")
            t_bar = 1.0 / S
            root = math.sqrt(k1_app * t_bar)
            bracket = t_bar * math.erf(root) + math.sqrt(t_bar / (math.pi * k1_app)) * math.exp(-k1_app * t_bar) + 0.5 / k1_app * math.erf(root)
            k_L = math.sqrt(k1_app * D_L) / t_bar * bracket
            kLa = k_L * a_eff  # 1/s
            liquid_enhancement = 1.0
        elif kLa_ref == "Hilpert_2021":
            rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
            rho_G = Density("Gas", solute, P=P, T=T, y=y)  # kg/m^3
            mu_L = Viscosity("Dynamic", "Liquid", specie, T, M=M, w=w) * 1e-3  # Pa.s
            mu_G = Viscosity("Dynamic", "Gas", solute, T, y=y)  # Pa.s
            Re_L = rho_L * Q_L / (a_t * 2.0 * math.pi * r_avg * h * mu_L)
            Re_G_empty = rho_G * (r2 - r1) * Q_G / (2.0 * math.pi * r_avg * h * mu_G)
            Re_L_empty = rho_L * (r2 - r1) * Q_L / (2.0 * math.pi * r_avg * h * mu_L)
            Ga_L = rho_L**2 * r_avg * omega**2 / (a_t**3 * mu_L**2)
            Ga_L_empty = rho_L**2 * (r2 - r1)**3 * r_avg * omega**2 / (mu_L**2)
            Sc_L = mu_L / (rho_L * D_L)
            if min(Re_L, Re_G_empty, Re_L_empty, Ga_L, Ga_L_empty, Sc_L) <= 0.0:
                raise ValueError("Hilpert_2021 needs positive dimensionless groups.")
            term_empty = 0.7698 * (Re_L_empty**0.918) * (Re_G_empty**0.3083) * (Ga_L_empty**0.1297) * D_L / ((r2 - r1)**2) * (Sc_L**0.5)
            term_packing = 4.014e-5 * (Re_L**1.216) * (Ga_L**0.6876) * math.exp(-6.298e-7 * Ga_L) * (a_t**2) * D_L * (Sc_L**0.5)
            kLa = term_empty + term_packing  # 1/s
        elif kLa_ref == "Yi_2009":
            epsilon_L, _, rho_L, sigma_L = liquid_holdup_and_velocity()
            d_drop = 0.7284 * math.sqrt(sigma_L / ((omega**2) * r2 * rho_L))  # m
            k1_app = Rate_Constant(specie, T, M, w=w)  # 1/s
            if d_drop <= 0.0 or k1_app <= 0.0:
                raise ValueError("Yi_2009 needs positive droplet diameter and reaction rate.")
            reaction_root = math.sqrt(k1_app / D_L)
            k_L = D_L * (reaction_root / math.tanh(reaction_root * d_drop / 2.0) - 2.0 / d_drop)
            a_eff = 6.0 * epsilon_L / d_drop
            kLa = k_L * a_eff  # 1/s
            liquid_enhancement = 1.0
        elif kLa_ref == "Tung_1985":
            sigma_c = 0.075  # N/m, critical surface tension of metal packing
            nu_L = Viscosity("Kinematic", "Liquid", specie, T, M=M, w=w)  # m^2/s
            rho_L = Density("Liquid", specie, T=T, M=M, w=w) * 1000.0  # kg/m^3
            sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
            d_p = 6.0 * (1.0 - epsilon) / a_t  # m
            g_c = (omega**2) * r_avg  # m/s^2
            Sc_L = nu_L / D_L
            Re_L = u_Lf / (a_t * nu_L)
            Gr_L = (d_p**3) * g_c / (nu_L**2)
            We_L = rho_L * (u_Lf**2) / (a_t * sigma_L)
            Fr_L = (u_Lf**2) * a_t / g_c
            a_ratio = 1.0 - math.exp(-1.45 * ((sigma_c / sigma_L) ** 0.75) * (Re_L**0.1) * (We_L**0.2) * (Fr_L**-0.05))
            if a_ratio <= 0.0:
                raise ValueError("Tung_1985 wetting area ratio is non-positive.")
            kLa = (0.919 * D_L * a_t * a_ratio / d_p * ((1.0 / a_ratio) ** (1.0 / 3.0)) * (Sc_L**0.5) * (Re_L ** (2.0 / 3.0)) * (Gr_L ** (1.0 / 6.0)))  # 1/s
        elif kLa_ref in ("Chen_2005", "Chen_2006"):
            r_c = 8.0 * r2 / 5.0  # m
            V_i = math.pi * (r1**2) * h  # m^3
            V_o = math.pi * ((r_c**2) - (r2**2)) * h  # m^3
            V_t = math.pi * (r_c**2) * h  # m^3
            correction = 1.0 - 0.93 * V_o / V_t - 1.13 * V_i / V_t
            d_p = 6.0 * (1.0 - epsilon) / (a_t * 0.11)  # m
            Sc_L = Dimensionless_Numbers("Schmidt_Liquid", T=T, specie=specie, M=M, w=w, solute=solute)
            Re_L = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=r1, r2=r2, h=h, a_t=a_t, Q_L=Q_L, T=T, specie=specie, M=M, w=w)
            Gr_L = Dimensionless_Numbers("Grashof_Liquid_Chen", r1=r1, r2=r2, omega=omega, a_t=a_t, epsilon=epsilon, T=T, specie=specie, M=M, w=w)
            We_L = Dimensionless_Numbers("Weber_Liquid_Chen", r1=r1, r2=r2, h=h, a_t=a_t, Q_L=Q_L, T=T, specie=specie, M=M, w=w)
            if kLa_ref == "Chen_2005":
                lhs = 0.65 * (Sc_L**0.5) * (Re_L**0.17) * (Gr_L**0.3) * (We_L**0.3)
            else:
                sigma_c = 0.075  # N/m, critical surface tension of metal packing
                sigma_L = Surface_Tension(specie, T, M=M, w=w)  # N/m
                a_p = 3000.0  # 1/m, surface area per unit volume of 2 mm beads
                lhs = 0.35 * (Sc_L**0.5) * (Re_L**0.17) * (Gr_L**0.3) * (We_L**0.3) * ((a_t / a_p) ** -0.5) * ((sigma_c / sigma_L) ** 0.14)
            kLa = lhs * D_L * a_t / (d_p * correction)  # 1/s
        else:
            raise ValueError(f"Unsupported kLa_ref for paper_equations: {kLa_ref}")
        if kGa_ref == "Chen_2011":
            a_p = 3000.0  # 1/m, surface area per unit volume of 2 mm beads
            r_c = 8.0 * r2 / 5.0  # m
            V_o = math.pi * ((r_c**2) - (r2**2)) * h  # m^3
            V_t = math.pi * (r_c**2) * h  # m^3
            correction = 1.0 - 0.9 * V_o / V_t
            D_G = Diffusion_Coefficient("Gas", solute, solute, T, P=P)  # m^2/s
            Re_G = Dimensionless_Numbers("Reynolds_Gas_Chen", RPB_type=RPB_type, r1=r1, r2=r2, h=h, a_t=a_t, Q_G=Q_G, T=T, P=P, y=y)
            Re_L = Dimensionless_Numbers("Reynolds_Liquid_Chen", r1=r1, r2=r2, h=h, a_t=a_t, Q_L=Q_L, T=T, specie=specie, M=M, w=w)
            Gr_G = Dimensionless_Numbers("Grashof_Gas_Chen", r1=r1, r2=r2, omega=omega, a_t=a_t, epsilon=epsilon, T=T, P=P, y=y)
            We_L = Dimensionless_Numbers("Weber_Liquid_Chen", r1=r1, r2=r2, h=h, a_t=a_t, Q_L=Q_L, T=T, specie=specie, M=M, w=w)
            lhs = 0.023 * (Re_G**1.13) * (Re_L**0.14) * (Gr_G**0.31) * (We_L**0.07) * ((a_t / a_p) ** 1.4)
            kGa = lhs * D_G * (a_t**2) / correction  # 1/s
        else:
            raise ValueError(f"Unsupported kGa_ref for paper_equations: {kGa_ref}")
        if kLa <= 0.0 or kGa <= 0.0:
            raise ValueError("KGa needs positive kLa and kGa.")
        return 1.0 / ((1.0 / kGa) + (H_conc / (liquid_enhancement * kLa)))  # 1/s
    raise ValueError("paper_equations needs either Sh_ref or both kLa_ref and kGa_ref.")

def Mass_Transfer_Conversion(kind, Sh=None, r1=None, r2=None, h=None, a_t=None, T=None, P=None, Q_G=None):
    """Convert Sh to KGa or eta.

    Required input units:
    - Sh: -
    - r1, r2, h: m
    - a_t: 1/m
    - T: K
    - P: Pa
    - Q_G: m^3/s
    """
    if kind == "Sh_to_KGa":
        if any(v is None for v in (Sh, a_t, T, P)):
            raise ValueError("Sh_to_KGa needs Sh, a_t, T, P.")
        Sh = np.asarray(Sh, dtype=float)
        a_t = np.asarray(a_t, dtype=float)
        T = np.asarray(T, dtype=float)
        P = np.asarray(P, dtype=float)
        D_G = np.vectorize(lambda t, p: Diffusion_Coefficient("Gas", "CO2", "CO2", float(t), P=float(p)), otypes=[float])(T, P)
        return Sh * D_G * (a_t**2)
    if kind == "Sh_to_eta":
        if any(v is None for v in (Sh, a_t, T, P, r1, r2, h, Q_G)):
            raise ValueError("Sh_to_eta needs Sh, a_t, T, P, r1, r2, h, Q_G.")
        KGa_value = Mass_Transfer_Conversion("Sh_to_KGa", Sh=Sh, a_t=a_t, T=T, P=P)
        r1 = np.asarray(r1, dtype=float)
        r2 = np.asarray(r2, dtype=float)
        h = np.asarray(h, dtype=float)
        Q_G = np.asarray(Q_G, dtype=float)
        volume = math.pi * ((r2**2) - (r1**2)) * h
        driving_term = np.maximum(np.asarray(KGa_value * volume / Q_G, dtype=float), 0.0)
        return 100.0 * (1.0 - np.exp(-driving_term))
    raise ValueError(f"Unsupported kind for Mass_Transfer_Conversion: {kind}")
