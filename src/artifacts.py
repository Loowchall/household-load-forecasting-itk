"""
Pemuat artefak hasil notebook TUBES_KB_Kelompok6_v2.ipynb (folder models/ dan data/).
Semua angka di dashboard dibaca dari file di sini, tidak ada angka yang ditulis tangan.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = Path("models")
DATA = Path("data")
TARGET = "Global_active_power"
MODEL_KEYS = ["A", "B", "C", "D"]
MODEL_NAMES = {"A": "Model A (Baseline LSTM)", "B": "Model B (GA + LSTM)",
               "C": "Model C (PSO + LSTM)", "D": "Model D (GA + PSO + LSTM)"}
MODEL_COLORS = {"A": "#3b82f6", "B": "#10b981", "C": "#f59e0b", "D": "#ef4444"}
LEVELS = ["Very Low", "Low", "Normal", "High", "Peak"]


def _json(name: str, folder: Path = MODELS):
    p = folder / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def exists(name: str, folder: Path = MODELS) -> bool:
    return (folder / name).exists()


def image(name: str) -> Path | None:
    for p in (MODELS / name, MODELS / "figures" / name):
        if p.exists():
            return p
    return None


# ------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def dataset_summary():
    return _json("dataset_summary.json", DATA) or {}


@lru_cache(maxsize=1)
def raw_first5() -> pd.DataFrame | None:
    p = DATA / "raw_first5.csv"
    return pd.read_csv(p) if p.exists() else None


@lru_cache(maxsize=1)
def missing_audit():
    return _json("missing_audit.json", DATA)


@lru_cache(maxsize=1)
def hourly_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA / "household_hourly_clean.csv", index_col=0, parse_dates=True)
    return df.sort_index()


def split_bounds():
    s = dataset_summary()
    n = s.get("total_hourly_rows", len(hourly_clean()))
    return int(n * 0.70), int(n * 0.85), n


@lru_cache(maxsize=1)
def train_quantiles() -> dict:
    """Kuantil empiris P dan ΔP pada split training (dasar statistik threshold fuzzy)."""
    df = hourly_clean()
    i_tr, _, _ = split_bounds()
    tr = df.iloc[:i_tr]
    p = tr[TARGET]
    dp = p.diff().dropna()
    return {
        "n_train": int(len(tr)),
        "p_mean": float(p.mean()),
        "p_std": float(p.std()),
        "p_min": float(p.min()),
        "p_max": float(p.max()),
        "p_quantiles": {f"P{int(q*100)}": float(v) for q, v in p.quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]).items()},
        "dp_quantiles": {f"P{int(q*100)}": float(v) for q, v in dp.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).items()},
        "abs_dp_median": float(dp.abs().median()),
        "abs_dp_p90": float(dp.abs().quantile(0.90)),
    }


@lru_cache(maxsize=1)
def test_frame() -> pd.DataFrame | None:
    """Aktual + prediksi A-D pada seluruh timestamp test (pred_*.npy dari notebook)."""
    if not all(exists(f"pred_{k}.npy") for k in MODEL_KEYS):
        return None
    df = hourly_clean()
    _, i_va, _ = split_bounds()
    test = df.iloc[i_va:]
    out = pd.DataFrame({"timestamp": test.index, "actual_kw": test[TARGET].values,
                        "prev_actual_kw": test["gap_lag_1"].values})
    for k in MODEL_KEYS:
        p = np.load(MODELS / f"pred_{k}.npy")
        if len(p) != len(out):
            return None
        out[f"pred_{k}"] = p
    return out


# ------------------------------------------------------------------ hasil
def naive():
    d = _json("naive_baselines.json")
    if d is None:
        return None
    return pd.DataFrame(d)[["MAE", "RMSE", "R2"]]


def comparison() -> pd.DataFrame | None:
    p = MODELS / "all_models_comparison.csv"
    if p.exists():
        return pd.read_csv(p)
    d = _json("all_models_comparison.json")
    return pd.DataFrame(d) if d else None


def multiseed() -> pd.DataFrame | None:
    d = _json("multiseed_results.json")
    if not d:
        return None
    rows = [v for k, v in d.items() if k != "signature"]
    return pd.DataFrame(rows)


def model_metrics(key: str):
    return _json({"A": "baseline_metrics.json", "B": "ga_metrics.json",
                  "C": "pso_metrics.json", "D": "hybrid_metrics.json"}[key])


def ga_selection():
    return _json("selected_features_ga.json")


def ga_runs():
    return _json("ga_runs.json") or {}


def pso_best(model: str = "D"):
    return _json("best_pso_params.json" if model == "D" else "best_pso_params_model_c.json")


def pso_runs():
    d = _json("pso_runs.json") or {}
    return {k: v for k, v in d.items() if isinstance(v, dict) and "tag" in v}


def fuzzy_config():
    return _json("fuzzy_config.json")


def fuzzy_consistency():
    return _json("fuzzy_consistency.json")


def fuzzy_validation():
    return _json("fuzzy_decision_validation.json")


def fuzzy_ablation():
    return _json("fuzzy_ablation.json")


def fuzzy_scenarios():
    p = MODELS / "fuzzy_scenarios.csv"
    return pd.read_csv(p) if p.exists() else None


def error_analysis():
    return _json("error_analysis.json")


def best_model_row():
    c = comparison()
    if c is None:
        return None
    return c.loc[c["RMSE (kW)"].idxmin()]
