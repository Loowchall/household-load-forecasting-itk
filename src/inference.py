"""
Pipeline inference end-to-end Model D (identik dengan SEL 11.1 notebook TUBES_KB_Kelompok6_v2.ipynb).
Artefak: models/hybrid_ga_pso_lstm.keras, models/scaler_model_d.pkl,
         models/selected_features_ga.json (fitur GA), models/best_pso_params.json (window PSO).
Alur: data per jam (7 kolom UCI) -> build_features -> 13 fitur GA -> scaler (fit train) -> window L jam
      -> LSTM -> inverse scaling (kW) -> dP = P(t+1) - P_aktual(t) -> Fuzzy Mamdani -> status + rekomendasi.
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MODELS_DIR = Path("models")
TARGET = "Global_active_power"
BASE_COLS = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
             "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
REQUIRED_FILES = ["hybrid_ga_pso_lstm.keras", "scaler_model_d.pkl", "selected_features_ga.json", "best_pso_params.json"]


def build_features(h: pd.DataFrame) -> pd.DataFrame:
    """Identik dengan build_features() di notebook (SEL 2.1)."""
    f = h[BASE_COLS].astype(float).copy()
    f["Sub_metering_remainder"] = (f[TARGET] * 1000.0 / 60.0
                                   - (f["Sub_metering_1"] + f["Sub_metering_2"] + f["Sub_metering_3"])).clip(lower=0.0)
    g = f[TARGET]
    for k in (1, 2, 3, 24):
        f[f"gap_lag_{k}"] = g.shift(k)
    f["rolling_mean_24h"] = g.shift(1).rolling(24).mean()
    hr, dow = f.index.hour, f.index.dayofweek
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    f["dayofweek_sin"], f["dayofweek_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["is_weekend"] = (dow >= 5).astype(int)
    return f.dropna()


def missing_artifacts() -> list[str]:
    return [f for f in REQUIRED_FILES if not (MODELS_DIR / f).exists()]


def load_pipeline():
    import tensorflow as tf  # import di sini agar halaman lain tetap jalan tanpa TF
    with open(MODELS_DIR / "scaler_model_d.pkl", "rb") as f:
        sc = pickle.load(f)
    feats = json.loads((MODELS_DIR / "selected_features_ga.json").read_text())["selected_features"]
    L = int(json.loads((MODELS_DIR / "best_pso_params.json").read_text())["best_hyperparameters"]["sequence_length"])
    model = tf.keras.models.load_model(MODELS_DIR / "hybrid_ga_pso_lstm.keras", compile=False)
    return {"model": model, "fs": sc["feature_scaler"], "ts": sc["target_scaler"], "features": feats, "L": L}


def min_history(pipe) -> int:
    return pipe["L"] + 24


def prepare_hourly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        col = next((c for c in df.columns if str(c).lower() in ("datetime", "timestamp", "waktu", "time")), df.columns[0])
        df[col] = pd.to_datetime(df[col])
        df = df.set_index(col)
    miss = [c for c in BASE_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"Kolom wajib tidak ada: {miss}")
    df = df[BASE_COLS].apply(pd.to_numeric, errors="coerce").sort_index()
    if (df[TARGET].dropna() < 0).any():
        raise ValueError("Global_active_power tidak boleh negatif.")
    return df.interpolate(limit_direction="both")


def predict_and_decide(pipe, df_hourly: pd.DataFrame, fis) -> dict:
    h = prepare_hourly(df_hourly)
    if len(h) < min_history(pipe):
        raise ValueError(f"Butuh minimal {min_history(pipe)} jam data berurutan, diberikan {len(h)}.")
    feats = build_features(h)
    X = pipe["fs"].transform(feats[pipe["features"]].iloc[-pipe["L"]:]).astype(np.float32)[None]
    p_next = float(pipe["ts"].inverse_transform(np.asarray(pipe["model"].predict(X, verbose=0)).reshape(-1, 1))[0, 0])
    p_now = float(feats[TARGET].iloc[-1])
    out = fis.evaluate(p_next, p_next - p_now)
    out.update(predicted_kw=p_next, last_actual_kw=p_now, forecast_for=str(feats.index[-1] + pd.Timedelta(hours=1)))
    return out
