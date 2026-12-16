"""Halaman 5: Neural Network (LSTM) - arsitektur, kurva training, residual (data asli notebook)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src import artifacts as art
from src.ui import PLOT_CONFIG, banner, missing, style_fig


def lstm_params(n_in, units):
    return 4 * ((n_in + units + 1) * units) + (units * 16 + 16) + 17


def render():
    banner("MODUL 5 &bull; PREDIKSI", "🧠 Neural Network - LSTM",
           "Arsitektur: Input(L, n fitur) → LSTM(units) → Dropout → Dense(16, ReLU) → Dense(1, linear). "
           "Loss MSE, optimizer Adam, maksimal 20 epoch dengan early stopping (patience 5) pada validation loss.",
           "#0f172a 0%, #1e1b4b 60%, #31104b 100%")
    comp = art.comparison()
    if comp is None:
        missing(["all_models_comparison.csv"]); return

    t1, t2, t3, t4 = st.tabs(["🏗️ Arsitektur 4 model", "📉 Kurva training", "📊 Residual & error Model D", "📐 Persamaan LSTM"])
    with t1:
        rows = []
        for k in art.MODEL_KEYS:
            m = art.model_metrics(k) or {}
            if m:
                rows.append({"Model": art.MODEL_NAMES[k], "Fitur": m["n_features"], "Window (jam)": m["sequence_length"],
                             "Unit LSTM": m["lstm_units"], "Dropout": round(m["dropout_rate"], 3), "LR": round(m["learning_rate"], 5),
                             "Batch": m["batch_size"], "Parameter terlatih": lstm_params(m["n_features"], m["lstm_units"])})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Parameter = 4·[(n_fitur + unit + 1)·unit] (LSTM) + (unit·16 + 16) (Dense) + 17 (output).")
        m = art.model_metrics("D")
        if m:
            st.markdown(f"**Model D (dipakai di halaman Prediction):** {m['n_features']} fitur GA → {', '.join(m['selected_features'])}")
    with t2:
        ms = art.multiseed()
        if ms is None:
            missing(["multiseed_results.json"])
        else:
            key = st.selectbox("Model", art.MODEL_KEYS, index=3, format_func=lambda k: art.MODEL_NAMES[k])
            seeds = sorted(ms.loc[ms["model"] == key, "seed"].unique())
            seed = st.selectbox("Seed", seeds)
            r = ms[(ms["model"] == key) & (ms["seed"] == seed)].iloc[0]
            ep = list(range(1, len(r["loss_history"]) + 1))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ep, y=r["loss_history"], mode="lines+markers", name="Training loss", line=dict(color="#8b5cf6", width=2.6)))
            fig.add_trace(go.Scatter(x=ep, y=r["val_loss_history"], mode="lines+markers", name="Validation loss", line=dict(color="#f59e0b", width=2.6, dash="dash")))
            style_fig(fig, f"{art.MODEL_NAMES[key]} · seed {seed} · test RMSE {r['RMSE']:.4f} kW", height=430, top_margin=85)
            fig.update_layout(xaxis_title="Epoch", yaxis_title="MSE (skala 0–1)", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
    with t3:
        tf_ = art.test_frame()
        if tf_ is None:
            missing(["pred_A.npy", "pred_B.npy", "pred_C.npy", "pred_D.npy"])
        else:
            res = tf_["actual_kw"] - tf_["pred_D"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Timestamp test", f"{len(tf_):,} jam")
            c2.metric("Rata-rata residual", f"{res.mean():+.3f} kW")
            c3.metric("Std residual", f"{res.std():.3f} kW")
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Histogram residual (aktual − prediksi)", "Aktual vs prediksi Model D"))
            fig.add_trace(go.Histogram(x=res, nbinsx=70, marker_color="#8b5cf6", name="Residual"), row=1, col=1)
            fig.add_trace(go.Scattergl(x=tf_["actual_kw"], y=tf_["pred_D"], mode="markers", name="Sampel test", marker=dict(size=4, opacity=0.35, color="#06b6d4")), row=1, col=2)
            lim = float(max(tf_["actual_kw"].max(), tf_["pred_D"].max()))
            fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(color="#ef4444", dash="dash"), row=1, col=2)
            style_fig(fig, "Analisis Residual Model D", height=430, top_margin=80)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

            hour_mae = (res.abs().groupby(tf_["timestamp"].dt.hour).mean())
            fig2 = go.Figure(go.Bar(x=hour_mae.index, y=hour_mae.values, marker_color="#ef4444", name="MAE per jam"))
            style_fig(fig2, "MAE Model D per jam dalam sehari", height=340, top_margin=65)
            fig2.update_layout(xaxis_title="Jam", yaxis_title="MAE (kW)", showlegend=False)
            st.plotly_chart(fig2, use_container_width=True, config=PLOT_CONFIG)
            ea = art.error_analysis()
            if ea:
                st.info(f"Korelasi prediksi dengan beban jam yang diprediksi: **{ea['corr_pred_vs_target']:.3f}**; dengan beban jam sebelumnya: "
                        f"**{ea['corr_pred_vs_previous_hour']:.3f}** → prediksi cenderung tertinggal ±1 jam. "
                        f"Pada 10% jam beban tertinggi residual rata-rata **{ea['mean_residual_top10pct']:+.3f} kW** (puncak diremehkan).")
    with t4:
        st.latex(r"f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)")
        st.latex(r"\tilde C_t=\tanh(W_C[h_{t-1},x_t]+b_C),\quad C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t,\quad h_t=o_t\odot\tanh(C_t)")
        st.latex(r"\text{MSE}=\frac{1}{n}\sum (y-\hat y)^2,\quad \text{RMSE}=\sqrt{\text{MSE}},\quad R^2=1-\frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}")
        p = art.image("model_d_loss_curve.png")
        if p:
            st.image(str(p), caption="Kurva loss Model D (notebook SEL 7.3)", use_container_width=True)
