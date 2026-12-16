"""Halaman 8: Model Comparison - Baseline vs GA vs PSO vs GA+PSO (mean ± std, 3 seed) + baseline naif."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src import artifacts as art
from src.ui import PLOT_CONFIG, banner, missing, style_fig


def _single_model_chart(tf_: pd.DataFrame, seg: pd.DataFrame, key: str):
    """Satu grafik terpisah Aktual vs satu konfigurasi model dengan legend di kiri atas."""
    mae = float(np.mean(np.abs(seg["actual_kw"] - seg[f"pred_{key}"])))
    rmse = float(np.sqrt(np.mean((seg["actual_kw"] - seg[f"pred_{key}"]) ** 2)))
    lo, hi = tf_["timestamp"].min(), tf_["timestamp"].max()
    x0, x1 = seg["timestamp"].iloc[0], seg["timestamp"].iloc[-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tf_["timestamp"], y=tf_["actual_kw"], name="Aktual", line=dict(color="#e2e8f0", width=2.0)))
    fig.add_trace(go.Scatter(x=tf_["timestamp"], y=tf_[f"pred_{key}"], name=art.MODEL_NAMES[key],
                             line=dict(color=art.MODEL_COLORS[key], width=1.8, dash="dash")))
    style_fig(fig, f"{art.MODEL_NAMES[key]} (7 hari awal: MAE {mae:.3f} kW · RMSE {rmse:.3f} kW)", height=340, top_margin=82)
    fig.update_layout(yaxis_title="Daya Aktif (kW)", hovermode="x unified", dragmode="pan")
    fig.update_xaxes(type="date", range=[x0, x1], minallowed=lo, maxallowed=hi)
    fig.update_yaxes(fixedrange=True)
    return fig


def render():
    banner("MODUL 8 &bull; ABLATION", "⚖️ Model Comparison",
           "Empat konfigurasi dilatih dengan split, epoch, dan seed yang sama, lalu diuji pada <b>timestamp test yang sama</b>. "
           "Hasil = rata-rata ± simpangan baku antar-seed; pembanding naif menjadi batas bawah.",
           "#082f49 0%, #0e7490 55%, #0f172a 100%")
    comp, naive, ms = art.comparison(), art.naive(), art.multiseed()
    if comp is None:
        missing(["all_models_comparison.csv"]); return
    best = art.best_model_row()
    gap = comp["RMSE (kW)"].max() - comp["RMSE (kW)"].min()
    max_std = comp["RMSE std"].max()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE terendah", f"{best['RMSE (kW)']:.4f} kW", best["Model"].split(" (")[0], delta_color="off")
    c2.metric("Rentang RMSE antar-model", f"{gap:.4f} kW")
    c3.metric("Std antar-seed terbesar", f"{max_std:.4f} kW")
    if naive is not None:
        c4.metric("Persistence (naif)", f"{naive['RMSE'].iloc[0]:.4f} kW")

    t1, t2, t3, t4 = st.tabs(["📋 Tabel ablation", "📊 Grafik", "📈 Aktual vs prediksi", "💡 Kesimpulan"])
    with t1:
        show = comp.copy()
        for m in ("MAE", "RMSE"):
            show[f"{m} (kW)"] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(comp[f"{m} (kW)"], comp[f"{m} std"].fillna(0))]
        show["R²"] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(comp["R2"], comp["R2 std"].fillna(0))]
        st.dataframe(show[["Model", "GA", "PSO", "Fitur", "Window", "Units", "Dropout", "LR", "Batch", "MAE (kW)", "RMSE (kW)", "R²", "Waktu (s)"]],
                     use_container_width=True, hide_index=True)
        if naive is not None:
            st.markdown("**Pembanding naif (tanpa model):**")
            st.dataframe(naive.round(4), use_container_width=True)
        if ms is not None:
            with st.expander("Hasil per seed"):
                st.dataframe(ms[["model", "seed", "MAE", "RMSE", "R2", "train_time_s", "epochs"]].round(4), use_container_width=True, hide_index=True)
    with t2:
        lbl = ["A Baseline", "B GA", "C PSO", "D GA+PSO"]
        cols = [art.MODEL_COLORS[k] for k in art.MODEL_KEYS]
        fig = make_subplots(rows=1, cols=3, subplot_titles=("RMSE (kW) ↓", "MAE (kW) ↓", "R² ↑"))
        for i, (m, s) in enumerate([("RMSE (kW)", "RMSE std"), ("MAE (kW)", "MAE std"), ("R2", "R2 std")], start=1):
            fig.add_trace(go.Bar(x=lbl, y=comp[m], error_y=dict(type="data", array=comp[s].fillna(0)), marker_color=cols, showlegend=False), row=1, col=i)
        if naive is not None:
            fig.add_hline(y=float(naive["RMSE"].iloc[0]), line_dash="dot", annotation_text="persistence", row=1, col=1)
        style_fig(fig, "Perbandingan Metrik Evaluasi 4 Konfigurasi", height=420, top_margin=80)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

        fig2 = go.Figure(go.Bar(x=lbl, y=comp["Fitur"], marker_color=cols, name="Jumlah fitur"))
        style_fig(fig2, "Jumlah fitur input per model", height=320, top_margin=65)
        fig2.update_layout(showlegend=False, yaxis_title="Jumlah fitur")
        st.plotly_chart(fig2, use_container_width=True, config=PLOT_CONFIG)
    with t3:
        tf_ = art.test_frame()
        if tf_ is None:
            missing(["pred_A.npy", "pred_B.npy", "pred_C.npy", "pred_D.npy"])
        else:
            col_ctrl1, col_ctrl2 = st.columns([1.4, 1])
            with col_ctrl1:
                start = st.slider("Mulai jendela 7 hari (168 jam) dari jam ke-", 0, len(tf_) - 168, 0, 24)
            with col_ctrl2:
                view_mode = st.radio(
                    "Tata letak grafik:",
                    ["4 Grafik Terpisah per Model (Legend Kiri Atas)", "Gabungan 1 Grafik"],
                    horizontal=True,
                )
            seg = tf_.iloc[start:start + 168]

            if view_mode.startswith("4 Grafik"):
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    st.plotly_chart(_single_model_chart(tf_, seg, "A"), use_container_width=True, config=PLOT_CONFIG)
                with r1c2:
                    st.plotly_chart(_single_model_chart(tf_, seg, "B"), use_container_width=True, config=PLOT_CONFIG)
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    st.plotly_chart(_single_model_chart(tf_, seg, "C"), use_container_width=True, config=PLOT_CONFIG)
                with r2c2:
                    st.plotly_chart(_single_model_chart(tf_, seg, "D"), use_container_width=True, config=PLOT_CONFIG)
            else:
                lo, hi = tf_["timestamp"].min(), tf_["timestamp"].max()
                x0, x1 = seg["timestamp"].iloc[0], seg["timestamp"].iloc[-1]
                fig = go.Figure(go.Scatter(x=tf_["timestamp"], y=tf_["actual_kw"], name="Aktual", line=dict(color="#e2e8f0", width=2.2)))
                for k in art.MODEL_KEYS:
                    fig.add_trace(go.Scatter(x=tf_["timestamp"], y=tf_[f"pred_{k}"], name=f"Model {k}", line=dict(color=art.MODEL_COLORS[k], width=1.6, dash="dash")))
                style_fig(fig, "Aktual vs prediksi semua model (7 hari)", height=460, top_margin=95)
                fig.update_layout(yaxis_title="kW", hovermode="x unified", dragmode="pan")
                fig.update_xaxes(type="date", range=[x0, x1], minallowed=lo, maxallowed=hi)
                fig.update_yaxes(fixedrange=True)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
    with t4:
        lines = []
        if naive is not None:
            pers = float(naive["RMSE"].iloc[0])
            lines.append(f"- Semua LSTM mengalahkan persistence: RMSE turun {100*(1-comp['RMSE (kW)'].max()/pers):.1f}–{100*(1-comp['RMSE (kW)'].min()/pers):.1f}% "
                         f"dan R² naik dari {naive['R2'].iloc[0]:.2f} menjadi {comp['R2'].min():.2f}–{comp['R2'].max():.2f}.")
        verdict = "masih sebanding dengan" if gap <= 2 * max_std else "lebih besar dari"
        lines.append(f"- Rentang RMSE antar-konfigurasi {gap:.4f} kW {verdict} variasi antar-seed (std terbesar {max_std:.4f} kW)"
                     + (": belum ada konfigurasi yang unggul secara meyakinkan." if gap <= 2 * max_std else "."))
        b_row, a_row = comp.iloc[1], comp.iloc[0]
        lines.append(f"- GA mengurangi fitur {int(a_row['Fitur'])} → {int(b_row['Fitur'])} ({100*(1-b_row['Fitur']/a_row['Fitur']):.0f}%) "
                     f"dengan RMSE {b_row['RMSE (kW)']:.4f} vs {a_row['RMSE (kW)']:.4f} kW.")
        lines.append("- PSO tidak memberi peningkatan akurasi yang signifikan pada kasus ini; klaim perbaikan hanya dibuat bila didukung data.")
        lines.append("- Fuzzy tidak mengubah angka prediksi; nilai tambahnya diukur pada keputusan (halaman Fuzzy).")
        st.markdown("\n".join(lines))
        p = art.image("all_models_comparison.png")
        if p:
            st.image(str(p), caption="Grafik perbandingan asli dari notebook (SEL 7.2)", use_container_width=True)
