"""Halaman 8: Model Comparison - Baseline vs GA vs PSO vs GA+PSO (mean ± std, 3 seed) + baseline naif."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src import artifacts as art
from src.ui import banner, PLOT_LAYOUT, missing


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
        fig.update_layout(height=420, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        fig2 = go.Figure(go.Bar(x=lbl, y=comp["Fitur"], marker_color=cols))
        fig2.update_layout(title="Jumlah fitur input", height=300, **PLOT_LAYOUT)
        st.plotly_chart(fig2, use_container_width=True)
    with t3:
        tf_ = art.test_frame()
        if tf_ is None:
            missing(["pred_A.npy", "pred_B.npy", "pred_C.npy", "pred_D.npy"])
        else:
            start = st.slider("Mulai dari jam ke-", 0, len(tf_) - 168, 0, 24)
            seg = tf_.iloc[start:start + 168]
            fig = go.Figure(go.Scatter(x=seg["timestamp"], y=seg["actual_kw"], name="Aktual", line=dict(color="white", width=2.4)))
            for k in art.MODEL_KEYS:
                fig.add_trace(go.Scatter(x=seg["timestamp"], y=seg[f"pred_{k}"], name=f"Model {k}", line=dict(color=art.MODEL_COLORS[k], width=1.4, dash="dash")))
            fig.update_layout(title="Aktual vs prediksi (7 hari)", yaxis_title="kW", height=440, **PLOT_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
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
