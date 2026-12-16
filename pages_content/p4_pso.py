"""Halaman 4: PSO - tuning hyperparameter (data dari pso_runs.json & best_pso_params*.json)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import artifacts as art
from src.ui import PLOT_CONFIG, banner, missing, style_fig


def _plot_pso_group(runs_list, title: str, palette: list[str]):
    fig = go.Figure()
    for r, c in zip(runs_list, palette):
        h = r["convergence_gbest_history"]
        fig.add_trace(go.Scatter(
            x=list(range(1, len(h) + 1)),
            y=h,
            mode="lines+markers",
            name=f"Seed {r['seed']} (gbest {r['gbest_validation_rmse']:.4f})",
            line=dict(color=c, width=2.6),
        ))
    style_fig(fig, title, height=360, top_margin=85)
    fig.update_layout(xaxis_title="Iterasi PSO", yaxis_title="RMSE Validation (kW)", hovermode="x unified")
    return fig


def render():
    banner("MODUL 4 &bull; TUNING HYPERPARAMETER", "⚡ Particle Swarm Optimization",
           "Partikel 5 dimensi: window L ∈ [12, 36] jam, unit LSTM ∈ [16, 64] (kelipatan 8), dropout ∈ [0,05; 0,35], "
           "log<sub>10</sub>(lr) ∈ [−3,5; −2,3], batch ∈ {32, 64}. Update: v ← w·v + c<sub>1</sub>r<sub>1</sub>(pbest − x) + c<sub>2</sub>r<sub>2</sub>(gbest − x), "
           "x ← clip(x + v). Objektif: RMSE validation LSTM proxy.",
           "#1c1917 0%, #78350f 55%, #0f172a 100%")
    runs, best_d, best_c = art.pso_runs(), art.pso_best("D"), art.pso_best("C")
    if not runs or not best_d:
        missing(["pso_runs.json", "best_pso_params.json", "best_pso_params_model_c.json"]); return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Partikel × iterasi", f"{best_d.get('swarm_particles', 8)} × {best_d.get('iterations', 6)}")
    m2.metric("w, c1, c2", f"{best_d.get('w', 0.7)}, {best_d.get('c1', 1.5)}, {best_d.get('c2', 1.5)}")
    m3.metric("gbest RMSE val Model C", f"{best_c['gbest_validation_rmse']:.4f} kW" if best_c else "-")
    m4.metric("gbest RMSE val Model D", f"{best_d['gbest_validation_rmse']:.4f} kW")

    st.info(
        "🧩 **Mengapa PSO dijalankan untuk Model C dan Model D saja (bukan A & B)?** "
        "Studi ini menggunakan **desain eksperimen ablation 2×2**: **Model A** (tanpa GA, tanpa PSO) dan **Model B** (dengan GA, tanpa PSO) "
        "sengaja memakai hyperparameter tetap (`window=24h, units=32, dropout=0,10, lr=0,001, batch=32`) sebagai garis dasar pembanding (*control*). "
        "PSO dijalankan terpisah pada **Model C (18 fitur)** dan **Model D (13 fitur GA)** masing-masing untuk 3 seed (`42, 7, 2026` → total 6 run PSO)."
    )

    t1, t2, t3 = st.tabs(["📉 Kurva gbest (Dipisah per Model)", "🏆 Hyperparameter 4 Konfigurasi", "🖼️ Grafik asli Colab"])
    with t1:
        runs_c = sorted([r for r in runs.values() if r["tag"] == "C"], key=lambda x: x["seed"])
        runs_d = sorted([r for r in runs.values() if r["tag"] == "D"], key=lambda x: x["seed"])

        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(
                _plot_pso_group(runs_c, "Konvergensi PSO — Model C (18 Fitur)", ["#f59e0b", "#fbbf24", "#fde047"]),
                use_container_width=True,
                config=PLOT_CONFIG,
            )
        with col_d:
            st.plotly_chart(
                _plot_pso_group(runs_d, "Konvergensi PSO — Model D (13 Fitur GA)", ["#ef4444", "#c084fc", "#38bdf8"]),
                use_container_width=True,
                config=PLOT_CONFIG,
            )

        rows = [{"Target": f"Model {r['tag']}", "Seed": r["seed"], "gbest RMSE val": round(r["gbest_validation_rmse"], 4),
                 **r["best_hyperparameters"], "Evaluasi unik": r.get("unique_evaluations"), "Waktu (s)": round(r.get("search_time_seconds", 0), 1)}
                for _, r in sorted(runs.items())]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with t2:
        st.markdown("**Matriks Hyperparameter Keempat Konfigurasi Model (A, B, C, D):**")
        comp = art.comparison()
        if comp is not None:
            st.dataframe(comp[["Model", "GA", "PSO", "Fitur", "Window", "Units", "Dropout", "LR", "Batch"]], use_container_width=True, hide_index=True)
        rows = []
        for name, b in (("Model C (18 fitur)", best_c), ("Model D (13 fitur GA)", best_d)):
            if b:
                h = b["best_hyperparameters"]
                rows.append({"Konfigurasi": name, "Seed terbaik": b.get("seed"), "Window (jam)": h["sequence_length"], "Unit LSTM": h["lstm_units"],
                             "Dropout": h["dropout_rate"], "Learning rate": round(h["learning_rate"], 5), "Batch": h["batch_size"],
                             "gbest RMSE val": round(b["gbest_validation_rmse"], 4)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Ruang pencarian PSO: " + str(best_d.get("search_space", {})))

    with t3:
        p = art.image("pso_convergence_curve.png")
        if p:
            st.image(str(p), caption="Konvergensi gbest PSO (notebook SEL 6.2)", use_container_width=True)
