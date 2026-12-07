"""Halaman 3: Genetic Algorithm - seleksi fitur (data dari ga_runs.json & selected_features_ga.json)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import artifacts as art
from src.ui import banner, PLOT_LAYOUT, missing


def render():
    banner("MODUL 3 &bull; SELEKSI FITUR", "🧬 Genetic Algorithm - Seleksi Fitur & Lag",
           "Kromosom biner 17 gen (1 = fitur dipakai). Fitness = 1 / (RMSE<sub>val</sub> + 10<sup>−5</sup>) − α·(jumlah fitur / 17), "
           "RMSE dari LSTM proxy pada data <b>validation</b> (test tidak dipakai).",
           "#022c22 0%, #064e3b 60%, #0f172a 100%")
    sel, runs = art.ga_selection(), art.ga_runs()
    if not sel or not runs:
        missing(["selected_features_ga.json", "ga_runs.json"]); return
    cfg = sel.get("ga_config", {})
    tab_runs = pd.DataFrame([{"Seed": r["seed"], "Best fitness": round(r["best_fitness"], 4),
                              "RMSE val (kW)": round(r["best_val_rmse"], 4), "Jumlah fitur": len(r["selected_features"]),
                              "Evaluasi unik": r.get("unique_evaluations"), "Waktu (s)": round(r.get("search_time_seconds", 0), 1)}
                             for r in runs.values()]).sort_values("Seed")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kandidat fitur", len(sel["all_candidate_features"]))
    m2.metric("Fitur terpilih", len(sel["selected_features"]), f"−{len(sel['eliminated_features'])} dieliminasi", delta_color="off")
    m3.metric("RMSE val terbaik (proxy)", f"{sel['best_val_rmse']:.4f} kW", f"seed {sel.get('best_seed')}", delta_color="off")
    m4.metric("Best fitness (mean ± std)", f"{tab_runs['Best fitness'].mean():.4f}", f"± {tab_runs['Best fitness'].std(ddof=0):.4f} ({len(tab_runs)} seed)", delta_color="off")

    t1, t2, t3, t4 = st.tabs(["📈 Konvergensi per seed", "🧩 Fitur terpilih", "📋 Tabel run & konfigurasi", "🖼️ Grafik asli Colab"])
    with t1:
        fig = go.Figure()
        cols = ["#10b981", "#f59e0b", "#3b82f6", "#ec4899"]
        for c, r in zip(cols, sorted(runs.values(), key=lambda r: r["seed"])):
            g = list(range(1, len(r["convergence_best_fitness"]) + 1))
            fig.add_trace(go.Scatter(x=g, y=r["convergence_best_fitness"], mode="lines+markers", name=f"best (seed {r['seed']})", line=dict(color=c, width=2.6)))
            fig.add_trace(go.Scatter(x=g, y=r["convergence_mean_fitness"], mode="lines", name=f"mean (seed {r['seed']})", line=dict(color=c, dash="dot")))
        fig.update_layout(title="Konvergensi fitness GA (best & mean populasi)", xaxis_title="Generasi", yaxis_title="Fitness", height=440, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Populasi {cfg.get('population')}, {cfg.get('generations')} generasi, crossover uniform p={cfg.get('crossover_rate')}, "
                   f"mutasi bit-flip p={cfg.get('mutation_rate', 0):.3f}, tournament k={cfg.get('tournament_k')}, elitisme {cfg.get('elitism')}, "
                   f"α={cfg.get('complexity_penalty')}. Kromosom yang sama tidak dievaluasi ulang (cache).")
    with t2:
        freq = sel.get("selection_frequency", {})
        df = pd.DataFrame({"Fitur": sel["all_candidate_features"]})
        df["Status (seed terbaik)"] = ["✓ Terpilih" if f in sel["selected_features"] else "✗ Dieliminasi" for f in df["Fitur"]]
        df["Frekuensi terpilih antar-seed"] = [freq.get(f, None) for f in df["Fitur"]]
        fig = go.Figure(go.Bar(x=df["Frekuensi terpilih antar-seed"], y=df["Fitur"], orientation="h",
                               marker_color=["#10b981" if s.startswith("✓") else "#ef4444" for s in df["Status (seed terbaik)"]]))
        fig.update_layout(title="Frekuensi fitur terpilih di semua seed (hijau = dipakai Model B/D)", xaxis_title="Frekuensi (0-1)",
                          height=520, yaxis=dict(autorange="reversed"), **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.markdown("**Kromosom terbaik:** `" + "".join(str(b) for b in sel["best_chromosome"]) + "`")
    with t3:
        st.dataframe(tab_runs, use_container_width=True, hide_index=True)
        st.json(cfg)
    with t4:
        p = art.image("ga_convergence_curve.png")
        if p:
            st.image(str(p), caption="Konvergensi GA per seed (notebook SEL 5.2)", use_container_width=True)
