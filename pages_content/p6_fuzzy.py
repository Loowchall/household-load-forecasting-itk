"""Halaman 6: Fuzzy Inference System Mamdani (parameter dari fuzzy_config.json, hasil uji dari notebook)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src import artifacts as art
from src.fuzzy_system import MamdaniFuzzyLoadSystem, LEVELS, DELTAS, COLORS, mf
from src.ui import banner, PLOT_LAYOUT

DCOL = {"Decreasing": "#1f77b4", "Steady": "#2ca02c", "Increasing": "#d62728"}


@st.cache_data(show_spinner="Menghitung permukaan kendali ...")
def _surface():
    return MamdaniFuzzyLoadSystem().surface()


def render():
    banner("MODUL 6 &bull; LAPISAN KEPUTUSAN", "🎛️ Fuzzy Inference System Mamdani",
           r"Input 1: prediksi daya P(t+1) [0–7 kW]. Input 2: ΔP = P(t+1) − P<sub>aktual</sub>(t) [−2…+2 kW]. "
           "Kekuatan rule α = min(μ<sub>P</sub>, μ<sub>ΔP</sub>), implikasi min, agregasi max, defuzzifikasi centroid → skor 0–100 → 5 status.",
           "#1f0a1a 0%, #831843 55%, #0f172a 100%")
    fis = MamdaniFuzzyLoadSystem()
    cons, val = art.fuzzy_consistency(), art.fuzzy_validation()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah aturan", f"{len(fis.rules)} (5 × 3)")
    m2.metric("Konflik rule", "0" if len({(p, d) for p, d, _ in fis.rules}) == len(fis.rules) else "ada")
    m3.metric("Sesuai ±1 tingkat vs aktual", f"{val['within_one_level']*100:.1f}%" if val else "-")
    m4.metric("Recall status Peak", f"{val['peak_recall']*100:.1f}%" if val else "-")

    t1, t2, t3, t4, t5, t6 = st.tabs(["📊 Fungsi keanggotaan", "📋 Rule base", "🧪 Simulator", "🌐 Permukaan kendali",
                                      "✅ Uji & validasi", "🖼️ Grafik asli Colab"])
    with t1:
        fig = make_subplots(rows=3, cols=1, subplot_titles=("Input 1: P(t+1) [kW]", "Input 2: ΔP [kW]", "Output: indeks status [0-100]"), vertical_spacing=0.09)
        for k, v in fis.MF_P.items():
            fig.add_trace(go.Scatter(x=fis.p_universe, y=mf(fis.p_universe, v), name=f"P: {k}", line=dict(color=COLORS[k], width=2.4)), row=1, col=1)
        for k, v in fis.MF_D.items():
            fig.add_trace(go.Scatter(x=fis.delta_universe, y=mf(fis.delta_universe, v), name=f"ΔP: {k}", line=dict(color=DCOL[k], width=2.4)), row=2, col=1)
        for k, v in fis.MF_O.items():
            fig.add_trace(go.Scatter(x=fis.out_universe, y=mf(fis.out_universe, v), name=f"Out: {k}", line=dict(color=COLORS[k], width=2.4, dash="dot")), row=3, col=1)
        fig.update_layout(height=760, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame([{"Variabel": "P(t+1)", "Himpunan": k, "Parameter": v} for k, v in fis.MF_P.items()]
                                  + [{"Variabel": "ΔP", "Himpunan": k, "Parameter": v} for k, v in fis.MF_D.items()]
                                  + [{"Variabel": "Status", "Himpunan": k, "Parameter": v} for k, v in fis.MF_O.items()]),
                     use_container_width=True, hide_index=True)
        st.caption("tri = [a, b, c], trap = [a, b, c, d]. Klasifikasi skor: <20 Very Low, 20–40 Low, 40–62 Normal, 62–80 High, ≥80 Peak.")
    with t2:
        tbl = pd.DataFrame([[next(o for p_, d_, o in fis.rules if p_ == p and d_ == d) for d in DELTAS] for p in LEVELS],
                           index=[f"P = {p}" for p in LEVELS], columns=[f"ΔP {d}" for d in DELTAS])
        st.dataframe(tbl, use_container_width=True)
        st.markdown("Status mengikuti level P, **turun satu tingkat** bila beban menurun dan **naik satu tingkat** bila beban meningkat (dibatasi di Very Low dan Peak).")
    with t3:
        c1, c2 = st.columns(2)
        P = c1.slider("Prediksi daya P(t+1) [kW]", 0.0, 7.0, 3.10, 0.05)
        D = c2.slider("Perubahan ΔP [kW]", -2.0, 2.0, -1.20, 0.05)
        r = fis.evaluate(P, D)
        k1, k2, k3 = st.columns(3)
        k1.metric("Skor centroid", r["fuzzy_score"]); k2.metric("Status", r["demand_status"]); k3.metric("Rule aktif", len(r["active_rules"]))
        st.markdown("**Fuzzifikasi:** μ_P = " + ", ".join(f"{k} {v:.3f}" for k, v in r["membership_P"].items() if v > 0)
                    + " · μ_ΔP = " + ", ".join(f"{k} {v:.3f}" for k, v in r["membership_dP"].items() if v > 0))
        st.dataframe(pd.DataFrame(r["active_rules"]).rename(columns={"rule": "Aturan aktif", "weight": "α"}), use_container_width=True, hide_index=True)
        fig = go.Figure(go.Scatter(x=fis.out_universe, y=r["aggregated"], fill="tozeroy", line=dict(color=r["color"])))
        fig.add_vline(x=r["fuzzy_score"], line_dash="dash", annotation_text=f"centroid {r['fuzzy_score']}")
        fig.update_layout(title="Himpunan output teragregasi", xaxis_title="Indeks status", yaxis_title="μ", height=320, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.info(f"**Rekomendasi:** {r['recommendation']}")
    with t4:
        Ps, Ds, S = _surface()
        fig = go.Figure(go.Heatmap(x=Ps, y=Ds, z=S, colorscale="RdYlGn_r", colorbar=dict(title="Skor")))
        fig.update_layout(title="Permukaan kendali FIS (skor terhadap P dan ΔP)", xaxis_title="P(t+1) [kW]", yaxis_title="ΔP [kW]", height=460, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    with t5:
        sc = art.fuzzy_scenarios()
        if sc is not None:
            st.subheader("Skenario uji (termasuk ekstrem)")
            st.dataframe(sc, use_container_width=True, hide_index=True)
        if cons:
            st.subheader("Konsistensi rule")
            st.markdown(f"- Kelengkapan: **{cons['complete_rules']}/15** kombinasi, tanpa konflik\n"
                        f"- Cakupan minimum himpunan: P **{cons['coverage_P']:.2f}**, ΔP **{cons['coverage_dP']:.2f}**\n"
                        f"- Skor turun saat P naik: {cons['violations_P']}/{cons['steps_P']} langkah grid (terburuk {cons['worst_drop_P']:.2f} poin)\n"
                        f"- Skor turun saat ΔP naik: {cons['violations_dP']}/{cons['steps_dP']} langkah (terburuk {cons['worst_drop_dP']:.2f} poin)\n"
                        "- Penurunan kecil (< 2 poin) adalah efek centroid, bukan aturan yang bertentangan.")
        if val:
            st.subheader("Validasi keputusan pada test set")
            cm = pd.DataFrame(val["confusion_matrix"]).reindex(index=LEVELS, columns=LEVELS).fillna(0).astype(int)
            cm.index.name = "Aktual \\ Prediksi"
            st.dataframe(cm, use_container_width=True)
            st.markdown(f"Status dari prediksi Model D dibandingkan dengan status dari beban aktual ({val['n_hours']:,} jam): "
                        f"sama persis **{val['exact_agreement']*100:.1f}%**, selisih ≤ 1 tingkat **{val['within_one_level']*100:.1f}%**, "
                        f"recall/precision Peak **{val['peak_recall']*100:.1f}% / {val['peak_precision']*100:.1f}%**. "
                        "Fuzzy dinilai dari konsistensi dan interpretasi, tidak disamakan dengan akurasi NN.")
        ab = art.fuzzy_ablation()
        if ab:
            st.subheader("Ablation input ΔP")
            dist = pd.DataFrame(ab["distribution"]).reindex(LEVELS)
            st.dataframe(dist, use_container_width=True)
            st.markdown(f"Keputusan sama pada kedua varian: **{ab['agreement']*100:.1f}%** → ΔP mengubah {100 - ab['agreement']*100:.1f}% keputusan.")
    with t6:
        for name, cap in [("fuzzy_membership_plots.png", "Fungsi keanggotaan"), ("fuzzy_control_surface.png", "Permukaan kendali"),
                          ("model_e_forecast_and_fuzzy.png", "Prediksi + status fuzzy 7 hari"), ("fuzzy_ablation.png", "Ablation ΔP")]:
            p = art.image(name)
            if p:
                st.image(str(p), caption=cap, use_container_width=True)
