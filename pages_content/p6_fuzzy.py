"""Halaman 6: Fuzzy Inference System Mamdani (parameter, dasar kuantil statistik, rumus centroid, dan hasil uji)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import artifacts as art
from src.fuzzy_system import COLORS, DELTAS, LEVELS, MamdaniFuzzyLoadSystem, mf
from src.ui import PLOT_CONFIG, banner, style_fig

DCOL = {"Decreasing": "#1f77b4", "Steady": "#2ca02c", "Increasing": "#d62728"}


@st.cache_data(show_spinner="Menghitung permukaan kendali ...")
def _surface():
    return MamdaniFuzzyLoadSystem().surface()


def _plot_mf_group(x, items: dict, colors: dict, title: str, xtitle: str, dash: str = "solid"):
    fig = go.Figure()
    for k, v in items.items():
        fig.add_trace(go.Scatter(x=x, y=mf(x, v), name=k, line=dict(color=colors[k], width=2.4, dash=dash)))
    style_fig(fig, title, height=300, top_margin=80)
    fig.update_layout(xaxis_title=xtitle, yaxis_title="Derajat Keanggotaan (μ)", hovermode="x unified")
    return fig


def render():
    banner(
        "MODUL 6 &bull; LAPISAN KEPUTUSAN",
        "🎛️ Fuzzy Inference System Mamdani",
        r"Input 1: prediksi daya P(t+1) [0–7 kW]. Input 2: ΔP = P(t+1) − P<sub>aktual</sub>(t) [−2…+2 kW]. "
        "Kekuatan rule α = min(μ<sub>P</sub>, μ<sub>ΔP</sub>), implikasi min, agregasi max, defuzzifikasi centroid → Indeks Status 0–100 → 5 status.",
        "#1f0a1a 0%, #831843 55%, #0f172a 100%",
    )
    fis = MamdaniFuzzyLoadSystem()
    cons, val = art.fuzzy_consistency(), art.fuzzy_validation()
    tq = art.train_quantiles()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah aturan", f"{len(fis.rules)} (5 × 3)")
    m2.metric("Konflik rule", "0" if len({(p, d) for p, d, _ in fis.rules}) == len(fis.rules) else "ada")
    m3.metric("Sesuai ±1 tingkat vs aktual", f"{val['within_one_level']*100:.1f}%" if val else "-")
    m4.metric("Recall status Peak", f"{val['peak_recall']*100:.1f}%" if val else "-")

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "📊 Membership & Dasar Threshold",
        "📐 Rumus & Rule Base",
        "🧪 Simulator & Rincian Hitung",
        "🌐 Permukaan Kendali",
        "✅ Uji & Validasi",
        "🖼️ Grafik Asli Colab",
    ])

    # ------------------------------------------------------------------ TAB 1: MF + Statistical Basis
    with t1:
        st.markdown("Setiap variabel memiliki grafik fungsi keanggotaan dan legend masing-masing di kiri atas agar mudah dibaca:")
        st.plotly_chart(_plot_mf_group(fis.p_universe, fis.MF_P, COLORS, "Input 1: Daya Prediksi P(t+1) [kW]", "P(t+1) [kW]"), use_container_width=True, config=PLOT_CONFIG)
        st.plotly_chart(_plot_mf_group(fis.delta_universe, fis.MF_D, DCOL, "Input 2: Perubahan Beban ΔP = P(t+1) − P_aktual(t) [kW]", "ΔP [kW]"), use_container_width=True, config=PLOT_CONFIG)
        st.plotly_chart(_plot_mf_group(fis.out_universe, fis.MF_O, COLORS, "Output: Indeks Status Beban [0–100]", "Indeks Status (0–100)", dash="dot"), use_container_width=True, config=PLOT_CONFIG)

        st.subheader("📌 Dasar Statistik Penentuan Batas (Threshold) Membership Function")
        pq, dq = tq["p_quantiles"], tq["dp_quantiles"]
        st.markdown(f"""
        Batas himpunan fuzzy **tidak dibagi rata secara seragam** karena distribusi beban rumah tangga pada split *training* ({tq['n_train']:,} jam)
        **miring ke kanan (*right-skewed*)** — mayoritas jam berada pada daya rendah–sedang, sedangkan beban puncak hanya terjadi sesekali.
        Oleh karena itu, titik pusat dan batas himpunan diturunkan dari **kuantil empiris data training** (bukan data test):
        """)

        basis_rows = [
            {"Variabel": "P(t+1)", "Himpunan": "Very Low", "Parameter MF": str(fis.MF_P["Very Low"]),
             "Acuan Kuantil Training": f"≤ P10 ({pq['P10']:.2f} kW) hingga P25 ({pq['P25']:.2f} kW)",
             "Interpretasi Fisik": "Beban siaga / malam hari (kulkas, router, standby)."},
            {"Variabel": "P(t+1)", "Himpunan": "Low", "Parameter MF": str(fis.MF_P["Low"]),
             "Acuan Kuantil Training": f"P25–P50 ({pq['P25']:.2f}–{pq['P50']:.2f} kW), puncak 0,60",
             "Interpretasi Fisik": "Aktivitas ringan di bawah median harian."},
            {"Variabel": "P(t+1)", "Himpunan": "Normal", "Parameter MF": str(fis.MF_P["Normal"]),
             "Acuan Kuantil Training": f"Sekitar mean ({tq['p_mean']:.2f} kW) s.d. P75 ({pq['P75']:.2f} kW)",
             "Interpretasi Fisik": "Aktivitas rumah tangga reguler (penerangan + perangkat umum)."},
            {"Variabel": "P(t+1)", "Himpunan": "High", "Parameter MF": str(fis.MF_P["High"]),
             "Acuan Kuantil Training": f"P75–P90 ({pq['P75']:.2f}–{pq['P90']:.2f} kW) hingga P95 ({pq['P95']:.2f} kW)",
             "Interpretasi Fisik": "Beberapa beban besar aktif bersamaan (AC/pemanas + mesin cuci)."},
            {"Variabel": "P(t+1)", "Himpunan": "Peak", "Parameter MF": str(fis.MF_P["Peak"]),
             "Acuan Kuantil Training": f"≥ P95 ({pq['P95']:.2f} kW) & P99 ({pq['P99']:.2f} kW), maks {tq['p_max']:.2f} kW",
             "Interpretasi Fisik": "5% jam dengan beban tertinggi / puncak ekstrem."},
            {"Variabel": "ΔP", "Himpunan": "Decreasing", "Parameter MF": str(fis.MF_D["Decreasing"]),
             "Acuan Kuantil Training": f"Di bawah P25 ΔP ({dq['P25']:.2f}) & P10 ({dq['P10']:.2f} kW)",
             "Interpretasi Fisik": "Penurunan beban signifikan dibanding jam sebelumnya."},
            {"Variabel": "ΔP", "Himpunan": "Steady", "Parameter MF": str(fis.MF_D["Steady"]),
             "Acuan Kuantil Training": f"IQR ΔP ({dq['P25']:.2f} s.d. +{dq['P75']:.2f}) & median |ΔP| = {tq['abs_dp_median']:.2f} kW",
             "Interpretasi Fisik": "Fluktuasi wajar di sekitar kondisi stabil."},
            {"Variabel": "ΔP", "Himpunan": "Increasing", "Parameter MF": str(fis.MF_D["Increasing"]),
             "Acuan Kuantil Training": f"Di atas P75 ΔP (+{dq['P75']:.2f}) & P90 (+{dq['P90']:.2f} kW)",
             "Interpretasi Fisik": "Lonjakan beban signifikan menuju jam berikutnya."},
        ]
        st.dataframe(pd.DataFrame(basis_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Klasifikasi output Indeks Status (0–100): < 20 Very Low · 20–40 Low · 40–62 Normal · 62–80 High · ≥ 80 Peak "
            "(dipilih mengikuti batas irisan kurva keanggotaan output agar transisi antar-kelas seimbang)."
        )

    # ------------------------------------------------------------------ TAB 2: Mathematical Formulas & Rule Base
    with t2:
        st.subheader("📐 Formulasi Matematis Perhitungan Indeks Status (Mamdani)")
        st.markdown("Berikut persamaan lengkap yang digunakan untuk menghitung **Indeks Status (`fuzzy_score`)** dan **Status Beban** dari input $P(t+1)$ dan $\\Delta P$:")
        st.latex(r"\textbf{1. Fuzzifikasi:}\quad \mu_{\text{tri}}(x; a,b,c)=\max\!\left(0,\min\!\left(\frac{x-a}{b-a},\frac{c-x}{c-b}\right)\right),\quad \mu_{\text{trap}}(x; a,b,c,d)=\max\!\left(0,\min\!\left(\frac{x-a}{b-a},1,\frac{d-x}{d-c}\right)\right)")
        st.latex(r"\textbf{2. Firing Strength (AND min):}\quad \alpha_r = \min\big(\mu_{P_r}(P),\; \mu_{\Delta P_r}(\Delta P)\big), \quad r = 1, \dots, 15")
        st.latex(r"\textbf{3. Implikasi (min) \& Agregasi (max):}\quad \mu_{\text{agg}}(z) = \max_{r=1..15}\Big[\min\big(\alpha_r,\; \mu_{\text{Out}, r}(z)\big)\Big], \quad z \in [0, 100]")
        st.latex(r"\textbf{4. Defuzzifikasi Centroid (Indeks Status):}\quad z^* = \text{fuzzy\_score} = \frac{\sum_{z=0}^{100} z \cdot \mu_{\text{agg}}(z)}{\sum_{z=0}^{100} \mu_{\text{agg}}(z)}")
        st.latex(r"\textbf{5. Klasifikasi Status:}\quad \text{Status}(z^*) = \begin{cases} \text{Very Low}, & z^* < 20 \\ \text{Low}, & 20 \le z^* < 40 \\ \text{Normal}, & 40 \le z^* < 62 \\ \text{High}, & 62 \le z^* < 80 \\ \text{Peak}, & z^* \ge 80 \end{cases}")

        st.subheader("📋 Matriks Basis Aturan (15 Aturan Lengkap 5 × 3)")
        tbl = pd.DataFrame([[next(o for p_, d_, o in fis.rules if p_ == p and d_ == d) for d in DELTAS] for p in LEVELS],
                           index=[f"P = {p}" for p in LEVELS], columns=[f"ΔP {d}" for d in DELTAS])
        st.dataframe(tbl, use_container_width=True)
        st.markdown(r"Status mengikuti level $P(t+1)$, **turun satu tingkat** bila beban menurun ($\Delta P$ Decreasing) dan **naik satu tingkat** bila beban meningkat ($\Delta P$ Increasing), dibatasi pada rentang *Very Low*–*Peak*.")

    # ------------------------------------------------------------------ TAB 3: Simulator with live formula walkthrough
    with t3:
        c1, c2 = st.columns(2)
        P = c1.slider("Prediksi daya P(t+1) [kW]", 0.0, 7.0, 3.10, 0.05)
        D = c2.slider("Perubahan ΔP [kW]", -2.0, 2.0, -1.20, 0.05)
        r = fis.evaluate(P, D)
        k1, k2, k3 = st.columns(3)
        k1.metric("Indeks Status (Centroid z*)", f"{r['fuzzy_score']} / 100")
        k2.metric("Status Beban", r["demand_status"])
        k3.metric("Rule Aktif", len(r["active_rules"]))

        num = float((fis.out_universe * r["aggregated"]).sum())
        den = float(r["aggregated"].sum())
        st.markdown(
            "**Langkah Perhitungan:**\n"
            + "- **Fuzzifikasi P**: " + ", ".join(f"{k} = `{v:.3f}`" for k, v in r["membership_P"].items() if v > 0) + "\n"
            + "- **Fuzzifikasi ΔP**: " + ", ".join(f"{k} = `{v:.3f}`" for k, v in r["membership_dP"].items() if v > 0) + "\n"
            + f"- **Centroid**: $z^* = \\frac{{\\sum z\\cdot\\mu_{{agg}}(z)}}{{\\sum \\mu_{{agg}}(z)}} = \\frac{{{num:.2f}}}{{{den:.2f}}} = \\mathbf{{{r['fuzzy_score']:.2f}}}$ → masuk rentang **{r['demand_status']}**."
        )
        st.dataframe(pd.DataFrame(r["active_rules"]).rename(columns={"rule": "Aturan aktif", "weight": "Firing strength (α)"}), use_container_width=True, hide_index=True)

        fig = go.Figure(go.Scatter(x=fis.out_universe, y=r["aggregated"], fill="tozeroy", name="μ_agg(z)", line=dict(color=r["color"])))
        fig.add_vline(x=r["fuzzy_score"], line_dash="dash", annotation_text=f"centroid z* = {r['fuzzy_score']}", annotation_position="top left")
        style_fig(fig, "Himpunan Output Teragregasi & Titik Centroid", height=340, top_margin=75)
        fig.update_layout(xaxis_title="Indeks status (0–100)", yaxis_title="μ")
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
        st.info(f"**Rekomendasi:** {r['recommendation']}")

    # ------------------------------------------------------------------ TAB 4: Control surface
    with t4:
        Ps, Ds, S = _surface()
        fig = go.Figure(go.Heatmap(x=Ps, y=Ds, z=S, colorscale="RdYlGn_r", colorbar=dict(title="Indeks Status")))
        style_fig(fig, "Permukaan Kendali FIS (Indeks Status terhadap P dan ΔP)", height=460, top_margin=70)
        fig.update_layout(xaxis_title="P(t+1) [kW]", yaxis_title="ΔP [kW]")
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

    # ------------------------------------------------------------------ TAB 5: Validation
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

    # ------------------------------------------------------------------ TAB 6: Colab plots
    with t6:
        for name, cap in [("fuzzy_membership_plots.png", "Fungsi keanggotaan"), ("fuzzy_control_surface.png", "Permukaan kendali"),
                          ("model_e_forecast_and_fuzzy.png", "Prediksi + status fuzzy 7 hari"), ("fuzzy_ablation.png", "Ablation ΔP")]:
            p = art.image(name)
            if p:
                st.image(str(p), caption=cap, use_container_width=True)
