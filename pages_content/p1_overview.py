"""
Halaman 1: Project Overview
Semua angka dibaca dari artefak notebook TUBES_KB_Kelompok6_v2.ipynb.
"""
import streamlit as st
from src import artifacts as art
from src.ui import banner, card, fmt


def render():
    banner("TUGAS BESAR KECERDASAN BUATAN &bull; GASAL 2026/2027",
           "⚡ Household Electricity Load Forecasting",
           "Sistem hibrida: <strong>GA</strong> (seleksi fitur) &bull; <strong>PSO</strong> (tuning hyperparameter) &bull; "
           "<strong>LSTM</strong> (prediksi daya aktif 1 jam ke depan) &bull; <strong>Fuzzy Mamdani</strong> "
           "(keputusan 5 status beban) &bull; <strong>Streamlit</strong>.")

    comp, naive, sel, val = art.comparison(), art.naive(), art.ga_selection(), art.fuzzy_validation()
    s = art.dataset_summary()
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        if comp is not None:
            b = art.best_model_row()
            card("RMSE test terendah", f"{b['RMSE (kW)']:.4f} kW",
                 f"{b['Model']} · ±{fmt(b['RMSE std'])} antar-seed")
        else:
            card("RMSE test terendah", "-", "all_models_comparison.csv belum ada")
    with m2:
        if comp is not None and naive is not None:
            pers = float(naive["RMSE"].iloc[0])
            lo = 100 * (1 - comp["RMSE (kW)"].max() / pers); hi = 100 * (1 - comp["RMSE (kW)"].min() / pers)
            card("Lebih baik dari naif", f"−{lo:.1f}–{hi:.1f}%", f"RMSE LSTM vs persistence {pers:.4f} kW", "#38bdf8")
        else:
            card("Lebih baik dari naif", "-", "naive_baselines.json belum ada", "#38bdf8")
    with m3:
        if sel:
            card("Seleksi fitur GA", f"{len(sel['selected_features'])} dari {len(sel['all_candidate_features'])}",
                 f"kandidat fitur · seed terbaik {sel.get('best_seed', '-')}", "#f59e0b")
        else:
            card("Seleksi fitur GA", "-", "selected_features_ga.json belum ada", "#f59e0b")
    with m4:
        if val:
            card("Keputusan fuzzy sesuai", f"{val['within_one_level']*100:.1f}%",
                 f"±1 tingkat vs beban aktual (persis {val['exact_agreement']*100:.1f}%)", "#ec4899")
        else:
            card("Keputusan fuzzy sesuai", "-", "fuzzy_decision_validation.json belum ada", "#ec4899")

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("👥 Tim Pengembang (Kelompok 6)")
        st.markdown("""
- **Institusi**: S1 Teknik Elektro, Institut Teknologi Kalimantan (ITK)
- **Mata Kuliah**: Kecerdasan Buatan (TE2514031) - Kelas B
- **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.

**Anggota:**
1. **Syahrizal Setiawan Ernaldi (04231083)**
2. **Ferdi Pratama (04231032)**
3. **Muhammad Umar Alfaradays (04241070)**
4. **Muhammad Rizky Dimas Pratama (04231061)**
""")
    with col_r:
        st.subheader("🎯 Problem & Data")
        tr, va, n = art.split_bounds()
        st.markdown(f"""
- **Problem**: beban listrik rumah tangga berfluktuasi tajam dari jam ke jam; prediksi 1 jam ke depan dipakai sebagai peringatan dini.
- **Tujuan**: memprediksi daya aktif $P(t+1)$ (kW) lalu menerjemahkannya menjadi 5 status beban dengan fuzzy.
- **Dataset**: UCI ID 235 *Individual Household Electric Power Consumption*, {s.get('total_raw_rows', 2075259):,} data per menit → {n:,} data per jam.
- **Split kronologis**: train {tr:,} jam · validation {va - tr:,} jam · test {n - va:,} jam. Scaler, GA, dan PSO hanya memakai train/validation.
- **Sumber dataset**: https://archive.ics.uci.edu/dataset/235
""")

    st.markdown("---")
    st.subheader("🔄 Alur Sistem End-to-End")
    pso_d, pso_c = art.pso_best("D"), art.pso_best("C")
    hp_d = pso_d["best_hyperparameters"] if pso_d else {}
    hp_c = pso_c["best_hyperparameters"] if pso_c else {}
    ga_cfg = (sel or {}).get("ga_config", {})
    steps = [
        ("1. Preprocessing", "Interpolasi linier celah ≤ 60 menit, rata-rata per jam, fitur Sub_metering_remainder, lag 1/2/3/24 jam, rolling mean 24 jam, encoding sin/cos jam & hari.", "#3b82f6"),
        ("2. Split & baseline naif", "Split kronologis 70/15/15; pembanding naif persistence, seasonal 24 jam, dan rolling mean.", "#6366f1"),
        ("3. Genetic Algorithm", f"Kromosom biner 17 gen, populasi {ga_cfg.get('population', 12)}, {ga_cfg.get('generations', 10)} generasi, seed {ga_cfg.get('seeds', [42, 7, 2026])}; fitness 1/RMSE_val − α·(fitur/17).", "#10b981"),
        ("4. Particle Swarm Optimization", f"8 partikel × 6 iterasi, dijalankan terpisah untuk Model C (window {hp_c.get('sequence_length', '-')} h, {hp_c.get('lstm_units', '-')} unit) dan Model D (window {hp_d.get('sequence_length', '-')} h, {hp_d.get('lstm_units', '-')} unit).", "#f59e0b"),
        ("5. LSTM", "Input(L, n) → LSTM → Dropout → Dense(16, ReLU) → Dense(1); Adam, MSE, early stopping 5; 4 konfigurasi × 3 seed.", "#8b5cf6"),
        ("6. Fuzzy Mamdani", "Input P(t+1) dan ΔP = P(t+1) − P_aktual(t); 15 aturan; implikasi min, agregasi max, centroid → 5 status.", "#ec4899"),
        ("7. Dashboard", "Model D dimuat dari file .keras untuk prediksi sungguhan di halaman Prediction.", "#06b6d4"),
    ]
    for title, desc, color in steps:
        st.markdown(f"""
        <div style="background: rgba(30,41,59,0.7); border-left: 5px solid {color}; padding: 12px 18px; border-radius: 10px; margin-bottom: 10px;">
            <strong style="color:{color};">{title}</strong>
            <p style="margin:4px 0 0 0; color:#cbd5e1; font-size:0.95rem;">{desc}</p>
        </div>""", unsafe_allow_html=True)
