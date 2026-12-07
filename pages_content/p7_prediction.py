"""Halaman 7: Prediction / Simulation - inferensi ASLI Model D (LSTM) + keputusan fuzzy."""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import artifacts as art
from src import inference as inf
from src.fuzzy_system import MamdaniFuzzyLoadSystem
from src.ui import banner, PLOT_LAYOUT


@st.cache_resource(show_spinner="Memuat Model D (LSTM) ...")
def _pipeline():
    return inf.load_pipeline()


def _pipeline_or_error():
    miss = inf.missing_artifacts()
    if miss:
        st.error("Artefak model belum ada di folder models/: " + ", ".join(miss) + ". Upload dari Google Drive (lihat README).")
        return None
    try:
        return _pipeline()
    except Exception as e:
        st.error(f"Gagal memuat Model D: {e}")
        return None


def _show_result(res, hist=None, actual_next=None, ref_pred=None):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Beban aktual jam terakhir P(t)", f"{res['last_actual_kw']:.3f} kW")
    k2.metric("Prediksi LSTM P(t+1)", f"{res['predicted_kw']:.3f} kW", f"{res['predicted_kw'] - res['last_actual_kw']:+.3f} kW")
    if actual_next is not None:
        k3.metric("Aktual P(t+1)", f"{actual_next:.3f} kW", f"galat {res['predicted_kw'] - actual_next:+.3f} kW", delta_color="off")
    else:
        k3.metric("Skor fuzzy", f"{res['fuzzy_score']} / 100")
    k4.metric("Status beban", res["demand_status"], f"skor {res['fuzzy_score']}", delta_color="off")
    if ref_pred is not None:
        st.caption(f"Verifikasi: prediksi Model D untuk jam yang sama saat evaluasi di notebook = {ref_pred:.4f} kW.")
    if hist is not None:
        show = hist.tail(48)
        t_next = pd.Timestamp(res["forecast_for"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=show.index, y=show[inf.TARGET], mode="lines+markers", name="Riwayat beban", line=dict(color="#38bdf8", width=2.4)))
        fig.add_trace(go.Scatter(x=[show.index[-1], t_next], y=[res["last_actual_kw"], res["predicted_kw"]], mode="lines", name="Proyeksi",
                                 line=dict(color=res["color"], width=3, dash="dash")))
        fig.add_trace(go.Scatter(x=[t_next], y=[res["predicted_kw"]], mode="markers+text", text=[f"<b>{res['predicted_kw']:.3f}</b>"],
                                 textposition="top center", name=f"Prediksi ({res['demand_status']})",
                                 marker=dict(color=res["color"], size=16, symbol="diamond", line=dict(color="white", width=2))))
        if actual_next is not None:
            fig.add_trace(go.Scatter(x=[t_next], y=[actual_next], mode="markers", name="Aktual t+1", marker=dict(color="white", size=11, symbol="x")))
        fig.update_layout(title=f"48 jam terakhir dan prediksi untuk {t_next}", xaxis_title="Waktu", yaxis_title="kW", height=430, **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    st.info(f"**Rekomendasi:** {res['recommendation']}")
    with st.expander("Aturan fuzzy yang aktif"):
        st.dataframe(pd.DataFrame(res["active_rules"]), use_container_width=True, hide_index=True)


def render():
    banner("MODUL 7 &bull; INFERENSI END-TO-END", "🔮 Prediksi Beban & Keputusan Status",
           "Data per jam → feature engineering (sama dengan notebook) → fitur hasil GA → scaler → window PSO → "
           "<b>LSTM Model D</b> (file .keras asli) → ΔP = P(t+1) − P<sub>aktual</sub>(t) → Fuzzy Mamdani → status & rekomendasi.",
           "#0f172a 0%, #1e1b4b 50%, #431407 100%")
    fis = MamdaniFuzzyLoadSystem()
    mode = st.radio("Sumber input:", ["📅 Data uji (test set UCI)", "📁 Upload CSV data per jam", "🎚️ Simulator lapisan fuzzy saja"], horizontal=True)

    if mode.startswith("📅"):
        pipe = _pipeline_or_error()
        if pipe is None:
            return
        hourly = art.hourly_clean()[inf.BASE_COLS]
        tf_ = art.test_frame()
        _, i_va, _ = art.split_bounds()
        stamps = tf_["timestamp"] if tf_ is not None else pd.Series(hourly.index[i_va:])
        st.markdown(f"Model memakai **{pipe['L']} jam** terakhir dengan **{len(pipe['features'])} fitur hasil GA**.")
        k = st.slider("Indeks jam target pada test set", 0, len(stamps) - 1, 100)
        t = pd.Timestamp(stamps.iloc[k])
        hist = hourly.loc[:t - pd.Timedelta(hours=1)].tail(inf.min_history(pipe) + 24)
        try:
            res = inf.predict_and_decide(pipe, hist, fis)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}"); return
        _show_result(res, hist, float(hourly.loc[t, inf.TARGET]),
                     float(tf_["pred_D"].iloc[k]) if tf_ is not None else None)

    elif mode.startswith("📁"):
        pipe = _pipeline_or_error()
        if pipe is None:
            return
        need = inf.min_history(pipe)
        st.markdown(f"Format: kolom `Datetime` + 7 kolom UCI ({', '.join(inf.BASE_COLS)}), data **per jam** berurutan, minimal **{need} baris**.")
        for p in sorted(Path("data").glob("sample_input_*h.csv")) + [Path("models/sample_input_hourly.csv")]:
            if p.exists():
                st.download_button(f"⬇️ Unduh contoh ({p.name})", p.read_bytes(), file_name=p.name, mime="text/csv")
                break
        up = st.file_uploader("Pilih file CSV", type=["csv"])
        if up is not None:
            try:
                df = pd.read_csv(up)
                st.success(f"File terbaca: {df.shape[0]} baris × {df.shape[1]} kolom.")
                h = inf.prepare_hourly(df)
                res = inf.predict_and_decide(pipe, h, fis)
            except Exception as e:
                st.error(f"Gagal memproses file: {e}"); return
            _show_result(res, h)

    else:
        st.caption("Mode ini tidak memakai LSTM: nilai P(t+1) dan ΔP diisi manual untuk menguji respons aturan fuzzy.")
        c1, c2 = st.columns(2)
        P = c1.slider("P(t+1) [kW]", 0.0, 7.0, 2.65, 0.05)
        D = c2.slider("ΔP [kW]", -2.0, 2.0, 0.85, 0.05)
        r = fis.evaluate(P, D)
        a, b = st.columns(2)
        a.metric("Skor fuzzy", f"{r['fuzzy_score']} / 100"); b.metric("Status", r["demand_status"])
        st.info(f"**Rekomendasi:** {r['recommendation']}")
