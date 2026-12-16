"""
Halaman 2: Dataset Explorer & Exploratory Data Analysis (EDA)
Kelompok 6 - Household Electricity Load Forecasting
"""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src import artifacts as art
from src.ui import PLOT_CONFIG, banner, style_fig


DATA_DICTIONARY = [
    {"Kolom": "Date & Time", "Jenis": "Mentah (UCI)", "Satuan": "dd/mm/yyyy HH:MM:SS", "Keterangan": "Waktu pengukuran setiap 1 menit (16 Des 2006 – 26 Nov 2010), digabung menjadi indeks Datetime per jam."},
    {"Kolom": "Global_active_power", "Jenis": "Mentah & Target", "Satuan": "kW", "Keterangan": "Daya aktif rata-rata rumah tangga per jam. Menjadi target prediksi P(t+1) karena tagihan listrik pelanggan rumah tangga (PLN) dihitung berdasarkan energi aktif (kWh)."},
    {"Kolom": "Global_reactive_power", "Jenis": "Mentah (Input)", "Satuan": "kW / kVAR (UCI)", "Keterangan": "Daya reaktif rata-rata rumah tangga. Tidak menjadi target karena tidak ditransaksikan pada pelanggan rumah tangga, namun diuji sebagai fitur input karena mencerminkan beban induktif/motor."},
    {"Kolom": "Voltage", "Jenis": "Mentah (Input)", "Satuan": "Volt (V)", "Keterangan": "Tegangan rata-rata per jam pada jaringan rumah tangga."},
    {"Kolom": "Global_intensity", "Jenis": "Mentah (Input)", "Satuan": "Ampere (A)", "Keterangan": "Arus listrik rata-rata rumah tangga. Berkorelasi sangat kuat (~1,00) dengan Global_active_power."},
    {"Kolom": "Sub_metering_1", "Jenis": "Mentah (Input)", "Satuan": "Wh / menit", "Keterangan": "Energi aktif sub-meter 1 (area dapur: mesin pencuci piring, oven, microwave)."},
    {"Kolom": "Sub_metering_2", "Jenis": "Mentah (Input)", "Satuan": "Wh / menit", "Keterangan": "Energi aktif sub-meter 2 (area cuci: mesin cuci, pengering, kulkas, lampu ruangan tsb)."},
    {"Kolom": "Sub_metering_3", "Jenis": "Mentah (Input)", "Satuan": "Wh / menit", "Keterangan": "Energi aktif sub-meter 3 (pemanas air listrik dan pendingin ruangan / AC)."},
    {"Kolom": "Sub_metering_remainder", "Jenis": "Rekayasa (Input)", "Satuan": "Wh / menit", "Keterangan": "Energi tak terukur di luar sub-meter 1–3: (Global_active_power × 1000 / 60) − (Sub_1 + Sub_2 + Sub_3)."},
    {"Kolom": "gap_lag_1, 2, 3, 24", "Jenis": "Rekayasa (Input)", "Satuan": "kW", "Keterangan": "Nilai historis Global_active_power pada 1, 2, 3, dan 24 jam sebelumnya."},
    {"Kolom": "rolling_mean_24h", "Jenis": "Rekayasa (Input)", "Satuan": "kW", "Keterangan": "Rata-rata bergerak Global_active_power 24 jam terakhir (shift 1 jam agar kausal)."},
    {"Kolom": "hour_sin, hour_cos", "Jenis": "Rekayasa Waktu", "Satuan": "[-1, 1]", "Keterangan": "Cyclical encoding jam dalam sehari (periode 24 jam) agar jam 23:00 berdekatan dengan 00:00 — BUKAN sudut fasa listrik cos φ."},
    {"Kolom": "dayofweek_sin, dayofweek_cos", "Jenis": "Rekayasa Waktu", "Satuan": "[-1, 1]", "Keterangan": "Cyclical encoding hari dalam seminggu (periode 7 hari) — BUKAN faktor daya cos φ."},
    {"Kolom": "is_weekend", "Jenis": "Rekayasa Waktu", "Satuan": "{0, 1}", "Keterangan": "Indikator akhir pekan (Sabtu/Minggu = 1) untuk membedakan pola aktivitas rumah tangga."},
]


def _power_factor_series(df: pd.DataFrame) -> pd.Series:
    """Hitung estimasi faktor daya cos φ = P / sqrt(P^2 + Q^2) dari daya aktif & reaktif."""
    p = df["Global_active_power"].astype(float)
    q = df["Global_reactive_power"].astype(float)
    s = np.sqrt(p ** 2 + q ** 2)
    pf = pd.Series(np.where(s > 1e-6, p / s, np.nan), index=df.index)
    return pf.clip(0.0, 1.0)


def render():
    banner(
        "MODUL 2 &bull; EKSPLORASI DATA",
        "📊 Dataset Explorer & Karakteristik Beban Listrik",
        "Eksplorasi dataset <b>UCI Machine Learning Repository ID 235</b> (<i>Individual Household Electric Power Consumption</i>), "
        "Sceaux, Prancis — 16 Desember 2006 s.d. 26 November 2010 (~4 tahun pengamatan kontinu).",
        "#0f172a 0%, #1e3a8a 55%, #0f172a 100%",
    )

    summary = art.dataset_summary() or {
        "total_raw_rows": 2075259,
        "total_hourly_rows": 34565,
        "target_stats": {"mean": 1.0933, "std": 0.8963, "min": 0.124, "p25": 0.3423, "median": 0.8029, "p75": 1.5858, "p90": 2.338, "max": 6.5605},
    }
    df_clean = art.hourly_clean()
    audit = art.missing_audit()
    raw5 = art.raw_first5()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Mentah (Menit)", f"{summary['total_raw_rows']:,}")
    c2.metric("Data Bersih (Per Jam)", f"{summary['total_hourly_rows']:,}")
    c3.metric("Rata-rata Beban", f"{summary['target_stats']['mean']:.3f} kW")
    c4.metric("Beban Puncak Maks", f"{summary['target_stats']['max']:.3f} kW")

    st.markdown("---")

    t_desc, t_ts, t_miss, t_sub, t_diurnal, t_corr, t_colab = st.tabs([
        "📄 Profil Dataset & cos φ",
        "📈 Runtun Waktu Interaktif",
        "🔍 Audit Data Hilang & Anomali",
        "📊 Proporsi Energi (Bar)",
        "⏰ Pola Diurnal (24 Jam)",
        "🔥 Matriks Korelasi",
        "🖼️ Grafik Asli Colab",
    ])

    # ------------------------------------------------------------------ TAB 1: Profil Dataset & cos phi
    with t_desc:
        st.subheader("1. Gambaran Umum Dataset & 5 Baris Sampel Awal")
        st.markdown("""
        Dataset berasal dari pengukuran konsumsi listrik **satu rumah tangga di Sceaux (dekat Paris, Prancis)** dengan resolusi **1 menit**
        dari **16 Desember 2006 pukul 17:24** hingga **26 November 2010 pukul 21:02** (**2.075.259 baris mentah**, `~127 MB`).
        Sumber resmi: https://archive.ics.uci.edu/dataset/235.
        """)

        col_raw, col_clean = st.columns(2)
        with col_raw:
            st.markdown("**5 Baris Pertama Data Mentah (Resolusi 1 Menit):**")
            if raw5 is not None:
                st.dataframe(raw5, use_container_width=True, hide_index=True)
            else:
                st.info("File `data/raw_first5.csv` belum tersedia.")
        with col_clean:
            st.markdown("**5 Baris Pertama Data Bersih (Agregasi Per Jam + Fitur):**")
            show_cols = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_remainder"]
            avail = [c for c in show_cols if c in df_clean.columns]
            st.dataframe(df_clean[avail].head(5).round(4), use_container_width=True)

        st.subheader("2. Kamus Variabel & Rasionalisasi Target vs Fitur Input")
        st.dataframe(pd.DataFrame(DATA_DICTIONARY), use_container_width=True, hide_index=True)

        st.info(
            "⚡ **Mengapa `Global_active_power` menjadi target, bukan `Global_reactive_power`?** "
            "Pada transaksi listrik pelanggan rumah tangga (seperti tarif PLN), pelanggan hanya membayar **energi aktif (kWh)**, sedangkan "
            "**energi reaktif (kVARh)** umumnya tidak ditagihkan ke konsumen residensial. Oleh karena itu target prediksi adalah daya aktif $P(t+1)$ (kW), "
            "sementara `Global_reactive_power` tetap diuji sebagai kandidat fitur input karena memberi sinyal aktivitas peralatan induktif/motor."
        )

        st.subheader("3. Analisis Faktor Daya (cos φ) vs Encoding Waktu (hour_cos / dayofweek_cos)")
        if "Global_reactive_power" in df_clean.columns:
            pf = _power_factor_series(df_clean).dropna()
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Rata-rata cos φ (estimasi)", f"{pf.mean():.3f}")
            p2.metric("Median cos φ", f"{pf.median():.3f}")
            p3.metric("Kuartil Bawah (P25)", f"{pf.quantile(0.25):.3f}")
            p4.metric("Kuartil Atas (P75)", f"{pf.quantile(0.75):.3f}")

            st.markdown(r"""
            - **Faktor Daya ($\cos\phi$)**: dihitung dari hubungan daya aktif $P$ dan daya reaktif $Q$, yaitu $\cos\phi = \frac{P}{\sqrt{P^2 + Q^2}}$.
              Pada **beban konsumsi rumah tangga**, $\cos\phi$ **tidak konstan** (berbeda dengan pembangkit listrik yang faktor dayanya dijaga tetap) karena
              kombinasi peralatan berubah setiap jam: beban resistif murni (pemanas air, oven) mendekati $\cos\phi \approx 1$, sedangkan beban induktif/motor atau standby
              (kulkas, mesin cuci, pompa, adaptor elektronik) menurunkan $\cos\phi$.
            - **Jangan tertukar dengan `hour_cos` & `dayofweek_cos`**: kolom `hour_sin`, `hour_cos`, `dayofweek_sin`, `dayofweek_cos` adalah **transformasi trigonometri waktu**
              ($\cos(2\pi \cdot \text{jam}/24)$ dan $\cos(2\pi \cdot \text{hari}/7)$) untuk merepresentasikan sifat siklik waktu bagi LSTM — **bukan** faktor daya listrik $\cos\phi$.
            """)

            fig_pf = go.Figure(go.Histogram(x=pf, nbinsx=50, name="Distribusi cos φ estimasi", marker_color="#38bdf8"))
            style_fig(fig_pf, "Distribusi Estimasi Faktor Daya Rumah Tangga (cos φ = P / √(P² + Q²))", height=320, top_margin=65)
            fig_pf.update_layout(xaxis_title="Estimasi cos φ", yaxis_title="Jumlah Jam", showlegend=False)
            st.plotly_chart(fig_pf, use_container_width=True, config=PLOT_CONFIG)

    # ------------------------------------------------------------------ TAB 2: Interactive Time-Series (FULL DATA, range window)
    with t_ts:
        st.subheader("Kurva Profil Beban Listrik Runtun Waktu")
        st.markdown(
            "Grafik memuat **seluruh seri waktu bersih (34.565 jam)** sehingga Anda dapat menggeser (*pan*) ke kiri/kanan "
            "maupun melakukan *zoom* di luar jendela awal tanpa area kosong."
        )

        view_option = st.selectbox(
            "Pilih Jendela Awal Pengamatan:",
            [
                "Sampel 30 Hari Terakhir (720 Jam)",
                "Sampel 7 Hari Terakhir (168 Jam)",
                "Sampel 90 Hari Terakhir (3 Bulan)",
                "Periode Anomali September 2010 (20 Sep – 3 Okt)",
                "Seluruh Rentang (Des 2006 – Nov 2010)",
            ],
        )

        lo, hi = df_clean.index.min(), df_clean.index.max()
        if "7 Hari" in view_option:
            end = hi
            start = max(lo, end - pd.Timedelta(hours=168 - 1))
        elif "30 Hari" in view_option:
            end = hi
            start = max(lo, end - pd.Timedelta(hours=720 - 1))
        elif "90 Hari" in view_option:
            end = hi
            start = max(lo, end - pd.Timedelta(hours=2160 - 1))
        elif "September 2010" in view_option:
            start = pd.Timestamp("2010-09-20 00:00:00")
            end = pd.Timestamp("2010-10-03 23:00:00")
        else:
            start, end = lo, hi

        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=df_clean.index,
            y=df_clean["Global_active_power"],
            mode="lines",
            name="Daya Aktif (kW)",
            connectgaps=False,
            line=dict(color="#00e676", width=1.8),
            hovertemplate="Waktu: %{x}<br>Daya: <b>%{y:.3f} kW</b><extra></extra>",
        ))

        mean_val = float(df_clean.loc[start:end, "Global_active_power"].mean())
        fig_ts.add_hline(
            y=mean_val,
            line_dash="dash",
            line_color="#38bdf8",
            annotation_text=f"Rata-rata jendela awal: {mean_val:.2f} kW",
            annotation_position="top left",
        )

        style_fig(fig_ts, f"Profil Beban Listrik Rumah Tangga ({view_option})", height=460, top_margin=85)
        fig_ts.update_layout(
            dragmode="pan",
            hovermode="x unified",
            xaxis_title="Waktu (Timestamp)",
            yaxis_title="Daya Aktif (kW)",
            margin=dict(l=50, r=25, t=85, b=75),
        )
        fig_ts.update_xaxes(
            type="date",
            range=[start, end],
            minallowed=lo,
            maxallowed=hi,
            rangeslider=dict(visible=True, range=[lo, hi], thickness=0.10),
            showspikes=True,
            spikemode="across",
        )
        fig_ts.update_yaxes(fixedrange=True)
        st.plotly_chart(fig_ts, use_container_width=True, config=PLOT_CONFIG)

        if "September 2010" in view_option:
            st.warning(
                "🔍 **Penjelasan segmen datar 25–28 September 2010 (~2,338 kW):** Segmen tersebut **bukan** pemakaian konstan secara fisik, "
                "melainkan hasil interpolasi linier pada celah data hilang beruntun sepanjang **5.237 menit (~3,64 hari)** di dataset mentah UCI (`?`). "
                "Lihat tab **Audit Data Hilang & Anomali** untuk rincian lengkapnya."
            )

    # ------------------------------------------------------------------ TAB 3: Missing Value & Anomaly Audit
    with t_miss:
        st.subheader("Audit Data Hilang (Missing Values) pada Dataset Mentah UCI")
        if audit:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Baris Mentah Kosong (?)", f"{audit['missing_raw_rows']:,}", f"{audit['missing_pct']:.2f}% dari total", delta_color="off")
            a2.metric("Jumlah Blok Kosong", f"{audit['total_blocks']}", f"{audit['short_blocks_le_60m']} pendek ≤60m · {audit['long_blocks_gt_60m']} panjang", delta_color="off")
            a3.metric("Jam Tanpa Observasi", f"{audit['hourly_zero_obs']:,}", f"dari {audit['hourly_span_total']:,} jam rentang", delta_color="off")
            a4.metric("Jam Parsial (<60 mnt)", f"{audit['hourly_partial']:,}", f"{audit['hourly_full_60min']:,} jam lengkap 60/60", delta_color="off")

            st.markdown(rf"""
            **Penjelasan Teknis Penanganan Data Hilang:**
            1. Dataset mentah per menit memiliki **{audit['missing_raw_rows']:,} baris kosong (`?`)** yang terdistribusi dalam **{audit['total_blocks']} blok**
               ({audit['short_blocks_le_60m']} blok pendek $\le 60$ menit dan {audit['long_blocks_gt_60m']} blok panjang $> 60$ menit; median panjang blok = {audit['median_block_minutes']:.0f} menit, terpanjang = {audit['max_block_minutes']:,} menit / ~{audit['max_block_minutes']/1440:.1f} hari).
            2. Pada notebook (`SEL 2.1`), celah pendek $\le 60$ menit diinterpolasi linier pada resolusi menit, lalu diagregasi per jam (`resample('1h').mean()`),
               dan celah panjang diinterpolasi linier pada skala jam agar model *sequence* LSTM tetap menerima jendela waktu kontinu 24 jam tanpa putus.
            3. **Anomali Datar Akhir September 2010**: pada rentang **20 Sep – 3 Okt 2010** (336 jam), terdapat **247 jam lengkap**, **2 jam parsial**, dan **87 jam tanpa data mentah sama sekali**
               (blok kosong `2010-09-25 03:56` s.d. `2010-09-28 19:12` = **5.237 menit / 3,64 hari**). Karena nilai batas sebelum dan sesudah celah berada di sekitar `2,338 kW`,
               interpolasi linier menghasilkan garis datar `2,338 kW` pada kurva bersih.
            4. **Catatan Keputusan Teknis**: menghapus blok panjang akan memutus kontinuitas jendela *sliding window* LSTM dan mengurangi jumlah sampel uji, sedangkan interpolasi menjaga kontinuitas runtun waktu
               dengan konsekuensi munculnya segmen datar sintetis pada celah multi-hari (diperlukan pencatatan eksplisit saat interpretasi grafik dan dapat ditindaklanjuti dengan *masking* target pada studi lanjutan).
            """)

            col_m1, col_m2 = st.columns([1.1, 1])
            with col_m1:
                mdf = pd.DataFrame(audit["monthly_missing_pct"])
                fig_m = go.Figure(go.Bar(x=mdf["month"], y=mdf["missing_pct"], name="% Missing", marker_color="#ef4444"))
                style_fig(fig_m, "Persentase Data Mentah Kosong per Bulan (2006–2010)", height=360, top_margin=65)
                fig_m.update_layout(xaxis_title="Bulan", yaxis_title="Missing (%)", showlegend=False)
                st.plotly_chart(fig_m, use_container_width=True, config=PLOT_CONFIG)
            with col_m2:
                st.markdown("**10 Blok Data Kosong Terpanjang (Resolusi Menit):**")
                bdf = pd.DataFrame(audit["top_10_missing_blocks"]).rename(columns={
                    "start": "Mulai", "end": "Selesai", "minutes": "Durasi (menit)", "hours": "Jam", "days": "Hari",
                })
                st.dataframe(bdf, use_container_width=True, hide_index=True)
        else:
            st.info("File `data/missing_audit.json` belum tersedia.")

    # ------------------------------------------------------------------ TAB 4: Energy Proportions (NO PIE CHART!)
    with t_sub:
        st.subheader("Distribusi Konsumsi Energi Berdasarkan Sub-metering (Bar Chart)")
        st.markdown("""
        Dataset memiliki 3 sensor energi aktif sub-metering (dalam **Wh/menit**) ditambah fitur rekayasa **Energi Tak Terukur (*Unmetered Remainder*)**:
        - **Sub 1 (Dapur)**: mesin pencuci piring, oven, dan microwave.
        - **Sub 2 (Ruang Cuci)**: mesin cuci, pengering pakaian, kulkas, dan lampu ruangan tersebut.
        - **Sub 3 (Pemanas Air & AC)**: pemanas air listrik dan pendingin ruangan.
        - **Sub 4 (`Sub_metering_remainder`)**: selisih antara total energi aktif dengan jumlah Sub 1–3, yaitu seluruh peralatan rumah tangga lain yang tidak terpasang sub-meter khusus.
        """)

        if "Sub_metering_1" in df_clean.columns:
            sub1_m = float(df_clean["Sub_metering_1"].mean())
            sub2_m = float(df_clean["Sub_metering_2"].mean())
            sub3_m = float(df_clean["Sub_metering_3"].mean())
            sub4_m = float(df_clean["Sub_metering_remainder"].mean()) if "Sub_metering_remainder" in df_clean.columns else 0.0
        else:
            sub1_m, sub2_m, sub3_m, sub4_m = 1.12, 1.30, 6.46, 9.34

        total_wh = sub1_m + sub2_m + sub3_m + sub4_m
        sub_df = pd.DataFrame({
            "Kategori": [
                "Sub 1: Dapur (Kitchen)",
                "Sub 2: Ruang Cuci (Laundry)",
                "Sub 3: Pemanas Air & AC",
                "Remainder: Beban Tak Terukur (Unmetered)",
            ],
            "Rata-rata (Wh/menit)": [sub1_m, sub2_m, sub3_m, sub4_m],
            "Warna": ["#f59e0b", "#3b82f6", "#ec4899", "#00e676"],
        })
        sub_df["Proporsi (%)"] = 100.0 * sub_df["Rata-rata (Wh/menit)"] / total_wh
        sub_df = sub_df.sort_values("Rata-rata (Wh/menit)", ascending=True)

        col_bar, col_desc = st.columns([1.3, 1])
        with col_bar:
            fig_bar = go.Figure(go.Bar(
                x=sub_df["Proporsi (%)"],
                y=sub_df["Kategori"],
                orientation="h",
                marker_color=sub_df["Warna"],
                text=[f"{p:.1f}% ({w:.2f} Wh/mnt)" for p, w in zip(sub_df["Proporsi (%)"], sub_df["Rata-rata (Wh/menit)"])],
                textposition="outside",
                hovertemplate="%{y}<br>Proporsi: <b>%{x:.2f}%</b><extra></extra>",
            ))
            style_fig(fig_bar, "Kontribusi Rata-rata Konsumsi Energi per Sub-meter", height=380, top_margin=65)
            fig_bar.update_layout(
                xaxis_title="Proporsi terhadap Total Energi (%)",
                xaxis=dict(range=[0, sub_df["Proporsi (%)"].max() * 1.28]),
                showlegend=False,
                margin=dict(l=20, r=30, t=65, b=45),
            )
            st.plotly_chart(fig_bar, use_container_width=True, config=PLOT_CONFIG)

        with col_desc:
            st.markdown("### Ringkasan Kuantitatif:")
            st.dataframe(
                sub_df[["Kategori", "Rata-rata (Wh/menit)", "Proporsi (%)"]].sort_values("Proporsi (%)", ascending=False).round(2),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Catatan: visualisasi disajikan menggunakan diagram batang horizontal (bukan pie/donut chart) agar perbandingan magnitudo antar-submeter terbaca presisi."
            )

    # ------------------------------------------------------------------ TAB 5: Diurnal 24h Profile (Weekday vs Weekend)
    with t_diurnal:
        st.subheader("Siklus Diurnal 24 Jam (Pola Beban Harian)")
        st.markdown(
            "**Profil diurnal** adalah pola variasi rata-rata beban listrik dalam satu siklus harian penuh (**jam 00:00 hingga 23:00**). "
            "Grafik di bawah membandingkan rata-rata keseluruhan serta perbedaan antara **hari kerja (Weekday)** dan **akhir pekan (Weekend)**."
        )

        if isinstance(df_clean.index, pd.DatetimeIndex):
            overall = df_clean.groupby(df_clean.index.hour)["Global_active_power"].mean()
            wkday = df_clean[df_clean["is_weekend"] == 0].groupby(df_clean[df_clean["is_weekend"] == 0].index.hour)["Global_active_power"].mean()
            wkend = df_clean[df_clean["is_weekend"] == 1].groupby(df_clean[df_clean["is_weekend"] == 1].index.hour)["Global_active_power"].mean()

            fig_diurnal = go.Figure()
            fig_diurnal.add_trace(go.Bar(x=overall.index, y=overall.values, name="Rata-rata Semua Hari", marker_color="rgba(56, 189, 248, 0.35)"))
            fig_diurnal.add_trace(go.Scatter(x=wkday.index, y=wkday.values, mode="lines+markers", name="Hari Kerja (Weekday)", line=dict(color="#3b82f6", width=2.5)))
            fig_diurnal.add_trace(go.Scatter(x=wkend.index, y=wkend.values, mode="lines+markers", name="Akhir Pekan (Weekend)", line=dict(color="#f59e0b", width=2.5)))

            style_fig(fig_diurnal, "Profil Beban Diurnal 24 Jam: Hari Kerja vs Akhir Pekan", height=430, top_margin=85)
            fig_diurnal.update_layout(
                xaxis=dict(title="Jam dalam Sehari (0 – 23)", tickmode="linear", tick0=0, dtick=1),
                yaxis_title="Rata-rata Daya Aktif (kW)",
                hovermode="x unified",
            )
            st.plotly_chart(fig_diurnal, use_container_width=True, config=PLOT_CONFIG)

            peak_hr = int(overall.idxmax())
            low_hr = int(overall.idxmin())
            st.info(
                f"💡 **Observasi Diurnal**: Beban terendah terjadi pada pukul **{low_hr:02d}:00** ({overall.loc[low_hr]:.2f} kW), "
                f"lalu naik pada pagi hari dan mencapai puncak malam (*evening peak*) sekitar pukul **{peak_hr:02d}:00** ({overall.loc[peak_hr]:.2f} kW). "
                f"Pada **akhir pekan** (`is_weekend=1`), konsumsi siang hari (10:00–17:00) rata-rata lebih tinggi dibanding hari kerja karena penghuni lebih banyak beraktivitas di rumah."
            )

    # ------------------------------------------------------------------ TAB 6: Correlation Matrix
    with t_corr:
        st.subheader("Matriks Korelasi Pearson Variabel Listrik")
        df_corr_src = df_clean.copy()
        if "Global_reactive_power" in df_corr_src.columns:
            df_corr_src["cos_phi_est"] = _power_factor_series(df_corr_src)

        corr_cols = [
            "Global_active_power", "Global_reactive_power", "cos_phi_est", "Voltage",
            "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Sub_metering_remainder",
        ]
        valid_cols = [c for c in corr_cols if c in df_corr_src.columns]

        if len(valid_cols) > 2:
            corr_mat = df_corr_src[valid_cols].corr()
            fig_corr = px.imshow(
                corr_mat,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
                template="plotly_dark",
                title="Heatmap Korelasi Pearson Variabel Kelistrikan",
            )
            fig_corr.update_layout(
                paper_bgcolor="rgba(15, 23, 42, 0.6)",
                plot_bgcolor="rgba(15, 23, 42, 0.6)",
                height=500,
                margin=dict(l=30, r=20, t=60, b=30),
            )
            st.plotly_chart(fig_corr, use_container_width=True, config=PLOT_CONFIG)
            r_pq = float(corr_mat.loc["Global_active_power", "Global_reactive_power"]) if "Global_reactive_power" in corr_mat else 0.0
            r_pi = float(corr_mat.loc["Global_active_power", "Global_intensity"]) if "Global_intensity" in corr_mat else 0.0
            st.caption(
                f"Korelasi `Global_active_power` dengan `Global_intensity` sebesar {r_pi:.2f} (multikolinear kuat karena P = V·I·cos φ), "
                f"sedangkan korelasi dengan `Global_reactive_power` hanya {r_pq:.2f} (lemah)."
            )

    # ------------------------------------------------------------------ TAB 7: Original Colab Figures
    with t_colab:
        st.subheader("🖼️ Grafik Eksplorasi Data Asli Google Colab (models/figures)")
        st.markdown("Visualisasi statis resolusi tinggi yang dihasilkan langsung oleh kode Google Colab (Sel 1 / Sel 2):")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            p_ts = Path("models/figures/eda_timeseries.png")
            if p_ts.exists():
                st.image(str(p_ts), caption="1. Rata-Rata Harian & Profil Dua Minggu Pertama (eda_timeseries.png)", use_container_width=True)
            p_m = Path("models/figures/eda_bulanan.png")
            if p_m.exists():
                st.image(str(p_m), caption="3. Rata-Rata Bulanan - Pola Musiman Dingin vs Panas (eda_bulanan.png)", use_container_width=True)

        with col_g2:
            p_dist = Path("models/figures/eda_distribusi_profil.png")
            if p_dist.exists():
                st.image(str(p_dist), caption="2. Distribusi Beban, Profil Jam Sehari, & Profil Hari (eda_distribusi_profil.png)", use_container_width=True)
            p_corr = Path("models/figures/eda_korelasi.png")
            if p_corr.exists():
                st.image(str(p_corr), caption="4. Matriks Korelasi Lengkap Seluruh Fitur (eda_korelasi.png)", use_container_width=True)
