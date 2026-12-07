# Household Load Forecasting & Fuzzy Decision — Kelompok 6 (Kelas B)
Tugas Besar Kecerdasan Buatan TE2514031 · Teknik Elektro ITK · Gasal 2026/2027

Sistem AI hibrida: **GA** (seleksi fitur) + **PSO** (tuning hyperparameter) + **LSTM** (prediksi daya aktif 1 jam ke depan)
+ **Fuzzy Mamdani** (5 status beban) + **Streamlit** (dashboard).

- Dashboard: https://household-load-kelompok6-itk.streamlit.app/
- Dataset: UCI *Individual Household Electric Power Consumption* (ID 235) — https://archive.ics.uci.edu/dataset/235
  (file mentah ±127 MB tidak diunggah; notebook mencarinya di Google Drive atau mengunduhnya otomatis dari UCI).

## Anggota
| NIM | Nama |
|---|---|
| 04231083 | Syahrizal Setiawan Ernaldi |
| 04231032 | Ferdi Pratama |
| 04241070 | Muhammad Umar Alfaradays |
| 04231061 | Muhammad Rizky Dimas Pratama |

## Struktur
```
TUBES_KB_Kelompok6_v2.ipynb   # notebook utama (EDA, GA, PSO, 4 model x 3 seed, FIS, validasi) - dijalankan di Colab GPU T4
app.py                        # dashboard Streamlit (8 halaman)
pages_content/                # isi 8 halaman
src/artifacts.py              # pembaca artefak hasil notebook (semua angka dashboard dari sini)
src/inference.py              # pipeline inference Model D (sama dengan SEL 11.1 notebook)
src/fuzzy_system.py           # FIS Mamdani (sama dengan SEL 8.1 notebook)
models/                       # artefak notebook: *.keras, scaler_*.pkl, *.json, pred_*.npy, *.png
data/                         # household_hourly_clean.csv, dataset_summary.json, sample_input_*h.csv
```

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py          # cadangan demo lokal
```
Reproduksi eksperimen: buka `TUBES_KB_Kelompok6_v2.ipynb` di Colab (GPU T4) → Run all (±1,5 jam).
Seed: 42 (utama), 7, 2026. Split kronologis 70/15/15; scaler, GA, dan PSO hanya memakai train/validation.

## Hasil (test set 5.185 jam, rata-rata ± std 3 seed)
| Model | Fitur | Window | MAE (kW) | RMSE (kW) | R² |
|---|---|---|---|---|---|
| Persistence (naif) | – | – | 0,3729 | 0,5759 | 0,362 |
| A Baseline LSTM | 18 | 24 h | 0,3174 ± 0,0060 | 0,4605 ± 0,0020 | 0,592 |
| B GA + LSTM | 13 | 24 h | 0,3207 ± 0,0124 | 0,4627 ± 0,0055 | 0,588 |
| C PSO + LSTM | 18 | 24 h | 0,3196 ± 0,0070 | 0,4643 ± 0,0005 | 0,585 |
| D GA + PSO + LSTM | 13 | 21 h | 0,3213 ± 0,0054 | 0,4649 ± 0,0027 | 0,584 |

Fuzzy (Model D → status): sesuai persis 36,8%, selisih ≤ 1 tingkat 76,8% terhadap status dari beban aktual.

## Keamanan
Repo tidak berisi password, token API, atau `secrets.toml`.
