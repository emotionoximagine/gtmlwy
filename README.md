> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Rupiah Movement Predictor
**Live demo:** https://rupiah-movement-predictor-4nl5hpiggpd3wm6uxjnup5.streamlit.app/

Eksperimen Machine Learning pada data kurs JISDOR Bank Indonesia (USD/IDR, 2013-2026).
Pertanyaan: apakah **arah** dan **volatilitas** Rupiah bisa diprediksi dari data historis?

[![Demo](reports/app_screenshot.png)](https://rupiah-movement-predictor-4nl5hpiggpd3wm6uxjnup5.streamlit.app/)

## Temuan utama

1. **Arah harian tidak bisa diprediksi.** Tidak ada model yang bisa dibedakan dari tebakan acak (semua p-value > 0.05).
2. **Volatilitas bisa diprediksi.** Logistic Regression memprediksi apakah pergerakan berikutnya besar atau kecil dengan AUC sekitar 0.62 (0.50 = acak), signifikan secara statistik dan positif di 9 dari 10 periode uji.

## Hasil

### Target arah (naik/turun), 10 fold walk-forward

| Model | Balanced Accuracy | p-value |
|---|---|---|
| Baseline (kelas mayoritas) | 0.5000 | 1.0000 |
| Logistic Regression, fitur lama | 0.5050 | 0.3148 |
| Logistic Regression, fitur relatif | 0.5037 | 0.2234 |
| Random Forest, fitur relatif | 0.5035 | 0.1414 |

### Target volatilitas (gerakan besar/kecil), 10 fold walk-forward

| Model | Balanced Accuracy | AUC | p-value |
|---|---|---|---|
| Baseline | 0.5000 | 0.5000 | 1.0000 |
| Logistic Regression | 0.5883 | 0.6197 | < 0.001 |
| Random Forest | 0.6018 | sekitar 0.61 | < 0.001 |

Fitur terpenting: rata-rata pergerakan harian 5 dan 20 hari terakhir (volatility clustering: hari tenang cenderung diikuti hari tenang).

## Metodologi

- Pembagian data berdasarkan waktu, bukan acak. Training selalu lebih awal dari testing.
- Validasi walk-forward (`TimeSeriesSplit`, 10 fold).
- Hyperparameter (nilai k pada KNN) dipilih hanya dari data training.
- Pembanding wajib: baseline kelas mayoritas.
- Metrik: balanced accuracy dan ROC-AUC, bukan hanya accuracy.
- Uji signifikansi: permutation test (2000 permutasi).
- Target volatilitas: 1 jika |perubahan kurs berikutnya| lebih besar dari median 250 publikasi terakhir. Ambang hanya memakai data masa lalu.
- Fitur relatif (return, rasio terhadap rata-rata), bukan level kurs.

## Keterbatasan

- Periode 2022-05 sampai 2023-07 gagal (AUC 0.49). Model tidak bekerja di semua kondisi pasar.
- Label volatilitas berautokorelasi, jadi p-value cenderung optimistis.
- Hanya memakai riwayat kurs sendiri. Tidak ada suku bunga, data global, atau berita.
- Data JISDOR adalah satu publikasi per hari kerja, bukan data intraday.
- Bukan saran investasi.
- Demo memakai data statis sampai 2026-12-18. Tidak update otomatis.

## Struktur proyek

```
app/streamlit_app.py       demo web
src/features_vol.py        fitur dan target volatilitas
data/processed/            data bersih
models/                    model final (joblib)
reports/                   grafik dan tabel hasil
01 ... 10_*.py             eksperimen, jalankan berurutan
```

## Menjalankan

```
py -m pip install -r requirements.txt
py -m streamlit run app/streamlit_app.py
```

Data sumber: JISDOR, Bank Indonesia.


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
