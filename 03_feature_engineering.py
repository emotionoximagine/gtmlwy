
import pandas as pd
import numpy as np

# ==========================================
# 1. MEMBACA DATASET
# ==========================================

df = pd.read_csv(
    "data/processed/jisdor_clean.csv",
    parse_dates=["Tanggal"]
)

df = df.sort_values("Tanggal").reset_index(drop=True)


# ==========================================
# 2. MEMBUAT TARGET VARIABLE
# ==========================================

# Mengambil kurs pada publikasi berikutnya.
df["kurs_berikutnya"] = df["Kurs"].shift(-1)

# Target:
# 1 = USD/IDR naik (Rupiah melemah)
# 0 = USD/IDR turun (Rupiah menguat)
# NaN = tidak berubah atau tidak ada data berikutnya.

df["target"] = np.where(
    df["kurs_berikutnya"] > df["Kurs"],
    1,
    np.where(
        df["kurs_berikutnya"] < df["Kurs"],
        0,
        np.nan
    )
)


# ==========================================
# 3. MEMBUAT FEATURES
# ==========================================

# Perubahan kurs dari publikasi sebelumnya.
df["change_1d"] = df["Kurs"].diff(1)

# Perubahan kurs dibanding 3 publikasi sebelumnya.
df["change_3d"] = df["Kurs"].diff(3)

# Perubahan kurs dibanding 5 publikasi sebelumnya.
df["change_5d"] = df["Kurs"].diff(5)

# Perubahan kurs dalam persentase.
df["return_1d_pct"] = df["Kurs"].pct_change() * 100

# Rata-rata kurs selama 5 publikasi terakhir.
df["moving_avg_5"] = df["Kurs"].rolling(window=5).mean()

# Volatilitas perubahan persentase selama 5 publikasi.
df["volatility_5"] = (
    df["return_1d_pct"].rolling(window=5).std()
)

# Hari dalam minggu: Senin=0 sampai Minggu=6.
df["day_of_week"] = df["Tanggal"].dt.dayofweek


# ==========================================
# 4. MEMILIH FEATURES UNTUK MODEL
# ==========================================

features = [
    "Kurs",
    "change_1d",
    "change_3d",
    "change_5d",
    "return_1d_pct",
    "moving_avg_5",
    "volatility_5",
    "day_of_week"
]

# Menghapus baris yang belum memiliki fitur lengkap
# atau belum memiliki target.
model_df = df.dropna(
    subset=features + ["target"]
).copy()

# Mengubah target menjadi bilangan bulat.
model_df["target"] = model_df["target"].astype(int)

# Menghapus kolom kurs masa depan.
# Kolom ini hanya digunakan untuk membuat target,
# bukan sebagai input model.
model_df = model_df.drop(columns=["kurs_berikutnya"])


# ==========================================
# 5. MEMERIKSA HASIL
# ==========================================

print("===== INFORMASI DATA MODEL =====")
print("Jumlah baris:", len(model_df))
print("Jumlah kolom:", len(model_df.columns))

print("\n===== DISTRIBUSI TARGET =====")

counts = model_df["target"].value_counts().reindex(
    [0, 1], fill_value=0
)

total = len(model_df)

print(
    f"0 - Rupiah menguat: {counts[0]} "
    f"({counts[0] / total:.2%})"
)

print(
    f"1 - Rupiah melemah: {counts[1]} "
    f"({counts[1] / total:.2%})"
)

unchanged = (
    df["kurs_berikutnya"] == df["Kurs"]
).sum()

print("\nJumlah perubahan kurs tetap:", unchanged)

print("\n===== CONTOH DATA MODEL =====")
print(model_df[
    ["Tanggal", "Kurs", "change_1d", "change_3d",
     "change_5d", "target"]
].tail(10))


# ==========================================
# 6. MENYIMPAN DATA MODEL
# ==========================================

model_df.to_csv(
    "data/processed/jisdor_modeling.csv",
    index=False
)

print("\nDataset modeling berhasil disimpan!")
