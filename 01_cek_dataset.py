# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh

import pandas as pd
from pathlib import Path

# 1. Menentukan lokasi dataset
file_path = Path(r"C:\AI ENGINEER ROADMAP\AI ENGINEER CLASS\rupiah-movement-predictor\data\raw\informasi kurs Jisdor.xlsx\Informasi Kurs Jisdor.xlsx")

# 2. Membaca Excel
# header=4 berarti judul kolom berada pada baris Excel ke-5.
df = pd.read_excel(file_path, header=4)

# 3. Mengambil kolom yang kita butuhkan
df = df[["Tanggal", "Kurs"]].copy()

# 4. Mengubah tanggal menjadi format datetime
df["Tanggal"] = pd.to_datetime(
    df["Tanggal"],
    format="%m/%d/%Y %I:%M:%S %p",
    errors="coerce"
)

# 5. Mengubah format angka Indonesia menjadi angka Python
# Contoh: "18.423,00" menjadi 18423.00
df["Kurs"] = (
    df["Kurs"]
    .astype(str)
    .str.replace(".", "", regex=False)
    .str.replace(",", ".", regex=False)
)

df["Kurs"] = pd.to_numeric(df["Kurs"], errors="coerce")

# 6. Menghapus baris yang tidak memiliki tanggal atau kurs
df = df.dropna(subset=["Tanggal", "Kurs"])

# 7. Mengurutkan data berdasarkan tanggal
df = df.sort_values("Tanggal")

# 8. Memeriksa kualitas dataset
print("===== INFORMASI DATASET =====")
print(df.info())

print("\n===== LIMA DATA PERTAMA =====")
print(df.head())

print("\n===== LIMA DATA TERAKHIR =====")
print(df.tail())

print("\n===== PEMERIKSAAN DATA =====")
print("Jumlah baris:", len(df))
print("Data kosong:\n", df.isnull().sum())
print("Tanggal duplikat:", df["Tanggal"].duplicated().sum())

# 9. Menyimpan dataset yang sudah dibersihkan
output_path = Path("data/processed/jisdor_clean.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nDataset bersih berhasil disimpan!")
print("Lokasi:", output_path)
