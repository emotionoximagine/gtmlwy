# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import pandas as pd
import matplotlib.pyplot as plt

# 1. Membaca dataset yang sudah dibersihkan
df = pd.read_csv(
    "data/processed/jisdor_clean.csv",
    parse_dates=["Tanggal"]
)

# 2. Mengurutkan data berdasarkan tanggal
df = df.sort_values("Tanggal")

# 3. Melihat ringkasan statistik kurs
print("===== STATISTIK KURS =====")
print(df["Kurs"].describe())

# 4. Menghitung perubahan kurs dari observasi sebelumnya
df["Perubahan_Kurs"] = df["Kurs"].diff()

# 5. Menghitung perubahan kurs dalam persen
df["Perubahan_Persen"] = df["Kurs"].pct_change() * 100

print("\n===== 10 DATA TERAKHIR =====")
print(
    df[
        ["Tanggal", "Kurs", "Perubahan_Kurs", "Perubahan_Persen"]
    ].tail(10)
)

# 6. Visualisasi pergerakan kurs dari tahun ke tahun
plt.figure(figsize=(14, 6))

plt.plot(
    df["Tanggal"],
    df["Kurs"]
)

plt.title("Pergerakan Kurs USD/IDR JISDOR (2013-2026)")
plt.xlabel("Tanggal")
plt.ylabel("Kurs (Rupiah)")
plt.grid(True)

plt.tight_layout()
plt.show()

# 7. Visualisasi distribusi perubahan kurs
plt.figure(figsize=(10, 5))

plt.hist(
    df["Perubahan_Persen"].dropna(),
    bins=50
)

plt.title("Distribusi Perubahan Kurs USD/IDR")
plt.xlabel("Perubahan Kurs (%)")
plt.ylabel("Frekuensi")
plt.grid(True)

plt.tight_layout()
plt.show()
