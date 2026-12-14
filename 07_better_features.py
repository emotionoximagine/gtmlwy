import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import balanced_accuracy_score


# ============================================
# 1. MEMBACA DATASET BERSIH
# ============================================

df = pd.read_csv(
    "data/processed/jisdor_clean.csv",
    parse_dates=["Tanggal"]
)

df = df.sort_values("Tanggal").reset_index(drop=True)


# ============================================
# 2. TARGET
# ============================================

df["kurs_berikutnya"] = df["Kurs"].shift(-1)

df["target"] = np.where(
    df["kurs_berikutnya"] > df["Kurs"],
    1,
    np.where(
        df["kurs_berikutnya"] < df["Kurs"],
        0,
        np.nan
    )
)


# ============================================
# 3. FITUR LAMA (UNTUK PEMBANDING)
# ============================================

df["change_1d"] = df["Kurs"].diff(1)
df["change_3d"] = df["Kurs"].diff(3)
df["change_5d"] = df["Kurs"].diff(5)
df["return_1d_pct"] = df["Kurs"].pct_change() * 100
df["moving_avg_5"] = df["Kurs"].rolling(5).mean()
df["volatility_5"] = df["return_1d_pct"].rolling(5).std()
df["day_of_week"] = df["Tanggal"].dt.dayofweek

fitur_lama = [
    "Kurs", "change_1d", "change_3d", "change_5d",
    "return_1d_pct", "moving_avg_5",
    "volatility_5", "day_of_week"
]


# ============================================
# 4. FITUR BARU (RELATIF / STASIONER)
# ============================================

# Return beberapa hari terakhir
df["ret_lag1"] = df["return_1d_pct"].shift(1)
df["ret_lag2"] = df["return_1d_pct"].shift(2)
df["ret_lag3"] = df["return_1d_pct"].shift(3)
df["ret_lag4"] = df["return_1d_pct"].shift(4)

# Return kumulatif
df["ret_5d_pct"] = df["Kurs"].pct_change(5) * 100
df["ret_10d_pct"] = df["Kurs"].pct_change(10) * 100
df["ret_20d_pct"] = df["Kurs"].pct_change(20) * 100

# Jarak kurs ke rata-rata (rasio, bukan level)
df["ma_ratio_5"] = df["Kurs"] / df["Kurs"].rolling(5).mean() - 1
df["ma_ratio_20"] = df["Kurs"] / df["Kurs"].rolling(20).mean() - 1

# Volatilitas
df["volatility_20"] = df["return_1d_pct"].rolling(20).std()

fitur_baru = [
    "return_1d_pct", "ret_lag1", "ret_lag2",
    "ret_lag3", "ret_lag4",
    "ret_5d_pct", "ret_10d_pct", "ret_20d_pct",
    "ma_ratio_5", "ma_ratio_20",
    "volatility_5", "volatility_20",
    "day_of_week"
]


# ============================================
# 5. MEMBERSIHKAN DATA
# ============================================

semua_fitur = list(set(fitur_lama + fitur_baru))

data = df.dropna(subset=semua_fitur + ["target"]).copy()
data["target"] = data["target"].astype(int)
data = data.reset_index(drop=True)

y = data["target"]

print("Jumlah data:", len(data))


# ============================================
# 6. DAFTAR EKSPERIMEN
# ============================================

def buat_lr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])


def buat_rf():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    )


eksperimen = {
    "Baseline": (
        fitur_lama,
        lambda: DummyClassifier(strategy="most_frequent")
    ),
    "LR fitur lama": (fitur_lama, buat_lr),
    "LR fitur baru": (fitur_baru, buat_lr),
    "RF fitur baru": (fitur_baru, buat_rf),
}


# ============================================
# 7. WALK-FORWARD VALIDATION
# ============================================

tscv = TimeSeriesSplit(n_splits=10)

hasil = []

for fold, (tr, te) in enumerate(tscv.split(data), start=1):

    baris = {"Fold": fold}

    for nama, (fitur, pembuat) in eksperimen.items():
        model = pembuat()
        model.fit(data.loc[tr, fitur], y.iloc[tr])
        pred = model.predict(data.loc[te, fitur])
        baris[nama] = balanced_accuracy_score(
            y.iloc[te], pred
        )

    hasil.append(baris)

tabel = pd.DataFrame(hasil)
nama_model = list(eksperimen.keys())

print("\n===== BALANCED ACCURACY PER FOLD =====")
print(tabel.round(4).to_string(index=False))

print("\n===== RINGKASAN =====")
ringkasan = tabel[nama_model].agg(["mean", "std"]).T
ringkasan["fold > 0.50"] = (
    tabel[nama_model] > 0.5
).sum()
print(ringkasan.round(4))


# ============================================
# 8. GRAFIK DAN SIMPAN
# ============================================

os.makedirs("reports", exist_ok=True)

plt.figure(figsize=(10, 5))

for nama in nama_model:
    plt.plot(
        tabel["Fold"], tabel[nama],
        marker="o", label=nama
    )

plt.axhline(0.5, linestyle="--", color="gray")
plt.title("Walk-Forward: Fitur Lama vs Baru")
plt.xlabel("Fold")
plt.ylabel("Balanced Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/walk_forward_fitur_baru.png", dpi=150)
plt.show()

tabel.to_csv(
    "reports/walk_forward_fitur_baru.csv",
    index=False
)