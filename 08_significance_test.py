# free signals: https://194-242-56-10.sslip.io/m/gh
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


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
# 3. FITUR LAMA
# ============================================

df["change_1d"] = df["Kurs"].diff(1)
df["change_3d"] = df["Kurs"].diff(3)
df["change_5d"] = df["Kurs"].diff(5)
df["return_1d_pct"] = df["Kurs"].pct_change() * 100
df["moving_avg_5"] = df["Kurs"].rolling(5).mean()
df["volatility_5"] = df["return_1d_pct"].rolling(5).std()
df["day_of_week"] = df["Tanggal"].dt.day_of_week

fitur_lama = [
    "Kurs", "change_1d", "change_3d", "change_5d",
    "return_1d_pct", "moving_avg_5",
    "volatility_5", "day_of_week"
]


# ============================================
# 4. FITUR BARU (RELATIF)
# ============================================

df["ret_lag1"] = df["return_1d_pct"].shift(1)
df["ret_lag2"] = df["return_1d_pct"].shift(2)
df["ret_lag3"] = df["return_1d_pct"].shift(3)
df["ret_lag4"] = df["return_1d_pct"].shift(4)

df["ret_5d_pct"] = df["Kurs"].pct_change(5) * 100
df["ret_10d_pct"] = df["Kurs"].pct_change(10) * 100
df["ret_20d_pct"] = df["Kurs"].pct_change(20) * 100

df["ma_ratio_5"] = df["Kurs"] / df["Kurs"].rolling(5).mean() - 1
df["ma_ratio_20"] = df["Kurs"] / df["Kurs"].rolling(20).mean() - 1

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
# 7. WALK-FORWARD + PERMUTATION TEST
# ============================================

N_PERMUTASI = 2000
rng = np.random.default_rng(42)
tscv = TimeSeriesSplit(n_splits=10)

hasil = []

for nama, (fitur, pembuat) in eksperimen.items():

    y_true_all = []
    y_pred_all = []
    auc_per_fold = []

    for tr, te in tscv.split(data):
        model = pembuat()
        model.fit(data.loc[tr, fitur], y.iloc[tr])

        pred = model.predict(data.loc[te, fitur])
        proba = model.predict_proba(data.loc[te, fitur])[:, 1]

        y_true_all.append(y.iloc[te].values)
        y_pred_all.append(pred)
        auc_per_fold.append(
            roc_auc_score(y.iloc[te], proba)
        )

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)

    observed = balanced_accuracy_score(
        y_true_all, y_pred_all
    )

    # Acak jawaban asli. Kalau model tidak punya sinyal,
    # skor asli akan mirip skor hasil acakan.
    skor_acak = np.array([
        balanced_accuracy_score(
            rng.permutation(y_true_all), y_pred_all
        )
        for _ in range(N_PERMUTASI)
    ])

    p_value = (
        (skor_acak >= observed).sum() + 1
    ) / (N_PERMUTASI + 1)

    hasil.append({
        "Model": nama,
        "Balanced Acc": observed,
        "AUC rata-rata": np.mean(auc_per_fold),
        "p-value": p_value
    })


# ============================================
# 8. TABEL HASIL
# ============================================

tabel = pd.DataFrame(hasil)

print("\n===== UJI SIGNIFIKANSI (10 FOLD DIGABUNG) =====")
print(tabel.round(4).to_string(index=False))

os.makedirs("reports", exist_ok=True)
tabel.to_csv(
    "reports/uji_signifikansi.csv",
    index=False
)