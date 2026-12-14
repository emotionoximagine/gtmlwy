# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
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
# 2. TARGET: BESOK BERGERAK BESAR (1) ATAU KECIL (0)
# ============================================

df["return_1d_pct"] = df["Kurs"].pct_change() * 100
df["abs_ret"] = df["return_1d_pct"].abs()

# Besarnya pergerakan besok
df["abs_ret_next"] = df["abs_ret"].shift(-1)

# Ambang: median pergerakan 250 publikasi terakhir.
# Hanya memakai data sampai hari ini.
df["threshold"] = df["abs_ret"].rolling(250).median()

valid = df["abs_ret_next"].notna() & df["threshold"].notna()

df["target"] = np.where(
    valid,
    (df["abs_ret_next"] > df["threshold"]).astype(float),
    np.nan
)


# ============================================
# 3. FITUR
# ============================================

for i in range(1, 5):
    df[f"abs_lag{i}"] = df["abs_ret"].shift(i)

df["abs_ma5"] = df["abs_ret"].rolling(5).mean()
df["abs_ma20"] = df["abs_ret"].rolling(20).mean()

df["volatility_5"] = df["return_1d_pct"].rolling(5).std()
df["volatility_20"] = df["return_1d_pct"].rolling(20).std()
df["vol_ratio"] = df["volatility_5"] / df["volatility_20"]

# Level volatilitas dibanding kondisi normal setahun terakhir
df["abs_ma5_rel"] = df["abs_ma5"] / df["threshold"]
df["abs_ma20_rel"] = df["abs_ma20"] / df["threshold"]

# Hari dalam minggu (one-hot)
dow = pd.get_dummies(
    df["Tanggal"].dt.day_of_week,
    prefix="dow",
    dtype=float
)
df = pd.concat([df, dow], axis=1)

fitur = [
    "abs_ret", "abs_lag1", "abs_lag2", "abs_lag3", "abs_lag4",
    "abs_ma5", "abs_ma20",
    "volatility_5", "volatility_20", "vol_ratio",
    "abs_ma5_rel", "abs_ma20_rel"
] + list(dow.columns)


# ============================================
# 4. MEMBERSIHKAN DATA
# ============================================

df = df.replace([np.inf, -np.inf], np.nan)

data = df.dropna(subset=fitur + ["target"]).copy()
data["target"] = data["target"].astype(int)
data = data.reset_index(drop=True)

y = data["target"]

print("Jumlah data:", len(data))
print(
    "Periode:",
    data["Tanggal"].iloc[0].date(),
    "sampai",
    data["Tanggal"].iloc[-1].date()
)

print("\n===== DISTRIBUSI TARGET =====")
dist = y.value_counts(normalize=True).sort_index()
print(f"0 - Pergerakan kecil: {dist[0]:.2%}")
print(f"1 - Pergerakan besar: {dist[1]:.2%}")


# ============================================
# 5. DAFTAR MODEL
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


model_dict = {
    "Baseline": lambda: DummyClassifier(
        strategy="most_frequent"
    ),
    "Logistic Regression": buat_lr,
    "Random Forest": buat_rf,
}


# ============================================
# 6. WALK-FORWARD + PERMUTATION TEST
# ============================================

N_PERMUTASI = 2000
rng = np.random.default_rng(42)
tscv = TimeSeriesSplit(n_splits=10)

hasil = []

for nama, pembuat in model_dict.items():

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
        "AUC min fold": np.min(auc_per_fold),
        "p-value": p_value
    })

tabel = pd.DataFrame(hasil)

print("\n===== HASIL (10 FOLD DIGABUNG) =====")
print(tabel.round(4).to_string(index=False))


# ============================================
# 7. FITUR PALING PENTING (RANDOM FOREST)
# ============================================

rf = buat_rf()
rf.fit(data[fitur], y)

penting = pd.Series(
    rf.feature_importances_,
    index=fitur
).sort_values(ascending=False)

print("\n===== 5 FITUR PALING PENTING =====")
print(penting.head(5).round(4))


# ============================================
# 8. SIMPAN
# ============================================

os.makedirs("reports", exist_ok=True)

tabel.to_csv(
    "reports/hasil_volatilitas.csv",
    index=False
)