# free signals: https://194-242-56-10.sslip.io/m/gh
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

from src.features_vol import buat_fitur, tambah_target, FITUR


# ============================================
# 1. DATA
# ============================================

raw = pd.read_csv(
    "data/processed/jisdor_clean.csv",
    parse_dates=["Tanggal"]
)

df = tambah_target(buat_fitur(raw))

data = df.dropna(subset=FITUR + ["target"]).copy()
data["target"] = data["target"].astype(int)
data = data.reset_index(drop=True)

y = data["target"]

print("Jumlah data:", len(data))


# ============================================
# 2. MODEL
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


# ============================================
# 3. STABILITAS PER FOLD
# ============================================

tscv = TimeSeriesSplit(n_splits=10)

baris = []

for fold, (tr, te) in enumerate(tscv.split(data), start=1):
    r = {
        "Fold": fold,
        "Periode Test": (
            f"{data['Tanggal'].iloc[te[0]].date()} s/d "
            f"{data['Tanggal'].iloc[te[-1]].date()}"
        )
    }

    for nama, pembuat in [
        ("LR", buat_lr), ("RF", buat_rf)
    ]:
        m = pembuat()
        m.fit(data.loc[tr, FITUR], y.iloc[tr])
        proba = m.predict_proba(data.loc[te, FITUR])[:, 1]
        r[f"AUC {nama}"] = roc_auc_score(y.iloc[te], proba)

    baris.append(r)

tabel = pd.DataFrame(baris)

print("\n===== AUC PER FOLD =====")
print(tabel.round(4).to_string(index=False))

print("\n===== RINGKASAN AUC =====")
for kol in ["AUC LR", "AUC RF"]:
    print(
        f"{kol}: mean {tabel[kol].mean():.4f} | "
        f"min {tabel[kol].min():.4f} | "
        f"fold > 0.50: {(tabel[kol] > 0.5).sum()}/10"
    )

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

tabel.to_csv("reports/auc_per_fold.csv", index=False)

x = np.arange(len(tabel))
plt.figure(figsize=(10, 5))
plt.bar(x - 0.2, tabel["AUC LR"], width=0.4, label="LR")
plt.bar(x + 0.2, tabel["AUC RF"], width=0.4, label="RF")
plt.axhline(0.5, linestyle="--", color="gray")
plt.xticks(x, tabel["Fold"])
plt.ylim(0.4, 0.8)
plt.title("AUC Prediksi Volatilitas per Fold")
plt.xlabel("Fold")
plt.ylabel("AUC")
plt.legend()
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig("reports/auc_per_fold.png", dpi=150)
plt.show()


# ============================================
# 4. MODEL FINAL (LOGISTIC REGRESSION)
# ============================================

final_model = buat_lr()
final_model.fit(data[FITUR], y)

paket = {
    "model": final_model,
    "fitur": FITUR,
    "dilatih_sampai": str(data["Tanggal"].iloc[-1].date()),
    "auc_cv_mean": float(tabel["AUC LR"].mean()),
}

joblib.dump(paket, "models/volatility_model.joblib")
print("\nModel tersimpan: models/volatility_model.joblib")


# ============================================
# 5. PREDIKSI PUBLIKASI BERIKUTNYA
# ============================================

terakhir = df.dropna(subset=FITUR).iloc[[-1]]

p_besar = final_model.predict_proba(terakhir[FITUR])[0, 1]

print("\n===== PREDIKSI TERBARU =====")
print("Data terakhir:", terakhir["Tanggal"].iloc[0].date())
print(f"Peluang pergerakan besar berikutnya: {p_besar:.1%}")