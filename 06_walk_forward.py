import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import balanced_accuracy_score


# ============================================
# 1. MEMBACA DATASET MODELING
# ============================================

df = pd.read_csv(
    "data/processed/jisdor_modeling.csv",
    parse_dates=["Tanggal"]
)

df = df.sort_values("Tanggal").reset_index(drop=True)


# ============================================
# 2. MENENTUKAN FEATURES DAN TARGET
# ============================================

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

X = df[features]
y = df["target"]


# ============================================
# 3. MEMBUAT MODEL
# ============================================

models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),
    "KNN (k=31)": Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=31))
    ])
}


# ============================================
# 4. WALK-FORWARD VALIDATION
# ============================================

# Training selalu lebih awal dari testing.
# Training makin besar di setiap fold.

tscv = TimeSeriesSplit(n_splits=10)

hasil = []

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), start=1
):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    awal = df["Tanggal"].iloc[test_idx[0]].date()
    akhir = df["Tanggal"].iloc[test_idx[-1]].date()

    baris = {
        "Fold": fold,
        "Periode Test": f"{awal} s/d {akhir}"
    }

    for nama, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        baris[nama] = balanced_accuracy_score(y_te, pred)

    hasil.append(baris)


# ============================================
# 5. TABEL HASIL PER FOLD
# ============================================

tabel = pd.DataFrame(hasil)

nama_model = list(models.keys())

print("===== BALANCED ACCURACY PER FOLD =====")
print(tabel.round(4).to_string(index=False))

print("\n===== RINGKASAN =====")
ringkasan = tabel[nama_model].agg(["mean", "std"]).T
ringkasan["fold > 0.50"] = (
    tabel[nama_model] > 0.5
).sum()
print(ringkasan.round(4))


# ============================================
# 6. GRAFIK
# ============================================

os.makedirs("reports", exist_ok=True)

plt.figure(figsize=(10, 5))

for nama in nama_model:
    plt.plot(
        tabel["Fold"],
        tabel[nama],
        marker="o",
        label=nama
    )

plt.axhline(0.5, linestyle="--", color="gray")
plt.title("Walk-Forward Balanced Accuracy per Fold")
plt.xlabel("Fold")
plt.ylabel("Balanced Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(
    "reports/walk_forward.png",
    dpi=150
)
plt.show()

tabel.to_csv(
    "reports/walk_forward.csv",
    index=False
)