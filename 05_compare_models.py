# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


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
# 3. MEMBAGI DATA BERDASARKAN WAKTU
# ============================================

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("===== PEMBAGIAN DATA =====")
print("Jumlah training:", len(X_train))
print("Jumlah testing :", len(X_test))

print(
    "Periode training:",
    df["Tanggal"].iloc[0].date(),
    "sampai",
    df["Tanggal"].iloc[split_index - 1].date()
)

print(
    "Periode testing:",
    df["Tanggal"].iloc[split_index].date(),
    "sampai",
    df["Tanggal"].iloc[-1].date()
)


# ============================================
# 4. FUNGSI MEMBUAT MODEL KNN
# ============================================

def buat_knn(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])


# ============================================
# 5. MEMILIH NILAI K (HANYA DATA TRAINING)
# ============================================

# TimeSeriesSplit menjaga urutan waktu.
# Data testing TIDAK dipakai untuk memilih k.

cv = TimeSeriesSplit(n_splits=5)

kandidat_k = [5, 15, 31, 51, 101]
skor_k = {}

print("\n===== PEMILIHAN K (CV DATA TRAINING) =====")

for k in kandidat_k:
    skor = cross_val_score(
        buat_knn(k),
        X_train,
        y_train,
        cv=cv,
        scoring="balanced_accuracy"
    )
    skor_k[k] = skor.mean()
    print(f"k = {k:<4} balanced accuracy: {skor.mean():.4f}")

best_k = max(skor_k, key=skor_k.get)

print("k terbaik:", best_k)


# ============================================
# 6. MEMBUAT SEMUA MODEL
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
    f"KNN (k={best_k})": buat_knn(best_k)
}


# ============================================
# 7. MELATIH DAN MENGEVALUASI MODEL
# ============================================

os.makedirs("reports", exist_ok=True)

hasil = []

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (nama, model) in zip(axes, models.items()):

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    hasil.append({
        "Model": nama,
        "Accuracy": acc,
        "Balanced Accuracy": bal_acc
    })

    print(f"\n===== CLASSIFICATION REPORT: {nama} =====")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Rupiah Menguat",
                "Rupiah Melemah"
            ],
            zero_division=0
        )
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["Menguat", "Melemah"],
        ax=ax,
        colorbar=False
    )
    ax.set_title(nama)


# ============================================
# 8. MENYIMPAN VISUALISASI
# ============================================

plt.tight_layout()
plt.savefig(
    "reports/confusion_matrix_perbandingan.png",
    dpi=150
)
plt.show()


# ============================================
# 9. TABEL PERBANDINGAN MODEL
# ============================================

print("\n===== PERBANDINGAN MODEL =====")

tabel = pd.DataFrame(hasil).round(4)
print(tabel.to_string(index=False))

tabel.to_csv(
    "reports/perbandingan_model.csv",
    index=False
)