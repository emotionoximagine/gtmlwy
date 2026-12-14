
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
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
# 4. MEMBUAT MODEL LOGISTIC REGRESSION
# ============================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])


# ============================================
# 5. MELATIH MODEL
# ============================================

model.fit(X_train, y_train)


# ============================================
# 6. MEMBUAT PREDIKSI
# ============================================

y_pred = model.predict(X_test)


# ============================================
# 7. EVALUASI MODEL
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== HASIL LOGISTIC REGRESSION =====")
print(f"Accuracy: {accuracy:.4f}")

print("\n===== CLASSIFICATION REPORT =====")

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

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print(cm)


# ============================================
# 8. MEMBANDINGKAN DENGAN BASELINE
# ============================================

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

print("\n===== PERBANDINGAN MODEL =====")

print(
    f"Baseline Accuracy: "
    f"{baseline_accuracy:.4f}"
)

print(
    f"Logistic Regression Accuracy: "
    f"{accuracy:.4f}"
)
