# free signals: https://194-242-56-10.sslip.io/m/gh
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.features_vol import buat_fitur  # noqa: E402


st.set_page_config(
    page_title="Prediktor Volatilitas USD/IDR",
    layout="centered"
)


# ============================================
# 1. MUAT MODEL DAN DATA
# ============================================

@st.cache_resource
def muat_model():
    return joblib.load(
        ROOT / "models" / "volatility_model.joblib"
    )


@st.cache_data
def muat_data():
    raw = pd.read_csv(
        ROOT / "data" / "processed" / "jisdor_clean.csv",
        parse_dates=["Tanggal"]
    )
    return buat_fitur(raw)


paket = muat_model()
model = paket["model"]
fitur = paket["fitur"]

df = muat_data()
siap = df.dropna(subset=fitur)
terakhir = siap.iloc[[-1]]

p_besar = float(model.predict_proba(terakhir[fitur])[0, 1])


# ============================================
# 2. PREDIKSI TERBARU
# ============================================

st.title("Prediktor Volatilitas USD/IDR")
st.caption("Data JISDOR Bank Indonesia. Model: Logistic Regression.")

c1, c2, c3 = st.columns(3)
c1.metric("Data terakhir", str(terakhir["Tanggal"].iloc[0].date()))
c2.metric("Kurs JISDOR", f"Rp {terakhir['Kurs'].iloc[0]:,.0f}")
c3.metric("Peluang gerakan besar", f"{p_besar:.1%}")

if p_besar >= 0.5:
    st.warning(
        "Publikasi berikutnya cenderung bergerak BESAR."
    )
else:
    st.success(
        "Publikasi berikutnya cenderung bergerak KECIL (tenang)."
    )

st.caption(
    "Besar = pergerakan harian lebih besar dari median "
    "250 publikasi terakhir. Peluang rata-rata historis "
    "sekitar 48%."
)


# ============================================
# 3. GRAFIK
# ============================================

def gambar_garis(seri, label_y):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(seri.index, seri.values)
    ax.set_ylabel(label_y)
    ax.grid(True)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


st.subheader("Kurs 250 publikasi terakhir")
fig1 = gambar_garis(
    siap.tail(250).set_index("Tanggal")["Kurs"],
    "Rupiah per USD"
)
st.pyplot(fig1)
plt.close(fig1)

st.subheader("Rata-rata pergerakan harian 20 hari terakhir (%)")
fig2 = gambar_garis(
    siap.tail(500).set_index("Tanggal")["abs_ma20"],
    "Persen"
)
st.pyplot(fig2)
plt.close(fig2)
# ============================================
# 4. SEBERAPA BISA DIPERCAYA
# ============================================

st.subheader("Seberapa bisa dipercaya?")

auc = pd.read_csv(ROOT / "reports" / "auc_per_fold.csv")

n_baik = int((auc["AUC LR"] > 0.5).sum())
terburuk = auc.loc[auc["AUC LR"].idxmin()]

st.write(
    f"AUC rata-rata **{auc['AUC LR'].mean():.2f}** "
    f"(0.50 = tebakan acak). "
    f"{n_baik} dari {len(auc)} periode uji di atas 0.50."
)
st.write(
    f"Periode terburuk: {terburuk['Periode Test']} "
    f"(AUC {terburuk['AUC LR']:.2f}). "
    "Model tidak selalu bekerja di semua kondisi pasar."
)

st.dataframe(auc.round(4), hide_index=True)
st.image(
    str(ROOT / "reports" / "auc_per_fold.png"),
    use_container_width=True
)

st.info(
    "Arah naik/turun kurs harian tidak bisa diprediksi: "
    "uji signifikansi model arah menghasilkan p-value > 0.05. "
    "Aplikasi ini hanya memperkirakan besar kecilnya pergerakan. "
    "Bukan saran investasi."
)