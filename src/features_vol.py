# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd

FITUR = [
    "abs_ret", "abs_lag1", "abs_lag2", "abs_lag3", "abs_lag4",
    "abs_ma5", "abs_ma20",
    "volatility_5", "volatility_20", "vol_ratio",
    "abs_ma5_rel", "abs_ma20_rel"
] + [f"dow_{i}" for i in range(7)]


def buat_fitur(df):
    df = df.sort_values("Tanggal").reset_index(drop=True).copy()

    df["return_1d_pct"] = df["Kurs"].pct_change() * 100
    df["abs_ret"] = df["return_1d_pct"].abs()

    for i in range(1, 5):
        df[f"abs_lag{i}"] = df["abs_ret"].shift(i)

    df["abs_ma5"] = df["abs_ret"].rolling(5).mean()
    df["abs_ma20"] = df["abs_ret"].rolling(20).mean()

    df["volatility_5"] = df["return_1d_pct"].rolling(5).std()
    df["volatility_20"] = df["return_1d_pct"].rolling(20).std()
    df["vol_ratio"] = df["volatility_5"] / df["volatility_20"]

    # Ambang normal: median pergerakan 250 publikasi terakhir
    df["threshold"] = df["abs_ret"].rolling(250).median()
    df["abs_ma5_rel"] = df["abs_ma5"] / df["threshold"]
    df["abs_ma20_rel"] = df["abs_ma20"] / df["threshold"]

    for i in range(7):
        df[f"dow_{i}"] = (
            df["Tanggal"].dt.day_of_week == i
        ).astype(float)

    return df.replace([np.inf, -np.inf], np.nan)


def tambah_target(df):
    df = df.copy()

    df["abs_ret_next"] = df["abs_ret"].shift(-1)

    valid = (
        df["abs_ret_next"].notna()
        & df["threshold"].notna()
    )

    df["target"] = np.where(
        valid,
        (df["abs_ret_next"] > df["threshold"]).astype(float),
        np.nan
    )

    return df