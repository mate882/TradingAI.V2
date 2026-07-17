import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/processed/cleaned_data.csv"
)


# ==========================
# Price momentum
# ==========================

df["close_return_1"] = (
    df["close"].pct_change(1)
)

df["close_return_3"] = (
    df["close"].pct_change(3)
)

df["close_return_6"] = (
    df["close"].pct_change(6)
)


# ==========================
# Previous close values
# ==========================

df["close_lag_1"] = (
    df["close"].shift(1)
)

df["close_lag_3"] = (
    df["close"].shift(3)
)

df["close_lag_6"] = (
    df["close"].shift(6)
)


# ==========================
# Volume momentum
# ==========================

df["volume_change_1"] = (
    df["volume"]
    .pct_change(1)
    .replace([np.inf, -np.inf], np.nan)
)

df["volume_change_6"] = (
    df["volume"]
    .pct_change(6)
    .replace([np.inf, -np.inf], np.nan)
)

# ==========================
# High / low movement
# ==========================

df["high_change_6"] = (
    df["high"].pct_change(6)
)

df["low_change_6"] = (
    df["low"].pct_change(6)
)


# ==========================
# Save
# ==========================

df = df.dropna()


lags = df[
    [
        "timestamp",
        "close_return_1",
        "close_return_3",
        "close_return_6",
        "close_lag_1",
        "close_lag_3",
        "close_lag_6",
        "volume_change_1",
        "volume_change_6",
        "high_change_6",
        "low_change_6"
    ]
]


lags.to_csv(
    "data/analysis/lags.csv",
    index=False
)
