import pandas as pd
import numpy as np
from ema import ema

df = pd.read_csv("data/processed/cleaned_data.csv")

prices = df["close"]


def rsi(prices, period=14):

    delta = prices.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    return 100 - (100 / (1 + rs))


def macd(prices):

    ema12 = pd.Series(
        ema(prices, 12)
    )

    ema26 = pd.Series(
        ema(prices, 26)
    )

    macd_line = ema12 - ema26

    signal_line = pd.Series(
        ema(macd_line.dropna(), 9),
        index=macd_line.dropna().index
    )

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


rsi_values = rsi(prices)
macd_line, signal_line, histogram = macd(prices)

momentum_df = pd.DataFrame({
    "timestamp": df['timestamp'],
    "RSI": rsi_values,
    "MACD": macd_line,
    "MACD_Signal": signal_line,
    "MACD_Histogram": histogram
})

momentum_df.to_csv("data/analysis/momentum.csv", index=False)

