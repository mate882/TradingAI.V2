import pandas as pd
import numpy as np
from ema import ema

df = pd.read_csv("data/processed/cleaned_data.csv")
prices = df["close"]


EMA20 = ema(prices, 20)
EMA50 = ema(prices, 50)
EMA100 = ema(prices, 100)
EMA200 = ema(prices, 200)

def trend(ema50, ema200, close_prices):
    trends = []

    for i in range(len(close_prices)):
        if pd.isna(ema50[i]) or pd.isna(ema200[i]):
            trends.append(np.nan)

        elif (
            close_prices.iloc[i] > ema50[i]
            and close_prices.iloc[i] > ema200[i]
            and ema50[i] > ema200[i]
        ):
            trends.append(1)

        elif (
            close_prices.iloc[i] < ema50[i]
            and close_prices.iloc[i] < ema200[i]
            and ema50[i] < ema200[i]
        ):
            trends.append(-1)

        else:
            trends.append(0)

    return trends


trend_values = trend(EMA50, EMA200, prices)

price_ema20 = prices - EMA20
price_ema50 = prices - EMA50
price_ema100 = prices - EMA100
price_ema200 = prices - EMA200

ema20_ema50 = EMA20 - EMA50
ema50_ema100 = EMA50 - EMA100
ema100_ema200 = EMA100 - EMA200

crossovers = [np.nan]

for i in range(1, len(df)):

    if (
        pd.isna(EMA50[i])
        or pd.isna(EMA200[i])
        or pd.isna(EMA50[i - 1])
        or pd.isna(EMA200[i - 1])
    ):
        crossovers.append(np.nan)

    elif EMA50[i - 1] < EMA200[i - 1] and EMA50[i] > EMA200[i]:
        crossovers.append(1)      

    elif EMA50[i - 1] > EMA200[i - 1] and EMA50[i] < EMA200[i]:
        crossovers.append(-1)     

    else:
        crossovers.append(0)

trend_df = pd.DataFrame({
    "timestamp": df['timestamp'],
    "EMA_20": EMA20,
    "EMA_50": EMA50,
    "EMA_100": EMA100,
    "EMA_200": EMA200,

    "Trend": trend_values,

    "Price_EMA20": price_ema20,
    "Price_EMA50": price_ema50,
    "Price_EMA100": price_ema100,
    "Price_EMA200": price_ema200,

    "EMA20_EMA50_Distance": ema20_ema50,
    "EMA50_EMA100_Distance": ema50_ema100,
    "EMA100_EMA200_Distance": ema100_ema200,

    "EMA50_200_Crossover": crossovers
})

trend_df.to_csv("data/analysis/trend.csv", index=False)

