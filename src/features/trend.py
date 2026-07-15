import pandas as pd
import numpy as np

df = pd.read_csv('data/processed/BTC_3years_hourly_cleaned.csv')

prices = df['close']

def ema(prices, window):

    k = 2 / (window + 1)
    
    if len(prices) < window:
        return []
    
    current_ema = prices[:window].mean()
    ema_values = [np.nan] * (window - 1)
    ema_values.append(current_ema)

    for price in prices[window:]:
        current_ema = (price * k) + (current_ema * (1 - k))
        ema_values.append(current_ema)

    return ema_values
EMA20 = ema(prices, 20)
EMA50 = ema(prices, 50)
EMA100 = ema(prices, 100)
EMA200 = ema(prices, 200)

def trend(ema50, ema200, df):
    trends = []

    for i in range(len(df)):
        close = df["close"].iloc[i]

        if pd.isna(ema50[i]) or pd.isna(ema200[i]):
            trends.append(np.nan)
        elif close > ema50[i] and close > ema200[i] and ema50[i] > ema200[i]:
            trends.append(1)
        elif close < ema50[i] and close < ema200[i] and ema50[i] < ema200[i]:
            trends.append(-1)
        else:
            trends.append(0)    

    return trends

trend_values = trend(EMA50, EMA200, df)

ema_df = pd.DataFrame({
    'EMA_20': EMA20,
    'EMA_50': EMA50,
    'EMA_100': EMA100,
    'EMA_200': EMA200,
    'Trend': trend_values
})

ema_df.to_csv('data/analysis/ema.csv', index=False)