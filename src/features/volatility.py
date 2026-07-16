import pandas as pd
import numpy as np

df = pd.read_csv('data/processed/cleaned_data.csv')

def calculate_atr(df, window=14):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift(1)).abs()
    low_close = (df['low'] - df['close'].shift(1)).abs()

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.ewm(
        alpha=1/window,
        adjust=False,
        min_periods=window
    ).mean()
    
    atr_percent = atr / df['close']
    
    return atr, atr_percent


def calculate_bollinger_bands(df, window=20, num_std=2):
    middle_band = df['close'].rolling(window=window).mean()
    std_dev = df['close'].rolling(window=window).std()

    upper_band = middle_band + (std_dev * num_std)
    lower_band = middle_band - (std_dev * num_std)
    
    bb_width = (upper_band - lower_band) / middle_band
    bb_position = (df['close'] - lower_band) / (upper_band - lower_band)

    return middle_band, upper_band, lower_band, bb_width, bb_position


def calculate_volatility(df, window=14):
    returns = np.log(df["close"] / df["close"].shift(1))
    volatility = returns.rolling(window).std()
    return volatility

atr, atr_percent = calculate_atr(df)
middle_band, upper_band, lower_band, bb_width, bb_position = calculate_bollinger_bands(df)
volatility_14 = calculate_volatility(df)
volatility_50 = calculate_volatility(df, window=50)
volatility_200 = calculate_volatility(df, window=200)

indicators = pd.DataFrame({
    "timestamp": df['timestamp'],
    'atr': atr,
    'atr_percent': atr_percent,
    'bb_middle': middle_band,
    'bb_upper': upper_band,
    'bb_width': bb_width,
    'bb_lower': lower_band,
    'bb_position': bb_position,
    'volatility_14': volatility_14,
    'volatility_50': volatility_50,
    'volatility_200': volatility_200
})

indicators.to_csv('data/analysis/volatility_indicators.csv', index=False)
