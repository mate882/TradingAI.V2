import pandas as pd
import numpy as np

df = pd.read_csv(
    'data/processed/cleaned_data.csv'
)

def avg_volume(df, window=20):
    return df['volume'].rolling(window).mean()

def calculate_obv(df):

    direction = np.sign(
        df['close'].diff()
    )

    obv = (
        direction * df['volume']
    ).fillna(0).cumsum()

    return obv

avg_vol = avg_volume(df)
current_vol = df['volume']
relative_vol = current_vol / avg_vol.replace(0, np.nan)
volume_spike = relative_vol >= 1.5

obv = calculate_obv(df)

obv_change = obv.diff()

obv_ma20 = obv.rolling(20).mean()

volumes = pd.DataFrame({
    "timestamp": df["timestamp"],
    "current_volume": current_vol,
    "average_volume": avg_vol,
    "relative_volume": relative_vol,
    "volume_spike": volume_spike,
    "obv": obv,
    "obv_change": obv_change,
    "obv_ma20": obv_ma20
})

volumes.to_csv(
    'data/analysis/volume.csv',
    index=False
)

