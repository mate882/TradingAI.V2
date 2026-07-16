import pandas as pd


df = pd.read_csv(
    "data/processed/cleaned_data.csv"
)


timestamp = pd.to_datetime(df["timestamp"])


time_features = pd.DataFrame({
    "timestamp": df["timestamp"],
    "hour": timestamp.dt.hour,
    "day_of_week": timestamp.dt.dayofweek,
    "weekend": (
        timestamp.dt.dayofweek >= 5
    ).astype(int)

})


time_features.to_csv(
    "data/analysis/time.csv",
    index=False
)

