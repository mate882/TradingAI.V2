import pandas as pd


df = pd.read_csv(
    "data/processed/training_dataset.csv"
)


prediction_hours = 6


df["future_close"] = (
    df["close"]
    .shift(-prediction_hours)
)


df["future_return"] = (
    df["future_close"]
    /
    df["close"]
    - 1
)


# only significant moves

threshold = df["atr_percent"] * 1.0


df = df[
    abs(df["future_return"]) > threshold
]


# direction

df["target"] = (
    df["future_return"] > 0
).astype(int)


df.dropna(inplace=True)


df = df.drop(
    columns=[
        "future_close",
        "future_return"
    ]
)


df.to_csv(
    "data/processed/direction_dataset.csv",
    index=False
)


print(df["target"].value_counts())