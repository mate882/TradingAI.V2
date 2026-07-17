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
    df["future_close"] - df["close"]
) / df["close"]

df.dropna(
    inplace=True
)

threshold = df["atr_percent"] * 1.0

df["target"] = 0

df.loc[
    abs(df["future_return"]) > threshold,
    "target"
] = 1

df = df.drop(
    columns=[
        "future_close",
        "future_return"
    ]
)

df.to_csv(
    "data/processed/opportunity_dataset.csv",
    index=False
)


print(df["target"].value_counts())
print(
    df["target"]
    .value_counts(normalize=True)
)