import pandas as pd

ema = pd.read_csv(
    "data/analysis/trend.csv"
)

momentum = pd.read_csv(
    "data/analysis/momentum.csv"
)

volume = pd.read_csv(
    "data/analysis/volume.csv"
)

volatility = pd.read_csv(
    "data/analysis/volatility_indicators.csv"
)

support_resistance = pd.read_csv(
    "data/analysis/support_resistance_features.csv"
)

time = pd.read_csv(
    "data/analysis/time.csv"
)

dataset = ema.merge(
    momentum,
    on="timestamp",
    how="inner"
)

dataset = dataset.merge(
    volume,
    on="timestamp",
    how="inner"
)

dataset = dataset.merge(
    volatility,
    on="timestamp",
    how="inner"
)

dataset = dataset.merge(
    support_resistance,
    on="timestamp",
    how="inner"
)

dataset = dataset.merge(
    time,
    on="timestamp",
    how="inner"
)

dataset = dataset.dropna()

dataset.to_csv(
    "data/processed/training_dataset.csv",
    index=False
)
