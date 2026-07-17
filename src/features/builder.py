import pandas as pd

market = pd.read_csv(
    "data/processed/cleaned_data.csv"
)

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

lags = pd.read_csv(
    "data/analysis/lags.csv"
)

dataset = market

dataset = market.merge(
    ema,
    on="timestamp",
    how="inner"
)

dataset = dataset.merge(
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

dataset = dataset.merge(
    lags,
    on="timestamp",
    how="inner"
)


dataset = dataset.dropna()

dataset.to_csv(
    "data/processed/training_dataset.csv",
    index=False
)


