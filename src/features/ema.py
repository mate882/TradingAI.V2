import numpy as np


def ema(prices, window):

    k = 2 / (window + 1)

    if len(prices) < window:
        return np.array([])

    current_ema = prices.iloc[:window].mean()

    ema_values = [np.nan] * (window - 1)
    ema_values.append(current_ema)

    for price in prices.iloc[window:]:
        current_ema = (price * k) + (current_ema * (1 - k))
        ema_values.append(current_ema)

    return np.array(ema_values)