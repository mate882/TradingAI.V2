import pandas as pd
import numpy as np
import json

df = pd.read_csv('data/processed/cleaned_data.csv')

def find_support_resistance(df, window=20, cluster_distance=500): 
    lows = df['low'].rolling(window).min()
    highs = df['high'].rolling(window).max()
    
    support_candidates = df.loc[df['low'] == lows, 'low'].values
    resistance_candidates = df.loc[df['high'] == highs, 'high'].values

    def cluster_prices(prices, distance=50):
        if len(prices) == 0:
            return []
        
        prices = sorted(prices)
        clusters = []
        current_cluster = [prices[0]]
        
        for price in prices[1:]:
            if abs(price - current_cluster[-1]) <= distance:
                current_cluster.append(price)
            else:
                clusters.append(np.mean(current_cluster))
                current_cluster = [price]
                
        clusters.append(np.mean(current_cluster))
        return clusters
    
    support = cluster_prices(support_candidates, cluster_distance)
    resistance = cluster_prices(resistance_candidates, cluster_distance)
    
    support = [float(x) for x in support]
    resistance = [float(x) for x in resistance]

    return support, resistance

support, resistance = find_support_resistance(df)

nearest_support = []
nearest_resistance = []

support_distance = []
resistance_distance = []

for close in df["close"]:

    supports_below = [s for s in support if s <= close]

    if supports_below:
        nearest_sup = max(supports_below)
        sup_dist = close - nearest_sup
    else:
        nearest_sup = np.nan
        sup_dist = np.nan

    resistances_above = [r for r in resistance if r >= close]

    if resistances_above:
        nearest_res = min(resistances_above)
        res_dist = nearest_res - close
    else:
        nearest_res = np.nan
        res_dist = np.nan

    nearest_support.append(nearest_sup)
    nearest_resistance.append(nearest_res)

    support_distance.append(sup_dist)
    resistance_distance.append(res_dist)

sr_features = pd.DataFrame({
    "timestamp": df["timestamp"],
    "nearest_support": nearest_support,
    "nearest_resistance": nearest_resistance,
    "support_distance": support_distance,
    "resistance_distance": resistance_distance

})

sr_features.to_csv(
    "data/analysis/support_resistance_features.csv",
    index=False
)

sr_data = {
    "Support": support,
    "Resistance": resistance
}

with open("data/analysis/support_resistance.json", "w") as f:
    json.dump(sr_data, f, indent=4)