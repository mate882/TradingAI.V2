import ccxt
import pandas as pd

exchange = ccxt.binance()

all_candles = []
since = exchange.parse8601('2023-01-01T00:00:00Z')
end = exchange.milliseconds()

while since < end:
    candles = exchange.fetch_ohlcv('BTC/USDT', '1h', since=since, limit=1000)
    if not candles:
        break
    all_candles.extend(candles)
    since = candles[-1][0] + 1

df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

df.to_csv('data/raw/BTC_hourly.csv', index=False)

