import pandas as pd

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    return df

df = preprocess_data('data/raw/BTC_hourly.csv')

df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
df = df.reset_index(drop=True)

df_cleaned = df.dropna().drop_duplicates()

df_cleaned.to_csv('data/processed/cleaned_data.csv', index=False)
