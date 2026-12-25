import pandas as pd

df = pd.read_parquet(r"D:\VS CODE\AIML EL\processed\step3_features.parquet")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

train_df = df[df["Timestamp"] < "2025-01-01"]
test_df = df[df["Timestamp"] >= "2025-01-01"]

print(f"Total rows:      {len(df):,}")
print(f"Train rows:      {len(train_df):,} ({train_df['Timestamp'].min()} to {train_df['Timestamp'].max()})")
print(f"Validation rows: 0 (no separate validation split in current pipeline)")
print(f"Test rows:       {len(test_df):,} ({test_df['Timestamp'].min()} to {test_df['Timestamp'].max()})")