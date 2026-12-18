import pandas as pd
import numpy as np

df = pd.read_csv("ndfeb_database.csv")

# 1. Remove 12.566 (4π) unit-conversion artifacts
for col in ["hcj_kOe", "bhmax_MGOe"]:
    df.loc[df[col].round(3) == 12.566, col] = np.nan

# 2. Fix Kelvin values mistakenly stored as Celsius (e.g., 773.15 K -> 500.0 C)
mask_k = df["annealing_temp_C"].notna() & (df["annealing_temp_C"] % 1 == 0.15)
df.loc[mask_k, "annealing_temp_C"] -= 273.15

# 3. Drop rows that have zero remaining magnetic properties
df = df.dropna(subset=["hcj_kOe", "br_T", "bhmax_MGOe", "tc_C"], how="all")

df.to_csv("ndfeb_database_v2_clean.csv", index=False)
print("Saved cleaned dataset:", df.shape)
