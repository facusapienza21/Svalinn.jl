"""Convert Ziegler2011_RPI.pkl to a CSV readable by Julia."""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent   # this folder (examples/datasets)

with open(data_folder / "Ziegler2011_RPI.pkl", "rb") as f:
    data = pickle.load(f)

dfs = []
for sample_id, (name, record) in enumerate(data.items(), start=1):
    filename, scale_factor, age_adjusted, arr = record
    _df = pd.DataFrame(arr, columns=["lat", "lon", "age", "RPI", "RPI_mean"])
    _df["sample_name"]  = name
    _df["sample_id"]    = sample_id
    _df["scale_factor"] = scale_factor
    dfs.append(_df)

df = pd.concat(dfs, ignore_index=True)
df.to_csv(data_folder / "Ziegler2011_RPI.csv", index=False)
print(f"Saved {len(df)} rows, {df['sample_name'].nunique()} records.")
