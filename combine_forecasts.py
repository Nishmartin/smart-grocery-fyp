# combine_forecasts.py
"""
Utility to build product_level_forecasts.csv from the best forecasting model outputs.
Currently configured for Prophet as best model (based on metrics_comparison).
"""

import os
import pandas as pd

# CONFIG
TS_DIR = "outputs/ts"
BEST_MODEL = "Prophet"   # <-- change if Auto-ARIMA wins for other products
PRODUCTS = ["Banana"]    # <-- extend list if you forecast more products later
OUTPUT_PATH = os.path.join(TS_DIR, "product_level_forecasts.csv")

def main():
    frames = []
    for prod in PRODUCTS:
        fname = os.path.join(TS_DIR, f"forecast_{BEST_MODEL}_{prod.replace(' ','_')}.csv")
        if not os.path.exists(fname):
            print(f"Forecast file not found for {prod}: {fname}")
            continue
        df = pd.read_csv(fname)
        # rename numeric col to forecast if needed
        if "forecast" not in df.columns:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if not num_cols:
                raise ValueError(f"No numeric forecast column found in {fname}")
            df = df.rename(columns={num_cols[-1]:"forecast"})
        df["product_name"] = prod
        frames.append(df[["date","product_name","forecast"]])
    if not frames:
        print("No forecasts loaded.")
        return
    final = pd.concat(frames, ignore_index=True)
    final.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved combined forecasts to {OUTPUT_PATH}, rows={len(final)}")

if __name__ == "__main__":
    main()
