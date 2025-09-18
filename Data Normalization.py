import pandas as pd

# Load cleaned orders.csv
orders_path = "C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/orders.csv"
orders = pd.read_csv(orders_path)

# Ensure missing values are handled
orders['days_since_prior_order'].fillna(0, inplace=True)

# Apply Min-Max Normalization
min_val = orders['days_since_prior_order'].min()
max_val = orders['days_since_prior_order'].max()

orders['days_norm'] = (orders['days_since_prior_order'] - min_val) / (max_val - min_val)

# Preview result
print("=== Normalized Days Since Prior Order ===")
print(orders[['days_since_prior_order', 'days_norm']].head())

# Optional: Save normalized version
orders[['order_id', 'days_since_prior_order', 'days_norm']].to_csv(
    "C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/normalized_days_sample.csv", index=False
)
