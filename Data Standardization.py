import pandas as pd
from scipy.stats import zscore

# Load the cleaned orders file
orders_path = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/orders.csv"
orders = pd.read_csv(orders_path)

# Ensure nulls are handled
orders['days_since_prior_order'].fillna(0, inplace=True)

# Apply Z-score standardization
orders['days_std'] = zscore(orders['days_since_prior_order'])

# Output the original vs standardized values
print("=== Sample of Standardized Days Since Prior Order ===")
print(orders[['days_since_prior_order', 'days_std']].head())

# Save result for screenshot if needed
orders[['order_id', 'days_since_prior_order', 'days_std']].to_csv(
    "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/standardized_days_sample.csv", index=False
)
