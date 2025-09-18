import pandas as pd

# File path to orders.csv
orders_path = "C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/orders.csv"

# Load orders.csv
orders = pd.read_csv(orders_path)

# Check for missing values before filling
print("=== Missing Values Before Filling ===")
print(orders.isnull().sum())

# Fill missing values in days_since_prior_order
orders['days_since_prior_order'].fillna(0, inplace=True)

# Check for missing values after filling
print("\n=== Missing Values After Filling ===")
print(orders.isnull().sum())
