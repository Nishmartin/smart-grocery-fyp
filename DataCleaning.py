# Import necessary libraries
import pandas as pd

# Define the base path
base_path = "C:/Users/afeef/Desktop/AFEEF FYP PT1/datasets/"

# Load all CSV files using the correct path
orders = pd.read_csv(base_path + 'orders.csv')
order_products_prior = pd.read_csv(base_path + 'order_products__prior.csv')
products = pd.read_csv(base_path + 'products.csv')
departments = pd.read_csv(base_path + 'departments.csv')
aisles = pd.read_csv(base_path + 'aisles.csv')

# Display first 5 rows from each dataset
print("=== Sample: orders.csv ===")
print(orders.head())

print("\n=== Sample: order_products__prior.csv ===")
print(order_products_prior.head())

print("\n=== Sample: products.csv ===")
print(products.head())

print("\n=== Sample: departments.csv ===")
print(departments.head())

print("\n=== Sample: aisles.csv ===")
print(aisles.head())

# Display structure and summary of datasets
print("\n=== Info: orders.csv ===")
print(orders.info())

print("\n=== Info: order_products__prior.csv ===")
print(order_products_prior.info())

print("\n=== Info: products.csv ===")
print(products.info())

print("\n=== Description: products.csv ===")
print(products.describe())

print("\n=== Number of Unique Users in orders.csv ===")
print("Unique users:", orders['user_id'].nunique())

print("\n=== Number of Unique Products in products.csv ===")
print("Unique products:", products['product_id'].nunique())
