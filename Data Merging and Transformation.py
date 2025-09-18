import pandas as pd

# Base path
base_path = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/"

# Load small files
products = pd.read_csv(base_path + 'products.csv')
orders = pd.read_csv(base_path + 'orders.csv')
departments = pd.read_csv(base_path + 'departments.csv')
aisles = pd.read_csv(base_path + 'aisles.csv')

# Fill missing values
orders['days_since_prior_order'].fillna(0, inplace=True)

# Chunked processing of large file
prior_path = base_path + 'order_products__prior.csv'
chunk_size = 500000
chunk_num = 0

for chunk in pd.read_csv(prior_path, chunksize=chunk_size):
    chunk_num += 1
    print(f"Processing chunk #{chunk_num}...")

    # Merge with metadata files
    merged = pd.merge(chunk, products, on='product_id', how='left')
    merged = pd.merge(merged, orders, on='order_id', how='left')
    merged = pd.merge(merged, departments, on='department_id', how='left')
    merged = pd.merge(merged, aisles, on='aisle_id', how='left')

    # Create derived feature for forecasting
    merged['order_period'] = 'D' + merged['order_dow'].astype(str) + '_H' + merged['order_hour_of_day'].astype(str)

    # Preview sample
    print("=== Transformed Sample Data from Chunk 1 ===")
    print(merged[['order_id', 'user_id', 'product_name', 'order_number',
                  'order_dow', 'order_hour_of_day', 'order_period',
                  'aisle', 'department']].head())

    # ✅ Save to file for later use in MBA
    merged.to_csv("C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/merged_chunk1_preview.csv", index=False)

    break  # Stop after first chunk for preview and memory safety
