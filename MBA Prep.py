import pandas as pd

# Load the merged dataset
merged = pd.read_csv("C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/merged_chunk1_preview.csv")

# Step 1: Select top 500 most frequent products
top_products = merged['product_name'].value_counts().nlargest(500).index

# Step 2: Filter dataset to keep only those products
filtered = merged[merged['product_name'].isin(top_products)]

# Step 3: Add a binary flag column for encoding
filtered['purchased'] = 1

# Step 4: Create one-hot encoded basket matrix using pivot
basket_matrix = filtered.pivot_table(index='order_id',
                                     columns='product_name',
                                     values='purchased',
                                     fill_value=0)

# Step 5: Display a preview and save
print("=== One-Hot Encoded Matrix for Top 500 Products (Fixed) ===")
print(basket_matrix.head())

# Optional: Save for Apriori input
basket_matrix.to_csv("C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/mba_encoded_top500_matrix.csv")
