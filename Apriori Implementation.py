import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Load matrix
matrix = pd.read_csv("C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/mba_encoded_top500_matrix.csv", index_col='order_id')

# Define chunk size
chunk_size = 10000
total_rows = matrix.shape[0]
all_frequent_itemsets = []

print("=== Running Apriori in Chunks ===")

# Step through matrix in chunks
for start in range(0, total_rows, chunk_size):
    end = min(start + chunk_size, total_rows)
    chunk = matrix.iloc[start:end]
    print(f"Processing orders {start} to {end}...")

    # Run Apriori on this chunk
    freq_items = apriori(chunk, min_support=0.01, use_colnames=True)
    all_frequent_itemsets.append(freq_items)

# Combine results from all chunks
combined = pd.concat(all_frequent_itemsets).drop_duplicates().reset_index(drop=True)

# Generate association rules from combined itemsets
rules = association_rules(combined, metric="confidence", min_threshold=0.2)

# Show top results
print("=== Combined Association Rules ===")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())

# Save for reference
rules.to_csv("C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/association_rules_chunked.csv", index=False)





