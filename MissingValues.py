import pandas as pd

# Base path to your dataset folder
base_path = "C:/Users/afeef/Desktop/AFEEF FYP PT1/datasets/"

# Load smaller files normally
orders = pd.read_csv(base_path + 'orders.csv')
products = pd.read_csv(base_path + 'products.csv')
departments = pd.read_csv(base_path + 'departments.csv')
aisles = pd.read_csv(base_path + 'aisles.csv')

# Function to check missing values in chunks
def check_missing_values_in_chunks(file_path, chunksize=500000):
    missing_counts = None
    for chunk in pd.read_csv(file_path, chunksize=chunksize):
        if missing_counts is None:
            missing_counts = chunk.isnull().sum()
        else:
            missing_counts += chunk.isnull().sum()
    return missing_counts

# Check missing values in chunks for large file
prior_path = base_path + 'order_products__prior.csv'
missing_order_products_prior = check_missing_values_in_chunks(prior_path)

# Check missing values in other datasets
missing_orders = orders.isnull().sum()
missing_products = products.isnull().sum()
missing_departments = departments.isnull().sum()
missing_aisles = aisles.isnull().sum()

# Combine into a summary DataFrame
missing_summary = pd.DataFrame({
    'orders.csv': missing_orders,
    'order_products__prior.csv': missing_order_products_prior,
    'products.csv': missing_products,
    'departments.csv': missing_departments,
    'aisles.csv': missing_aisles
})

# Clean any NaNs in the summary itself
missing_summary.fillna(0, inplace=True)

# Display the summary
print("=== Missing Value Summary ===")
print(missing_summary)

# Fill missing values in orders.csv for next steps
orders['days_since_prior_order'].fillna(0, inplace=True)
