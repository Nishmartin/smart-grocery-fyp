import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned orders.csv
orders_path = "C:/Users/Afeef/Desktop/AFEEF FYP PT1/datasets/orders.csv"
orders = pd.read_csv(orders_path)

# Ensure missing values are filled
orders['days_since_prior_order'].fillna(0, inplace=True)

# Basic stats for numeric columns
print("=== Descriptive Statistics ===")
print(orders[['order_hour_of_day', 'days_since_prior_order']].describe())

# Plot 1: Boxplot for order_hour_of_day
plt.figure(figsize=(6, 4))
sns.boxplot(data=orders, x='order_hour_of_day', color='skyblue')
plt.title('Boxplot of Order Hour of Day')
plt.xlabel('Hour of Day')
plt.tight_layout()
plt.show()

# Plot 2: Boxplot for days_since_prior_order
plt.figure(figsize=(6, 4))
sns.boxplot(data=orders, x='days_since_prior_order', color='lightgreen')
plt.title('Boxplot of Days Since Prior Order')
plt.xlabel('Days Since Prior Order')
plt.tight_layout()
plt.show()
