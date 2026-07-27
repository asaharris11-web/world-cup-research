import pandas as pd

# Read the CSV file
metro = pd.read_csv("data/raw/metro_characteristics.csv")

# Print the first five rows
print(metro.head())

# Print information about the dataset
print("\nDataset Information:")
metro.info()