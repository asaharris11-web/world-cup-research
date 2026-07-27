import pandas as pd

# Read the raw dataset
metro = pd.read_csv("data/raw/metro_characteristics.csv")

# Display the original column names
print("Original column names:")
print(metro.columns)

# Standardize column names
metro.columns = (
    metro.columns
    .str.strip()
    .str.lower()
)

print("\nCleaned column names:")
print(metro.columns)

# Check for missing values
print("\nMissing values:")
print(metro.isnull().sum())

# Save the cleaned dataset
metro.to_csv("data/processed/metro_characteristics_clean.csv", index=False)

print("\nCleaned dataset saved successfully!")