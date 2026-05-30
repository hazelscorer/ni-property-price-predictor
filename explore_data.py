import pandas as pd
import numpy as np

# Load the data (this might take a minute or two with a large file)
print("Loading data... this may take a while...")
df = pd.read_csv('data/pp-complete.csv', 
                  low_memory=False,
                  header=None)

# Add column names
df.columns = ['Transaction ID', 'Price', 'Date', 'Postcode', 'Property Type', 
              'Old/New', 'Duration', 'PAON', 'SAON', 'Street', 'Locality', 
              'Town', 'District', 'County', 'PPD Category', 'Record Status']

print(f"Total records: {len(df)}")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
print()

# Filter for Northern Ireland (postcodes starting with BT)
ni_data = df[df['Postcode'].str.startswith('BT', na=False)]
print(f"Northern Ireland records: {len(ni_data)}")

# Filter for Derry area (BT47, BT48)
derry_data = ni_data[ni_data['Postcode'].str.startswith(('BT47', 'BT48'), na=False)]
print(f"Derry area (BT47, BT48) records: {len(derry_data)}")
print()

# Show sample data
print("Sample of Derry data:")
print(derry_data[['Price', 'Date', 'Postcode', 'Property Type', 'Town']].head(10))
print()

# Price statistics for Derry
print("Price statistics (Derry area):")
print(derry_data['Price'].describe())
print()

# Property types
print("Property types in Derry:")
print(derry_data['Property Type'].value_counts())
print()

# Save Derry data for next steps
derry_data.to_csv('data/derry_property_prices.csv', index=False)
print("Saved Derry data to: data/derry_property_prices.csv")