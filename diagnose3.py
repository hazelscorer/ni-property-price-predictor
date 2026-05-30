import pandas as pd

print("Loading data...")
df = pd.read_csv('data/pp-complete.csv', 
                  low_memory=False,
                  header=None,
                  nrows=50000)  # Just load first 50k rows to check

df.columns = ['Transaction ID', 'Price', 'Date', 'Postcode', 'Property Type', 
              'Old/New', 'Duration', 'PAON', 'SAON', 'Street', 'Locality', 
              'Town', 'District', 'County', 'PPD Category', 'Record Status']

# Get first 2-3 characters of each postcode
df['Postcode_Prefix'] = df['Postcode'].str.strip().str[:2]

print("Postcode prefixes in data:")
print(df['Postcode_Prefix'].value_counts().head(30))
print()

print("Unique counties:")
print(df['County'].value_counts().head(20))