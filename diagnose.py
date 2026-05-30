import pandas as pd

print("Loading data...")
df = pd.read_csv('data/pp-complete.csv', 
                  low_memory=False,
                  header=None)

df.columns = ['Transaction ID', 'Price', 'Date', 'Postcode', 'Property Type', 
              'Old/New', 'Duration', 'PAON', 'SAON', 'Street', 'Locality', 
              'Town', 'District', 'County', 'PPD Category', 'Record Status']

print("Sample postcodes:")
print(df['Postcode'].head(20))
print()

print("Unique postcodes containing 'BT':")
bt_postcodes = df[df['Postcode'].str.contains('BT', na=False)]['Postcode'].unique()
print(f"Found {len(bt_postcodes)} unique BT postcodes")
if len(bt_postcodes) > 0:
    print("First 20 BT postcodes:")
    print(bt_postcodes[:20])