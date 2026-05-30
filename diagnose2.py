import pandas as pd

print("Loading data...")
df = pd.read_csv('data/pp-complete.csv', 
                  low_memory=False,
                  header=None)

df.columns = ['Transaction ID', 'Price', 'Date', 'Postcode', 'Property Type', 
              'Old/New', 'Duration', 'PAON', 'SAON', 'Street', 'Locality', 
              'Town', 'District', 'County', 'PPD Category', 'Record Status']

# Remove any leading/trailing whitespace from postcodes
df['Postcode'] = df['Postcode'].str.strip()

print("Looking for postcodes that START with 'BT'...")
ni_data = df[df['Postcode'].str.startswith('BT ', na=False)]
print(f"Found {len(ni_data)} Northern Ireland records")

if len(ni_data) > 0:
    print("\nSample NI postcodes:")
    print(ni_data['Postcode'].unique()[:20])
    
    # Try Derry specifically
    derry = ni_data[ni_data['Postcode'].str.startswith(('BT47 ', 'BT48 '), na=False)]
    print(f"\nDerry area records: {len(derry)}")