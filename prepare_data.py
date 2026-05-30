import pandas as pd
import numpy as np
from datetime import datetime

print("Loading UK property data...")
df = pd.read_csv('data/pp-complete.csv', 
                  low_memory=False,
                  header=None)

df.columns = ['Transaction ID', 'Price', 'Date', 'Postcode', 'Property Type', 
              'Old/New', 'Duration', 'PAON', 'SAON', 'Street', 'Locality', 
              'Town', 'District', 'County', 'PPD Category', 'Record Status']

print(f"Total records: {len(df)}")

# Focus on recent data (last 5 years) for better predictions
df['Date'] = pd.to_datetime(df['Date'])
recent_date = df['Date'].max() - pd.Timedelta(days=5*365)
df_recent = df[df['Date'] >= recent_date].copy()
print(f"Records from last 5 years: {len(df_recent)}")

# Remove outliers and invalid prices
df_recent = df_recent[(df_recent['Price'] > 20000) & (df_recent['Price'] < 10000000)]
print(f"After removing outliers: {len(df_recent)}")

# Extract features from date
df_recent['Year'] = df_recent['Date'].dt.year
df_recent['Month'] = df_recent['Date'].dt.month

# Filter for properties with valid data
df_recent = df_recent[df_recent['Property Type'].notna()]
df_recent = df_recent[df_recent['County'].notna()]

print("\nProperty Types:")
print(df_recent['Property Type'].value_counts())
print("\nTop Counties:")
print(df_recent['County'].value_counts().head(15))

# Save cleaned data
df_recent.to_csv('data/uk_property_cleaned.csv', index=False)
print(f"\nSaved {len(df_recent)} cleaned records to data/uk_property_cleaned.csv")