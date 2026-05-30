import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression

print("Loading cleaned data...")
df = pd.read_csv('data/uk_property_cleaned.csv')

# Filter for London only
df_london = df[df['County'] == 'GREATER LONDON'].copy()
print(f"London records: {len(df_london)}")

# Map property types to numbers
property_type_map = {'D': 1, 'S': 2, 'T': 3, 'F': 4, 'O': 5}
df_london['Property_Type_Encoded'] = df_london['Property Type'].map(property_type_map)

# Map Old/New to binary
old_new_map = {'Y': 1, 'N': 0}
df_london['Old_New_Encoded'] = df_london['Old/New'].map(old_new_map)

# Remove missing values
df_london = df_london.dropna(subset=['Property_Type_Encoded', 'Old_New_Encoded'])

# Features
X = df_london[['Property_Type_Encoded', 'Old_New_Encoded', 'Year']].values
y = df_london['Price'].values

print(f"Features shape: {X.shape}")
print(f"Price range: £{y.min():,.0f} to £{y.max():,.0f}")
print(f"Average price: £{y.mean():,.0f}")

# Normalize features
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X_normalized = (X - X_mean) / X_std

# Normalize target variable too!
y_mean = y.mean()
y_std = y.std()
y_normalized = (y - y_mean) / y_std

# Split 80/20
split_idx = int(0.8 * len(X_normalized))
X_train = X_normalized[:split_idx]
y_train = y_normalized[:split_idx]
X_test = X_normalized[split_idx:]
y_test = y_normalized[split_idx:]

print(f"\nTraining set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Train model
print("\nTraining linear regression model on London data...")
model = LinearRegression(learning_rate=0.01, n_iterations=1000)
model.fit(X_train, y_train)

# Evaluate on normalized scale
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"\nResults:")
print(f"Training R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")

# Convert weights back to original price scale
original_weights = model.weights * y_std / X_std
original_bias = model.bias * y_std + y_mean - np.sum(original_weights * X_mean)

print(f"\nModel Parameters (original scale - in £):")
print(f"Weight for Property Type: £{original_weights[0]:,.2f}")
print(f"Weight for Old/New: £{original_weights[1]:,.2f}")
print(f"Weight for Year: £{original_weights[2]:,.2f}")
print(f"Base price: £{original_bias:,.2f}")

print(f"\nInterpretation:")
print(f"- Each property type step increases price by ~£{original_weights[0]:,.0f}")
print(f"- New properties worth ~£{original_weights[1]:,.0f} more than old")
print(f"- Each year increases price by ~£{original_weights[2]:,.0f}")

# Make predictions on original scale
y_pred_train_norm = model.predict(X_train)
y_pred_test_norm = model.predict(X_test)

# Convert back to original prices
y_pred_train = y_pred_train_norm * y_std + y_mean
y_pred_test = y_pred_test_norm * y_std + y_mean
y_train_orig = y_train * y_std + y_mean
y_test_orig = y_test * y_std + y_mean

# Visualize
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Train predictions vs actual
axes[0, 0].scatter(y_train_orig[:5000], y_pred_train[:5000], alpha=0.3, s=10, color='blue')
axes[0, 0].plot([y_train_orig.min(), y_train_orig.max()], [y_train_orig.min(), y_train_orig.max()], 'r--', linewidth=2)
axes[0, 0].set_xlabel('Actual Price (£)')
axes[0, 0].set_ylabel('Predicted Price (£)')
axes[0, 0].set_title(f'Training Set (R² = {train_score:.4f})')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Test predictions vs actual
axes[0, 1].scatter(y_test_orig[:5000], y_pred_test[:5000], alpha=0.3, s=10, color='green')
axes[0, 1].plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--', linewidth=2)
axes[0, 1].set_xlabel('Actual Price (£)')
axes[0, 1].set_ylabel('Predicted Price (£)')
axes[0, 1].set_title(f'Test Set (R² = {test_score:.4f})')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Cost over iterations
axes[1, 0].plot(model.cost_history, color='purple', linewidth=2)
axes[1, 0].set_xlabel('Iteration')
axes[1, 0].set_ylabel('Cost (MSE)')
axes[1, 0].set_title('Training Cost')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Feature importance
features = ['Property Type', 'Old/New', 'Year']
axes[1, 1].bar(features, np.abs(original_weights), color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
axes[1, 1].set_ylabel('Weight Magnitude (£)')
axes[1, 1].set_title('Feature Importance')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('london_property_price_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nVisualization saved as 'london_property_price_results.png'")