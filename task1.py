import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = 'train.csv'

if not os.path.exists(DATA_PATH):
    print(f"Error: Cannot find file at {DATA_PATH}")
    print("Please check the file path and update DATA_PATH variable")
    print("\nCurrent working directory:", os.getcwd())
    print("\nFiles in current directory:")
    for file in os.listdir('.'):
        if file.endswith('.csv'):
            print(f"  - {file}")
    exit()

print(f"Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

print("\nDataset Info:")
print(df.info())

print("\nFirst few rows:")
print(df.head())

features = ['LotArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 'TotRmsAbvGrd']
target = 'SalePrice'

missing_columns = []
for col in features + [target]:
    if col not in df.columns:
        missing_columns.append(col)

if missing_columns:
    print(f"\nWarning: These columns are missing: {missing_columns}")
    print("Available columns in dataset:")
    print(df.columns.tolist())
    
    print("\nTrying to find alternative columns...")
    
    column_mappings = {
        'LotArea': ['LotArea', 'Lot_Area', 'lot_area'],
        'BedroomAbvGr': ['BedroomAbvGr', 'Bedrooms', 'Bedroom', 'bedrooms'],
        'FullBath': ['FullBath', 'Full_Bath', 'full_bath', 'BathFull'],
        'HalfBath': ['HalfBath', 'Half_Bath', 'half_bath', 'BathHalf'],
        'TotRmsAbvGrd': ['TotRmsAbvGrd', 'TotalRooms', 'Rooms', 'total_rooms'],
        'SalePrice': ['SalePrice', 'Sale_Price', 'price', 'Price']
    }
    
    new_features = []
    for original, alternatives in column_mappings.items():
        found = False
        for alt in alternatives:
            if alt in df.columns:
                new_features.append(alt)
                print(f"  Using '{alt}' instead of '{original}'")
                found = True
                break
        if not found:
            print(f"  Warning: Could not find alternative for '{original}'")
            new_features.append(original)
    
    features = new_features[:5]
    print(f"\nUsing features: {features}")

print("\nMissing values:")
print(df[features + [target]].isnull().sum())

df_clean = df[features + [target]].dropna()
print(f"\nRows after removing missing values: {len(df_clean)}")

bath_cols = []
half_bath_cols = []

for col in features:
    if 'bath' in col.lower() and 'half' not in col.lower() and 'full' in col.lower():
        bath_cols.append(col)
    elif 'half' in col.lower():
        half_bath_cols.append(col)

if not bath_cols and not half_bath_cols:
    for col in features:
        if 'bath' in col.lower():
            if 'half' in col.lower() or 'hf' in col.lower():
                half_bath_cols.append(col)
            else:
                bath_cols.append(col)

print(f"\nIdentified bathroom columns:")
print(f"Full bathrooms: {bath_cols}")
print(f"Half bathrooms: {half_bath_cols}")

if bath_cols or half_bath_cols:
    df_clean['TotalBath'] = 0
    for col in bath_cols:
        df_clean['TotalBath'] += df_clean[col]
    for col in half_bath_cols:
        df_clean['TotalBath'] += 0.5 * df_clean[col]
else:
    print("Warning: Could not identify bathroom columns. Using default assumption.")
    if len(features) >= 5:
        df_clean['TotalBath'] = df_clean[features[2]] + 0.5 * df_clean[features[3]]
    else:
        df_clean['TotalBath'] = 2

final_features = [features[0], features[1], 'TotalBath', features[4]]
X = df_clean[final_features]
y = df_clean[target]

print(f"\nFinal features being used: {final_features}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)

y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

print("\n=== Model Performance ===")
print("\nTraining Set:")
print(f"R² Score: {r2_score(y_train, y_train_pred):.4f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y_train, y_train_pred)):,.2f}")

print("\nTesting Set:")
print(f"R² Score: {r2_score(y_test, y_test_pred):.4f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y_test, y_test_pred)):,.2f}")

print("\n=== Model Coefficients ===")
coefficients = pd.DataFrame({
    'Feature': final_features,
    'Coefficient': model.coef_
})
print(coefficients)
print(f"Intercept: ${model.intercept_:,.2f}")

import joblib
joblib.dump(model, 'house_price_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel saved successfully!")