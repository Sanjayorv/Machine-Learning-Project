import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
# ==========================================
# STEP 1: REAL DATA INGESTION & CLEANING
# ==========================================
def load_and_clean_flight_data(file_path=r"C:\Users\KAMATCHI\OneDrive\Desktop\Coding\ML Project\Clean_Dataset.csv"):
    """
    Ingests historical Indian domestic flight fare dataset 
    (Kaggle/Expedia CSV format)
    """
    # 1. Read dataset from disk
    if file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)
        
    print(f"📥 Loaded {len(df)} raw flight records from {file_path}")

    # Standardizing column names for consistency
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

    # Handle missing values
    df = df.dropna().drop_duplicates()

    # If parsing raw dates/times (common in Kaggle datasets):
    if 'date_of_journey' in df.columns:
        df['journey_date'] = pd.to_datetime(df['date_of_journey'], format='%d/%m/%Y')
        df['day_of_week'] = df['journey_date'].dt.dayofweek
    
    if 'dep_time' in df.columns:
        df['dep_hour'] = pd.to_datetime(df['dep_time']).dt.hour

    # Ensure price is numeric
    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df = df.dropna(subset=['price'])

    return df

# Example Usage: Replace with your actual local file path
# raw_df = load_and_clean_flight_data("flight_fares.csv")

# Executing Step 1
raw_df = load_and_clean_flight_data()
print("✅ Step 1 Complete: Processed", len(raw_df), "cleaned records.")


# ==========================================
# STEP 2: DOMAIN-SPECIFIC FEATURE ENGINEERING
# ==========================================
def engineer_features(df):
    df_feat = df.copy()
    
    # 1. Route key creation (using source_city and destination_city)
    if 'source_city' in df_feat.columns and 'destination_city' in df_feat.columns:
        df_feat['route'] = df_feat['source_city'] + '-' + df_feat['destination_city']
    elif 'source' in df_feat.columns and 'destination' in df_feat.columns:
        df_feat['route'] = df_feat['source'] + '-' + df_feat['destination']
    
    # 2. Time of day categorization (from departure_time or dep_time)
    # Clean_Dataset.csv already has 'departure_time' (Early_Morning, Morning, Afternoon, Evening, Night, Late_Night)
    if 'departure_time' in df_feat.columns:
        df_feat['time_of_day'] = df_feat['departure_time']
    elif 'dep_hour' in df_feat.columns:
        def categorize_dep(hour):
            if 6 <= hour < 12: return 'Morning_Peak'
            elif 12 <= hour < 17: return 'Afternoon'
            elif 17 <= hour < 21: return 'Evening_Peak'
            else: return 'Night'
        df_feat['time_of_day'] = df_feat['dep_hour'].apply(categorize_dep)
    
    # 3. Lead time urgency signal (Non-linear surge factor)
    if 'days_left' in df_feat.columns:
        df_feat['lead_time_urgency'] = 1 / (df_feat['days_left'] + 1)
        
    return df_feat

# Executing Step 2
engineered_df = engineer_features(raw_df)
print("✅ Step 2 Complete: Features engineered successfully!")


# ==========================================
# STEP 3: BASELINE MODELING & BENCHMARK
# ==========================================
# Defining columns that match Clean_Dataset.csv
categorical_cols = ['route', 'airline', 'time_of_day', 'class']
numerical_cols = ['days_left', 'lead_time_urgency']

# Filter only columns present in the dataset
categorical_cols = [c for c in categorical_cols if c in engineered_df.columns]
numerical_cols = [c for c in numerical_cols if c in engineered_df.columns]

X = engineered_df[categorical_cols + numerical_cols]
y = engineered_df['price']

# Categorical Preprocessor (OneHotEncoder)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
    ]
)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model 1: Baseline Linear Regression
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2 = r2_score(y_test, lr_preds)

# Model 2: Initial Tree Model (Random Forest Benchmark)
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
])
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_r2 = r2_score(y_test, rf_preds)

# Calculate RMSE Improvement Percentage
rmse_improvement = ((lr_rmse - rf_rmse) / lr_rmse) * 100

print("\n==========================================")
print("📊 STEP 3 RESULTS: BASELINE BENCHMARK")
print("==========================================")
print(f"Linear Regression (Control)  -> RMSE: ₹{lr_rmse:.2f} | R²: {lr_r2:.3f}")
print(f"Random Forest (Iteration 1) -> RMSE: ₹{rf_rmse:.2f} | R²: {rf_r2:.3f}")
print(f"Current Target Progress     -> {rmse_improvement:.2f}% RMSE Improvement over Control")
print("==========================================")
