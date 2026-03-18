import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

ACTIVITIES_FILE = "./datasets/activities.csv"

def train_difficulty_model():
    print("Loading data for Ride Difficulty Estimator...")
    
    if not os.path.exists(ACTIVITIES_FILE):
        print(f"ERROR: Could not find '{ACTIVITIES_FILE}'.")
        return

    # 1. Load Data
    # We load more rows here because regression needs a lot of varied examples
    df = pd.read_csv(ACTIVITIES_FILE, nrows=100000)

    # 2. Extract Necessary Columns
    # GoldenCheetah usually stores these exactly as named, but we add fallbacks
    req_cols = ['total_distance', 'elevation_gain', 'average_speed']
    for col in req_cols:
        if col not in df.columns:
            print(f"ERROR: Missing required column '{col}'.")
            return

    # Map FTP proxy
    df['pwr_20m'] = df.get('20m_critical_power', df.get('average_power', 0))

    # 3. Clean Data
    df = df.dropna(subset=['total_distance', 'elevation_gain', 'average_speed', 'pwr_20m'])
    
    # Filter for realistic ride data to avoid trainer rides (0 distance) or bad GPS data
    df = df[(df['total_distance'] > 10) & (df['total_distance'] < 400)] # 10km to 400km rides
    df = df[(df['average_speed'] > 15) & (df['average_speed'] < 45)]   # 15km/h to 45km/h
    df = df[df['pwr_20m'] > 100]

    # Calculate FTP from 20m power
    df['ftp'] = df['pwr_20m'] * 0.95

    # 4. Prepare Features (X) and Target (y)
    features = ['ftp', 'total_distance', 'elevation_gain']
    X = df[features]
    y = df['average_speed']

    print(f"Training Regressor on {len(df)} real-world rides...")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    # 5. Train Random Forest Regressor
    # Random Forests are excellent for this because the relationship between elevation 
    # and speed is highly non-linear.
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # 6. Evaluate Model
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Model Trained! Mean Absolute Error: {mae:.2f} km/h")
    # This means the model's prediction is usually within X km/h of the actual speed

    # 7. Save Model
    pickle.dump(model, open('models/difficulty_model.pkl', 'wb'))
    print("Model saved as 'difficulty_model.pkl'")

if __name__ == "__main__":
    train_difficulty_model()