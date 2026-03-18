import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

ACTIVITIES_FILE = "./datasets/activities.csv" 
ATHLETES_FILE = "./datasets/athletes.csv"

def train_model():
    print("Checking for data files...")
    
    if not os.path.exists(ACTIVITIES_FILE) or not os.path.exists(ATHLETES_FILE):
        print(f"ERROR: Could not find '{ACTIVITIES_FILE}' or '{ATHLETES_FILE}'.")
        return

    # 1. LOAD DATA
    print("Loading datasets...")
    try:
        df_act = pd.read_csv(ACTIVITIES_FILE, nrows=50000)
        df_ath = pd.read_csv(ATHLETES_FILE, usecols=['id', 'weightkg'])
    except Exception as e:
        print(f"Error reading CSVs: {e}")
        return

    # 2. MERGE DATASETS (The Big Upgrade)
    print("Merging activities with real athlete weights...")
    # Standardize the ID column name for merging
    if 'athlete_id' in df_act.columns:
        df_act.rename(columns={'athlete_id': 'id'}, inplace=True)
        
    df = pd.merge(df_act, df_ath, on='id', how='inner')
    print(f"Successfully merged {len(df)} rides with real weights.")

    # 3. FIXED COLUMN MAPPING (From your previous activities.csv structure)
    if 'pwr_5s' not in df.columns:
        df['pwr_5s'] = df.get('1s_critical_power', df.get('15s_critical_power', 800))
        
    if 'pwr_1m' not in df.columns:
        df['pwr_1m'] = df.get('1m_critical_power', df.get('2m_critical_power', df['pwr_5s'] * 0.5) * 1.2)

    if 'pwr_5m' not in df.columns:
        df['pwr_5m'] = df.get('5m_critical_power', df['pwr_1m'] * 0.85)

    if 'pwr_20m' not in df.columns:
        df['pwr_20m'] = df.get('20m_critical_power', df.get('average_power', 0))

    # 4. CLEANING & CALCULATIONS
    # Remove rows with bad weights or missing power
    df = df.dropna(subset=['pwr_20m', 'pwr_5s', 'weightkg'])
    df = df[(df['weightkg'] > 40) & (df['weightkg'] < 120)] # Realistic human weights
    df = df[df['pwr_20m'] > 100] # Meaningful power outputs
    
    # Calculate physiological metrics using REAL weight
    df['ftp_watts'] = df['pwr_20m'] * 0.95
    df['vo2_max'] = ((df['pwr_5m'] / df['weightkg']) * 10.8) + 7 
    df['wkg'] = df['ftp_watts'] / df['weightkg']

    # 5. LABELING (Ground Truth)
    def assign_category(wkg):
        if wkg >= 4.5: return 'Cat 1 (Elite)'
        elif wkg >= 3.9: return 'Cat 2 (Advanced)'
        elif wkg >= 3.2: return 'Cat 3 (Intermediate)'
        elif wkg >= 2.5: return 'Cat 4 (Novice)'
        else: return 'Cat 5 (Beginner)'

    df['category'] = df['wkg'].apply(assign_category)

    print(f"Training on {len(df)} highly accurate profiles...")

    # 6. TRAIN MODEL
    features = ['weightkg', 'ftp_watts', 'vo2_max', 'pwr_5s', 'pwr_1m', 'pwr_5m']
    X = df[features]
    Y = df['category']

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.30)

    base_cls = DecisionTreeClassifier()
    model = BaggingClassifier(estimator=base_cls, n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 7. EVALUATE & SAVE
    acc = accuracy_score(y_test, y_pred=model.predict(X_test))
    print(f"Model Trained! Accuracy: {acc:.2f}")

    pickle.dump(model, open('models/category_model.pkl', 'wb'))
    print("Model saved as 'category_model.pkl'")
    
    # 8. TEST PREDICTION
    # Let's test it with a 70kg rider who has an FTP of 255W
    # Inputs: [weight, ftp, vo2, 5s, 1m, 5m]
    test_vo2 = ((300 / 70) * 10.8) + 7  # Estimating 300W for 5m
    test_rider = [[70, 255, test_vo2, 850, 420, 300]]
    prediction = model.predict(test_rider)
    
    print("\n--- Model Test ---")
    print(f"A 70kg rider with a 255W FTP is classified as: {prediction[0]}")

if __name__ == "__main__":
    train_model()