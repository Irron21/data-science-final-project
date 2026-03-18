import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

ACTIVITIES_FILE = "./datasets/activities.csv"

def train_phenotype_model():
    print("Loading data for Phenotype Clustering...")
    if not os.path.exists(ACTIVITIES_FILE):
        print(f"ERROR: Could not find '{ACTIVITIES_FILE}'.")
        return

    # 1. Load Data
    df = pd.read_csv(ACTIVITIES_FILE, nrows=50000)

    # 2. Map Columns (Using the robust mapping from before)
    df['pwr_5s'] = df.get('1s_critical_power', df.get('15s_critical_power', 800))
    df['pwr_1m'] = df.get('1m_critical_power', df.get('2m_critical_power', df['pwr_5s'] * 0.5) * 1.2)
    df['pwr_5m'] = df.get('5m_critical_power', df['pwr_1m'] * 0.85)
    df['pwr_20m'] = df.get('20m_critical_power', df.get('average_power', 0))

    # 3. Clean Data (Remove missing or unrealistic FTPs)
    df = df.dropna(subset=['pwr_20m', 'pwr_5s'])
    df = df[df['pwr_20m'] > 100]

    # 4. Feature Engineering: The "Shape" of the Power Curve
    # We use ratios relative to FTP (20m) so weight and absolute fitness don't matter
    df['sprint_ratio'] = df['pwr_5s'] / df['pwr_20m']  # High = Sprinter
    df['anaerobic_ratio'] = df['pwr_1m'] / df['pwr_20m'] # High = Puncheur
    df['vo2_ratio'] = df['pwr_5m'] / df['pwr_20m'] # High = Climber/Pursuiter

    # 5. Prepare Data for Clustering
    features = ['sprint_ratio', 'anaerobic_ratio', 'vo2_ratio']
    X = df[features]

    # Standardize features so the K-Means distance metric works correctly
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 6. Train K-Means (Unsupervised Learning)
    print("Training K-Means Clustering model (k=4)...")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)

    # 7. Identify which cluster is which
    # K-Means assigns random cluster numbers (0,1,2,3). We must map them scientifically.
    cluster_centers = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=features)
    cluster_centers['cluster'] = [0, 1, 2, 3]

    # Sort to identify profiles based on peak characteristics
    sprinter_id = cluster_centers.sort_values('sprint_ratio', ascending=False).iloc[0]['cluster']
    tt_id = cluster_centers.sort_values('sprint_ratio', ascending=True).iloc[0]['cluster']
    
    # Remaining two are Puncheur and Climber
    remaining = cluster_centers[~cluster_centers['cluster'].isin([sprinter_id, tt_id])]
    puncheur_id = remaining.sort_values('anaerobic_ratio', ascending=False).iloc[0]['cluster']
    climber_id = remaining.sort_values('vo2_ratio', ascending=False).iloc[-1]['cluster'] # The last one left

    # Map the IDs to string labels
    label_map = {
        sprinter_id: "Sprinter",
        puncheur_id: "Puncheur",
        climber_id: "Climber / All-Rounder",
        tt_id: "Time Trialist / Endurance"
    }

    # 8. Build a prediction wrapper to save
    # We save a dictionary containing the model, scaler, and the label mapping
    model_package = {
        'model': kmeans,
        'scaler': scaler,
        'label_map': label_map
    }

    pickle.dump(model_package, open('models/phenotype_model.pkl', 'wb'))
    print("Phenotype Model trained and saved as 'phenotype_model.pkl'")

if __name__ == "__main__":
    train_phenotype_model()