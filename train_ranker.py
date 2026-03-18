import pandas as pd
import pickle
import os

ATHLETES_FILE = "./datasets/athletes.csv"

def build_ranker_data():
    print("Loading demographic data for Percentile Ranker...")
    
    if not os.path.exists(ATHLETES_FILE):
        print(f"ERROR: Could not find '{ATHLETES_FILE}'.")
        return

    # 1. Load Data
    df = pd.read_csv(ATHLETES_FILE)

    # 2. Clean Data
    # Drop rows missing crucial demographic or power data
    df = df.dropna(subset=['age', 'gender', 'weightkg', '20m_critical_power'])
    
    # Filter for realistic human values to remove garbage data
    df = df[(df['age'] >= 18) & (df['age'] <= 90)]
    df = df[(df['weightkg'] > 40) & (df['weightkg'] < 120)]
    df = df[df['20m_critical_power'] > 100]

    # 3. Calculate Core Metrics
    df['ftp'] = df['20m_critical_power'] * 0.95
    df['wkg'] = df['ftp'] / df['weightkg']

    # 4. Create Age Groups (Standard Cycling Demographics)
    bins = [17, 24, 34, 44, 54, 64, 99]
    labels = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=True)

    # 5. Extract only what we need to keep the file lightweight
    ranker_df = df[['gender', 'age_group', 'ftp', 'wkg']]

    print(f"Successfully processed {len(ranker_df)} rider profiles.")

    # 6. Save the DataFrame
    pickle.dump(ranker_df, open('models/ranker_data.pkl', 'wb'))
    print("Ranker data saved as 'ranker_data.pkl'")

if __name__ == "__main__":
    build_ranker_data()