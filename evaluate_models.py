import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score, silhouette_score
import warnings
warnings.filterwarnings('ignore')

ACTIVITIES_FILE = "./datasets/activities.csv"
ATHLETES_FILE = "./datasets/athletes.csv"

def generate_evaluation_report():
    print("==================================================")
    print("   DATA SCIENCE MODEL EVALUATION REPORT")
    print("==================================================\n")

    # Load Data
    df_act = pd.read_csv(ACTIVITIES_FILE, nrows=50000)
    df_ath = pd.read_csv(ATHLETES_FILE, usecols=['id', 'weightkg'])
    if 'athlete_id' in df_act.columns: df_act.rename(columns={'athlete_id': 'id'}, inplace=True)
    df = pd.merge(df_act, df_ath, on='id', how='inner')

    # Mapping
    df['pwr_5s'] = df.get('1s_critical_power', df.get('15s_critical_power', 800))
    df['pwr_1m'] = df.get('1m_critical_power', df.get('2m_critical_power', df['pwr_5s'] * 0.5) * 1.2)
    df['pwr_5m'] = df.get('5m_critical_power', df['pwr_1m'] * 0.85)
    df['pwr_20m'] = df.get('20m_critical_power', df.get('average_power', 0))

    # --- 1. CATEGORY PREDICTOR (CLASSIFICATION) ---
    print("1. CATEGORY PREDICTOR (Bagging Classifier)")
    print("--------------------------------------------------")
    df_cat = df.dropna(subset=['pwr_20m', 'pwr_5s', 'weightkg'])
    df_cat = df_cat[(df_cat['weightkg'] > 40) & (df_cat['weightkg'] < 120) & (df_cat['pwr_20m'] > 100)]
    df_cat['ftp_watts'] = df_cat['pwr_20m'] * 0.95
    df_cat['vo2_max'] = ((df_cat['pwr_5m'] / df_cat['weightkg']) * 10.8) + 7 
    df_cat['wkg'] = df_cat['ftp_watts'] / df_cat['weightkg']

    def assign_category(wkg):
        if wkg >= 4.5: return 'Cat 1'
        elif wkg >= 3.9: return 'Cat 2'
        elif wkg >= 3.2: return 'Cat 3'
        elif wkg >= 2.5: return 'Cat 4'
        else: return 'Cat 5'
    df_cat['category'] = df_cat['wkg'].apply(assign_category)

    X_cat = df_cat[['weightkg', 'ftp_watts', 'vo2_max', 'pwr_5s', 'pwr_1m', 'pwr_5m']]
    y_cat = df_cat['category']
    
    # SPLIT: 80% Training, 20% Testing
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cat, y_cat, test_size=0.20, random_state=42)
    
    cat_model = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=42)
    cat_model.fit(X_train_c, y_train_c)
    y_pred_c = cat_model.predict(X_test_c)
    
    print(f"Test Set Size: {len(X_test_c)} samples")
    print(f"Overall Accuracy: {accuracy_score(y_test_c, y_pred_c) * 100:.2f}%\n")
    print("Detailed Classification Report (Precision & Recall):")
    print(classification_report(y_test_c, y_pred_c))


    # --- 2. RIDER PHENOTYPE (CLUSTERING) ---
    print("\n2. RIDER PHENOTYPE (K-Means Clustering)")
    print("--------------------------------------------------")
    df_pheno = df.dropna(subset=['pwr_20m', 'pwr_5s', 'pwr_1m', 'pwr_5m'])
    df_pheno = df_pheno[df_pheno['pwr_20m'] > 100]
    
    # Take a random sample of 5,000 for silhouette scoring (it is highly computationally expensive)
    df_pheno = df_pheno.sample(n=min(5000, len(df_pheno)), random_state=42)
    
    df_pheno['sprint_ratio'] = df_pheno['pwr_5s'] / df_pheno['pwr_20m']
    df_pheno['anaerobic_ratio'] = df_pheno['pwr_1m'] / df_pheno['pwr_20m']
    df_pheno['vo2_ratio'] = df_pheno['pwr_5m'] / df_pheno['pwr_20m']
    
    X_pheno = StandardScaler().fit_transform(df_pheno[['sprint_ratio', 'anaerobic_ratio', 'vo2_ratio']])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_pheno)
    
    # Calculate Silhouette Score
    sil_score = silhouette_score(X_pheno, kmeans.labels_)
    print(f"Sample Size Evaluated: {len(X_pheno)}")
    print(f"Silhouette Score: {sil_score:.3f}")
    print(f"Within-Cluster Sum of Squares (Inertia): {kmeans.inertia_:.2f}")


    # --- 3. PERCENTILE RANKER (STATISTICAL DISTRIBUTION) ---
    print("\n3. PERCENTILE RANKER (Empirical Distribution)")
    print("--------------------------------------------------")
    print("Methodology: Empirical Cumulative Distribution Function (eCDF)")
    print("Validation Strategy: Minimum Sample Size (Law of Large Numbers)")
    df_rank = df.dropna(subset=['age', 'gender', 'weightkg', '20m_critical_power'])
    df_rank = df_rank[(df_rank['age'] >= 18) & (df_rank['age'] <= 90) & (df_rank['weightkg'] > 40)]
    
    bins = [17, 24, 34, 44, 54, 64, 99]
    labels = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    df_rank['age_group'] = pd.cut(df_rank['age'], bins=bins, labels=labels, right=True)
    
    print("\nSample Size Integrity Check (N > 30 represents statistical significance):")
    demographics = df_rank.groupby(['gender', 'age_group']).size()
    for index, size in demographics.items():
        if size > 0:
            status = "PASS" if size >= 30 else "FAIL"
            print(f" - {index[0]} {index[1]}: N = {size} -> {status}")


    # --- 4. DIFFICULTY ESTIMATOR (REGRESSION) ---
    print("\n4. DIFFICULTY ESTIMATOR (Random Forest Regression)")
    print("--------------------------------------------------")
    df_reg = df.dropna(subset=['total_distance', 'elevation_gain', 'average_speed', 'pwr_20m'])
    df_reg = df_reg[(df_reg['total_distance'] > 10) & (df_reg['average_speed'] > 15) & (df_reg['pwr_20m'] > 100)]
    df_reg['ftp'] = df_reg['pwr_20m'] * 0.95
    
    X_reg = df_reg[['ftp', 'total_distance', 'elevation_gain']]
    y_reg = df_reg['average_speed']
    
    # SPLIT: 80% Training, 20% Testing
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.20, random_state=42)
    
    reg_model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    reg_model.fit(X_train_r, y_train_r)
    y_pred_r = reg_model.predict(X_test_r)
    
    mae = mean_absolute_error(y_test_r, y_pred_r)
    r2 = r2_score(y_test_r, y_pred_r)
    
    print(f"Test Set Size: {len(X_test_r)} actual rides")
    print(f"R-Squared (R²): {r2:.3f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} km/h")
    print(f"Interpretation: On unseen data, the model predicts the average speed within {mae:.2f} km/h of reality.")
    print("==================================================")

if __name__ == "__main__":
    generate_evaluation_report()