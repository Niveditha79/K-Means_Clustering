import os
import pickle
import json
import pandas as pd
from sklearn.metrics import silhouette_score

model_path = "models/kmeans_model.pkl"
scaler_path = "models/scaler.pkl"
meta_path = "models/metadata.json"
data_path = "data/Mall_Customers.csv"

# Validate requirements
if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
    print("Error: Missing model files. Run 'model_training.py' first.")
    exit()

# Load model, scaler, and feature metadata
with open(model_path, "rb") as f:
    kmeans = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

with open(meta_path, "r") as f:
    metadata = json.load(f)

features = metadata["features"]
df = pd.read_csv(data_path)

# Prepare dataset
X = df[features].dropna()
X_scaled = scaler.transform(X)
labels = kmeans.predict(X_scaled)

# Compute quality metrics
inertia = kmeans.inertia_
sil_score = silhouette_score(X_scaled, labels, random_state=42)

print("\n" + "="*45)
print("             MALL CUSTOMERS K-MEANS REPORT")
print("="*45)
print(f"Features:          {features}")
print(f"Total Samples:     {len(X_scaled)}")
print(f"Clusters (K):      {kmeans.n_clusters}")
print(f"Inertia Score:     {inertia:.2f}")
print(f"Silhouette Score:  {sil_score:.4f}")
print("\n--- Demographics & Feature Means by Segment ---")
df_eval = X.copy()
df_eval['Cluster'] = labels
print(df_eval.groupby('Cluster').mean())
print("="*45)