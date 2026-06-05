import os
import pickle
import json
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

data_path = "data/Mall_Customers.csv"

# Verify file exists
if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"Missing '{data_path}'. Please ensure your file is saved "
        "exactly as 'data/Mall_Customers.csv' before running this script."
    )

# 1. Load your dataset
df = pd.read_csv(data_path)

# 2. Select variables for customer segmentation
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].dropna()

# 3. Scale continuous variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit K-Means (5 clusters)
n_clusters = 5
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
kmeans.fit(X_scaled)

# 5. Save model and scaler objects
with open("models/kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Store feature list configuration
with open("models/metadata.json", "w") as f:
    json.dump({"features": features}, f)

print("Training finished.")
print("Model, scaler, and metadata saved under the 'models/' directory.")