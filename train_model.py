# ---------------- train_model.py ----------------
import os
os.environ["OMP_NUM_THREADS"] = "2"

import pandas as pd
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------- Load Dataset ----------------
df = pd.read_csv("heart_disease_uci.xls")

# Drop missing values
df = df.dropna()

# Keep numeric columns only
X = df.select_dtypes(include=['int64', 'float64'])

# ---------------- Scaling ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- Find Optimal K ----------------
K_range = range(2, 11)
silhouette_scores = {}

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    silhouette_scores[k] = silhouette_score(X_scaled, labels)

best_k = max(silhouette_scores, key=silhouette_scores.get)
print("Optimal Number of Clusters:", best_k)

# ---------------- Train Final Model ----------------
model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = model.fit_predict(X_scaled)

# ---------------- Save Artifacts ----------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("columns.pkl", "wb"))
pickle.dump(X_scaled, open("X_scaled.pkl", "wb"))
pickle.dump(cluster_labels, open("cluster_labels.pkl", "wb"))

print("✅ ALL FILES SAVED SUCCESSFULLY")