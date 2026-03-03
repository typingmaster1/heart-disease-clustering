# ---------------- app.py ----------------
import os
os.environ["OMP_NUM_THREADS"] = "2"

import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

# ---------------- Page Config ----------------
st.set_page_config(page_title="Heart Disease Clustering", layout="wide")
st.title("❤️ Heart Disease Risk Clustering")
st.write("Adaptive K-Means based patient grouping with risk scoring and visualization")

# ---------------- Load Saved Files ----------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))
X_scaled = pickle.load(open("X_scaled.pkl", "rb"))
cluster_labels = pickle.load(open("cluster_labels.pkl", "rb"))

# ---------------- Sidebar Input ----------------
st.sidebar.header("Patient Input Data")
input_data = []

for col in columns:
    val = st.sidebar.slider(col, min_value=0.0, max_value=300.0, value=1.0)
    input_data.append(val)

input_df = pd.DataFrame([input_data], columns=columns)
input_scaled = scaler.transform(input_df)

# ---------------- Prediction ----------------
if st.button("Predict Cluster"):

    cluster = model.predict(input_scaled)[0]

    # ---------------- Cluster Summary ----------------
    cluster_means = pd.DataFrame(X_scaled, columns=columns)
    cluster_means["Cluster"] = cluster_labels
    cluster_summary = cluster_means.groupby("Cluster").mean()

    risk_order = cluster_summary.mean(axis=1).sort_values(ascending=False).index.tolist()

    cluster_risk_mapping = {}
    if len(risk_order) >= 2:
        cluster_risk_mapping[risk_order[0]] = "HIGH"
        cluster_risk_mapping[risk_order[1]] = "LOW"

    risk_label = cluster_risk_mapping.get(cluster, "MEDIUM")

    if risk_label == "HIGH":
        st.error("⚠️ HIGH RISK: Patient shows high-risk heart disease pattern")
    elif risk_label == "LOW":
        st.success("✅ LOW RISK: Patient shows low-risk heart disease pattern")
    else:
        st.warning("⚠️ MEDIUM RISK")

    st.info(f"Model-assigned Cluster: {cluster} ({risk_label})")

    # ---------------- Distance & Risk Score ----------------
    centroid = model.cluster_centers_[cluster]
    distance = np.linalg.norm(input_scaled - centroid)

    cluster_points_scaled = X_scaled[cluster_labels == cluster]
    cluster_distances = np.linalg.norm(cluster_points_scaled - centroid, axis=1)

    max_distance_cluster = np.percentile(cluster_distances, 95)
    risk_score = np.clip(distance / max_distance_cluster * 100, 0, 100)

    if risk_label == "LOW":
        st.info(f"Confidence Score: {100 - risk_score:.1f}%")
    else:
        st.info(f"Risk Score: {risk_score:.1f}%")

    st.write(f"Distance to Cluster Centroid: {distance:.3f}")

    # ---------------- Feature Deviation ----------------
    feature_diff = input_scaled[0] - centroid
    st.subheader("Feature Deviation from Cluster Centroid")
    st.dataframe(pd.DataFrame(feature_diff, index=columns, columns=["Deviation"]))

    # ---------------- Outlier Detection ----------------
    if distance > max_distance_cluster:
        st.warning("⚠️ Patient data is unusual compared to cluster (potential outlier)")

    # ---------------- PCA Visualization ----------------
    st.subheader("PCA Visualization")

    pca = PCA(n_components=2)
    all_points = np.vstack([X_scaled, input_scaled])
    pca_points = pca.fit_transform(all_points)

    pca_train = pca_points[:-1]
    pca_patient = pca_points[-1]

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        pca_train[:, 0],
        pca_train[:, 1],
        c=cluster_labels,
        cmap="RdYlGn",
        alpha=0.5
    )

    ax.scatter(
        pca_patient[0],
        pca_patient[1],
        color="blue",
        s=150,
        edgecolor="black",
        label="Current Patient"
    )

    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.set_title("Patient vs Cluster Distribution")
    ax.legend()

    st.pyplot(fig)

    # ---------------- Centroids in PCA ----------------
    pca_centroids = pca.transform(model.cluster_centers_)

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.scatter(
        pca_centroids[:, 0],
        pca_centroids[:, 1],
        s=300
    )

    ax2.scatter(
        pca_patient[0],
        pca_patient[1],
        color="blue",
        s=150,
        edgecolor="black"
    )

    ax2.set_xlabel("PCA Component 1")
    ax2.set_ylabel("PCA Component 2")
    ax2.set_title("Cluster Centroids")

    st.pyplot(fig2)