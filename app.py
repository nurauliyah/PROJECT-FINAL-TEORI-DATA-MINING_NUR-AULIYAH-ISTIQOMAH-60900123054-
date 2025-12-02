import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ============================
# LOAD DATASET FROM GITHUB
# ============================
url = "https://raw.githubusercontent.com/USERNAME/REPO/main/Metabolic.csv"
df = pd.read_csv(url)

st.title("Metabolic Health Clustering App")

st.write("### Dataset")
st.dataframe(df)

# ============================
# SCALING
# ============================
scaler = StandardScaler()
scaled = scaler.fit_transform(df)

# ============================
# CLUSTERING
# ============================
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(scaled)
df["cluster"] = clusters

st.write("### Hasil Clustering")
st.dataframe(df)

# ============================
# VISUALISASI PCA
# ============================
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled)

fig, ax = plt.subplots()
scatter = ax.scatter(pca_result[:, 0], pca_result[:, 1], c=clusters)
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title("Clustering Visualization (PCA)")
st.pyplot(fig)
