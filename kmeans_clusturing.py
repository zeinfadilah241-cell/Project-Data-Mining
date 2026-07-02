# ============================================================
# PROJECT DATA MINING - K-MEANS CLUSTERING
# Dataset : student_performance_clean.xlsx
# ============================================================

# =========================
# 1. Import Library
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Mengatur tampilan grafik
sns.set(style="whitegrid")

# =========================
# 2. Membaca Dataset
# =========================
print("Membaca dataset...")

df = pd.read_excel("student_performance_clean.xlsx")

print("\n5 Data Pertama")
print(df.head())

print("\nInformasi Dataset")
print(df.info())

# =========================
# 3. Memilih Fitur
# =========================
# Fitur yang digunakan untuk proses clustering
features = [
    "Age",
    "Study_Hours",
    "Attendance",
    "Assignment",
    "Exam_Score"
]

X = df[features]

# =========================
# 4. Standardisasi Data
# =========================
# StandardScaler digunakan agar seluruh fitur
# memiliki skala yang sama.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nStandardisasi selesai.")

# =========================
# 5. Elbow Method
# =========================
# Digunakan untuk menentukan jumlah cluster terbaik.

inertia = []
K = range(1, 11)

for k in K:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(X_scaled)
    inertia.append(model.inertia_)

# Membuat grafik Elbow Method
plt.figure(figsize=(8,5))
plt.plot(K, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.grid(True)

# Simpan gambar
plt.savefig("elbow_method.png", dpi=300)
plt.show()

# =========================
# 6. K-Means Clustering
# =========================
# Ganti nilai n_clusters sesuai hasil Elbow.
# Misalnya dipilih 3 cluster.

k = 3

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

cluster = kmeans.fit_predict(X_scaled)

# Menambahkan hasil cluster ke dataset
df["Cluster"] = cluster

print("\nProses clustering selesai.")

# =========================
# 7. Silhouette Score
# =========================
score = silhouette_score(X_scaled, cluster)

print("\nSilhouette Score :", round(score, 4))

# =========================
# 8. Jumlah Anggota Cluster
# =========================
print("\nJumlah Anggota Setiap Cluster")

cluster_count = df["Cluster"].value_counts().sort_index()

print(cluster_count)

# =========================
# 9. Scatter Plot
# =========================
# Visualisasi menggunakan dua fitur:
# Study_Hours dan Exam_Score

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x="Study_Hours",
    y="Exam_Score",
    hue="Cluster",
    palette="Set1",
    s=80
)

plt.title("Hasil Clustering K-Means")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.legend(title="Cluster")

# Simpan gambar
plt.savefig("scatter_cluster.png", dpi=300)

plt.show()

# =========================
# 10. Menyimpan Hasil ke Excel
# =========================
df.to_excel(
    "hasil_clustering.xlsx",
    index=False
)

print("\n===================================")
print("Proses selesai.")
print("File berhasil disimpan:")
print("1. hasil_clustering.xlsx")
print("2. elbow_method.png")
print("3. scatter_cluster.png")
print("===================================")