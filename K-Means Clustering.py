import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score, confusion_matrix
from data_preprocessing import load_and_clean_data
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

df = load_and_clean_data()

cluster_features = [
    "previous_orders",
    "total_spend_12m",
    "page_views_30d",
    "satisfaction_score"]

cluster_imputer = SimpleImputer(strategy="median")

cluster_imputed = cluster_imputer.fit_transform(df[cluster_features])

cluster_scalar = StandardScaler()
cluster_scaled = cluster_scalar.fit_transform(cluster_imputed)

inertia = []

for k in range(1,11):
    model = KMeans(n_clusters=k, random_state=7,n_init=10)
    model.fit(cluster_scaled)
    inertia.append(model.inertia_)

print(inertia)

plt.plot(range(1,11),inertia,marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal k")
#plt.show()

for k in range(2,11):
    model = KMeans(n_clusters=k, random_state=7,n_init=10)
    labels = model.fit_predict(cluster_scaled)
    score = silhouette_score(cluster_scaled,labels)

    print(k,round(score,3))

kmeans = KMeans(n_clusters=3,random_state=42,n_init=10)
clusters = kmeans.fit_predict(cluster_scaled)

df["customer_cluster"] = clusters

print(df["customer_cluster"].value_counts().sort_index())

cluster_summary = [df.groupby("customer_cluster")[cluster_features].mean().round(2)]

print(cluster_summary)

linkage = linkage(cluster_scaled,method="ward")

plt.figure(figsize=(12,6))

dendrogram(linkage)

plt.title("Heirarchical Clustering Dendogram")
plt.xlabel("Customers")
plt.ylabel("Distance")

#plt.show()

hierarchical = (AgglomerativeClustering(n_clusters=3))

labels = (hierarchical.fit_predict(cluster_scaled))

df["hierarchical_cluster"] = labels

print(df["hierarchical_cluster"].value_counts().sort_index())