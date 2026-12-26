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
from sklearn.decomposition import PCA

df = load_and_clean_data()

pca_features = [
    "customer_age",
    "previous_orders",
    "total_spend_12m",
    "page_views_30d",
    "return_rate_6m"
]
target = "churned_90d"

X = df[pca_features]
y = df[target]

pca_data = df[pca_features].copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y,random_state=42)

pca_imputer = SimpleImputer(strategy='median')
X_train_imputed = pca_imputer.fit_transform(X_train)
X_test_imputed = pca_imputer.transform(X_test)

pca_scalar = StandardScaler()
X_train_scaled = pca_scalar.fit_transform(X_train_imputed)
X_test_scaled = pca_scalar.transform(X_test_imputed)


pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(X_train_imputed.shape)
print(X_train_pca.shape)

print("Explained Variance Ratio:", pca.explained_variance_ratio_)

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
print("Cumulative explained variance:", cumulative_variance)

pca_95 = PCA(n_components=0.95)
X_train_95 = pca_95.fit_transform(X_train_scaled)
X_test_95 = pca_95.transform(X_test_scaled)

print("Shape of transformed data (95% variance):",X_train_95.shape)
print("Explained variance ratio (95% variance):",pca_95.explained_variance_ratio_)

loadings =pd.DataFrame(pca.components_,columns=pca_features,index=["PC1","PC2"])
print("Loadings for PC1 and PC2:")
print(loadings)

pca_df = pd.DataFrame(data = X_train_pca, columns=["PC1","PC2"])

pca_df["churned_90d"] = y_train.values

plt.scatter(pca_df["PC1"],pca_df["PC2"],c=pca_df["churned_90d"],cmap="coolwarm",alpha=0.5)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Customer Data")
plt.show()
