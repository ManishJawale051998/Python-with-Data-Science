import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score
from data_preprocessing import load_and_clean_data

df = load_and_clean_data()

features = [
    "customer_age",
    "previous_orders",
    "total_spend_12m",
    "days_since_last_order",
    "support_tickets_6m",
    "return_rate_6m",
    "satisfaction_score",
    "page_views_30d"
]

target = "churned_90d"

X = df[features]
y = df[target]

print(y.value_counts())
print(X.value_counts(normalize = True))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

def evaluate_knn(k):

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=k,weights='distance'))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    print(f"\n{'='*50}")
    print(f"K VALUE = {k}")
    print(f"{'='*50}")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return {
        "K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc
    }


results = []

for k in range(1, 21):
    result = evaluate_knn(k)
    results.append(result)

results_df = pd.DataFrame(results)

print("\nModel Comparison")
print(results_df)