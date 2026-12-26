import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score, confusion_matrix
from data_preprocessing import load_and_clean_data
from sklearn.svm import SVC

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

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,stratify=y)

svm_without_scaling = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", SVC(kernel="rbf", class_weight="balanced",probability=True,random_state=42))
])

svm_without_scaling.fit(X_train,y_train)

predictions_without_scaling = svm_without_scaling.predict(X_test)

probability_without_scaling = svm_without_scaling.predict_proba(X_test)[:,1]

print("Accuracy: ", accuracy_score(y_test, predictions_without_scaling))
print("Precisions: ", precision_score(y_test, predictions_without_scaling))
print("Recall: ", recall_score(y_test, predictions_without_scaling))
print("ROC-AUC: ", roc_auc_score(y_test, probability_without_scaling))

print(confusion_matrix(y_test, predictions_without_scaling))

svm_with_scaling = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("Scalar",StandardScaler()),
    ("Classifier", SVC(kernel="rbf", C=1.0,gamma = "scale", class_weight="balanced",probability=True,random_state=42))
])

svm_with_scaling.fit(X_train,y_train)

predictions_with_scaling = svm_with_scaling.predict(X_test)

probability_with_scaling = svm_with_scaling.predict_proba(X_test)[:,1]

print("Accuracy: ", accuracy_score(y_test, predictions_with_scaling))
print("Precisions: ", precision_score(y_test, predictions_with_scaling))
print("Recall: ", recall_score(y_test, predictions_with_scaling))
print("ROC-AUC: ", roc_auc_score(y_test, probability_with_scaling))

print(confusion_matrix(y_test, predictions_with_scaling))

decision_score = (svm_with_scaling.decision_function(X_test))
print(decision_score[:5])