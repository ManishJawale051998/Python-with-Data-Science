import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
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
    "page_views_30d",
]

target = "churned_90d"

X = df[features]
y = df[target]

print(y.value_counts())
print(X.value_counts(normalize = True))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y,random_state=42)

rf_model = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("Classifier",RandomForestClassifier(n_estimators=200,max_depth=8,class_weight="balanced"))
])

rf_model.fit(X_train,y_train)

rf_prediction = rf_model.predict(X_test)

rf_probability = (rf_model.predict_proba(X_test)[:,1])

print("Accuracy: ", accuracy_score(y_test, rf_prediction))
print("Precisions: ", precision_score(y_test, rf_prediction))
print("Recall: ", recall_score(y_test, rf_prediction))
print("F1: ", f1_score(y_test, rf_prediction))
print("ROC-AUC: ", roc_auc_score(y_test, rf_probability))

print(confusion_matrix(y_test, rf_prediction))

reg_feature = [
    "previous_orders",
    "total_spend_12m",
    "page_views_30d",
    "days_since_last_order"
]

target = ["next_30d_spend"]

reg_df = df[reg_feature + target].dropna()

X = reg_df[reg_feature]
y = reg_df[target]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y, test_size=0.20)

rf_reg = RandomForestRegressor(n_estimators=200,max_depth=5, random_state=42)

rf_reg.fit(X_train_reg, y_train_reg)

tree_reg_prediction = rf_reg.predict(X_test_reg)

mae = mean_absolute_error(y_test_reg, tree_reg_prediction)
mse = mean_squared_error(y_test_reg, tree_reg_prediction)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_reg, tree_reg_prediction)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2  :", r2)

rf_classifier = rf_model.named_steps["Classifier"]

feature_importance = pd.Series(rf_classifier.feature_importances_, index=features)

print(feature_importance.sort_values(ascending=False))
