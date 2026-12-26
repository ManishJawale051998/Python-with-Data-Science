import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

df = pd.read_csv("Echecker_Data.csv")

print(df.head())
print(df.shape)

print(df.info())
print(df.isnull().sum())

grouped = df.groupby('EC_TRANS_ID', sort=False)

features_df = grouped.agg(
    VC_NO=('VC_NO', 'first'),
    STATION_ID=('STATION_ID', 'first'),
    CAB_NO=('CAB_NO', 'first'),

    TOTAL_TESTS=('TEST_STEP_NAME', 'count'),

    UNIQUE_TESTS=('TEST_STEP_NAME', 'nunique'),

    ANALOG_COUNT=('ANALOG_VALUE', 'count'),

    ANALOG_MEAN=('ANALOG_VALUE', 'mean'),
    ANALOG_MIN=('ANALOG_VALUE', 'min'),
    ANALOG_MAX=('ANALOG_VALUE', 'max'),
    ANALOG_STD=('ANALOG_VALUE', 'std'),

    INITIAL_MEAN=('INITIAL_VALUE', 'mean'),
    INITIAL_MIN=('INITIAL_VALUE', 'min'),
    INITIAL_MAX=('INITIAL_VALUE', 'max'),

    FINAL_MEAN=('FINAL_VALUE', 'mean'),
    FINAL_MIN=('FINAL_VALUE', 'min'),
    FINAL_MAX=('FINAL_VALUE', 'max')
)

print(features_df.head())
print(features_df.shape)

target_counts = df.groupby('EC_TRANS_ID')['OVERALL_RESULT'].nunique()

if (target_counts > 1).any():
    raise ValueError("Some transactions have inconsistent OVERALL_RESULT labels.")

y = df.groupby('EC_TRANS_ID')['OVERALL_RESULT'].first()

print(y.value_counts())

# Remove vehicle identifier from model features
X = features_df.drop(columns=['CAB_NO'])

# Target
y = y.loc[X.index]

# Save CAB_NO separately for splitting
groups = features_df['CAB_NO']

print("Features:", X.shape)
print("Target:", y.shape)

categorical_features = X.select_dtypes(
    include=['object']
).columns.tolist()

numeric_features = X.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

print("Categorical:", categorical_features)
print("Numerical:", numeric_features)

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),

    ('encoder', OneHotEncoder(
        handle_unknown='ignore'
    ))
])

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', categorical_transformer, categorical_features),

        ('num', numeric_transformer, numeric_features)
    ]
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training records:", X_train.shape)
print("Testing records:", X_test.shape)

rf_classifier = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

model = Pipeline(steps=[
    ('Preprocessor', preprocessor),

    ('Classifier', rf_classifier)
])

model.fit(X_train, y_train)

print("Model training completed!")

y_pred = model.predict(X_test)

print("Actual Results:")
print(y_test.values)

print("Predicted Results:")
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred,
    pos_label=-1,
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label=-1,
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label=-1,
    zero_division=0
)

print("Accuracy:", accuracy)
print("Balanced Accuracy:", balanced_accuracy)
print("NOK Precision:", precision)
print("NOK Recall:", recall)
print("NOK F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[-1, 1],
    target_names=['NOK', 'OK'],
    zero_division=0
))

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[-1, 1]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['NOK', 'OK']
)

disp.plot(cmap='Blues', values_format='d')

plt.title("ECOS Overall Result - Confusion Matrix")
plt.show()

rf_model = model.named_steps['Classifier']

feature_names = (
    model.named_steps['Preprocessor']
    .get_feature_names_out()
)

plt.figure(figsize=(24, 12))

plot_tree(
    rf_model.estimators_[0],
    feature_names=feature_names,
    class_names=['NOK', 'OK'],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Random Forest - First Decision Tree")
plt.show()

importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print(importance.head(15))

plt.figure(figsize=(10, 7))

plt.barh(
    importance['Feature'].head(15)[::-1],
    importance['Importance'].head(15)[::-1]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 15 Important Features - Random Forest")

plt.tight_layout()
plt.show()
new_vehicle = pd.DataFrame([{
    'VC_NO': '51476000012R40',
    'STATION_ID': 'HCFL 2',
    'TOTAL_TESTS': 45,
    'UNIQUE_TESTS': 45,
    'ANALOG_COUNT': 8,
    'ANALOG_MEAN': 1.5,
    'ANALOG_MIN': 0.5,
    'ANALOG_MAX': 3.0,
    'ANALOG_STD': 0.8,
    'INITIAL_MEAN': 0,
    'INITIAL_MIN': 0,
    'INITIAL_MAX': 0,
    'FINAL_MEAN': 0,
    'FINAL_MIN': 0,
    'FINAL_MAX': 0
}])

prediction = model.predict(new_vehicle)[0]

if prediction == 1:
    print("Overall Result: OK")
else:
    print("Overall Result: NOK")

