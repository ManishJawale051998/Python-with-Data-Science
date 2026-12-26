
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from sklearn.ensemble import RandomForestClassifier


# 1. Load data
df = pd.read_csv("Echecker_Data.csv")


# 2. Input features
features = [
    'VC_NO',
    'STATION_ID',
    'TEST_STEP_NAME',
    'ANALOG_VALUE'
]

X = df[features]

# Target
y = df['TEST_RESULT']


# 3. Check target distribution
print("Target Distribution:")
print(y.value_counts())


# 4. Categorical columns
categorical = [
    'VC_NO',
    'STATION_ID',
    'TEST_STEP_NAME'
]

# Numerical columns
numeric = ['ANALOG_VALUE']


# 5. Preprocessing
preprocessor = ColumnTransformer([
    (
        "cat",
        OneHotEncoder(handle_unknown='ignore'),
        categorical
    ),
    (
        "num",
        SimpleImputer(strategy='median'),
        numeric
    )
])


# 6. Split data by transaction
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        X,
        y,
        groups=df['EC_TRANS_ID']
    )
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]


# 7. Random Forest Pipeline
model = Pipeline([
    ("preprocessor", preprocessor),

    ("Classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


# 8. Train model
model.fit(X_train, y_train)


# 9. Predictions
predictions = model.predict(X_test)


# 10. Evaluation
print("\nAccuracy:",
      accuracy_score(y_test, predictions))

print("Precision:",
      precision_score(
          y_test,
          predictions,
          average='weighted',
          zero_division=0
      ))

print("Recall:",
      recall_score(
          y_test,
          predictions,
          average='weighted',
          zero_division=0
      ))

print("F1 Score:",
      f1_score(
          y_test,
          predictions,
          average='weighted',
          zero_division=0
      ))


# 11. Classification Report
print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=['OK', 'NOK', 'NT'],
    zero_division=0
))


# 12. Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=['OK', 'NOK', 'NT']
)

print("\nConfusion Matrix:")
print(cm)


# 13. Visualize Confusion Matrix
plt.figure(figsize=(7, 5))

plt.imshow(cm, interpolation='nearest')
plt.title("EChecker Confusion Matrix")
plt.colorbar()

plt.xticks(
    range(3),
    ['OK', 'NOK', 'NT']
)

plt.yticks(
    range(3),
    ['OK', 'NOK', 'NT']
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")

for i in range(3):
    for j in range(3):
        plt.text(
            j, i, cm[i, j],
            ha='center',
            va='center'
        )

plt.tight_layout()
plt.show()


# 14. Extract Random Forest from Pipeline
rf_model = model.named_steps['Classifier']


# 15. Get transformed feature names
feature_names = (
    model.named_steps['preprocessor']
    .get_feature_names_out()
)


# 16. Visualize First Decision Tree
plt.figure(figsize=(25, 12))

plot_tree(
    rf_model.estimators_[0],
    feature_names=feature_names,
    class_names=[str(c) for c in rf_model.classes_],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Random Forest - First Decision Tree")
plt.show()


# 17. ROC-AUC
probability = model.predict_proba(X_test)

classes = rf_model.classes_

if len(classes) > 2 and len(np.unique(y_test)) == len(classes):

    print("\nROC-AUC:",
          roc_auc_score(
              y_test,
              probability,
              labels=classes,
              multi_class='ovr',
              average='weighted'
          ))

elif len(classes) == 2:

    print("\nROC-AUC:",
          roc_auc_score(
              (y_test == classes[1]).astype(int),
              probability[:, 1]
          ))

else:

    print(
        "\nROC-AUC cannot be calculated reliably: "
        "some classes are missing from the test set."
    )
