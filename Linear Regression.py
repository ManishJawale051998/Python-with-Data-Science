import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from data_preprocessing import load_and_clean_data

df = load_and_clean_data()

features = [
    "previous_orders",
    "days_since_last_order",
    "page_views_30d",
    "avg_order_value_6m"
]
target = "next_30d_spend"

reg_df = df[features + [target]].dropna()
X = reg_df[features]
y = reg_df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("Training Observation = ", len(X_train))
print("Testing Observation = ", len(X_test))

model = Pipeline([
  ('imputer' , SimpleImputer(strategy='median')),
  ('scaler' , StandardScaler()),
  ('classifier' , LinearRegression()),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions[:5].round(2))

comparision = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print(comparision.head())

log_reg = model.named_steps["classifier"]

# Now you can get the intercept
print("Intercept:", log_reg.intercept_)
print("Coefficients:", log_reg.coef_)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("On Average prediction differs from actual future spending - MAE: ", mae)
print("MSE: ", mse)
print("Error to approximately original value - RMSE: ", rmse)
print("R2: " ,r2)

plt.scatter(y_test, predictions)

plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")

plt.title("Actual VS Predicted")
