import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import logistic
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score, confusion_matrix

df_raw = pd.read_csv("./data_science_master_course_dataset.csv")
print(df_raw.shape)

print(df_raw.head())
print(df_raw.columns.to_list())
print(df_raw.info())

print(df_raw.duplicated().sum())
df = df_raw.drop_duplicates().copy()
print(df.shape)

missing = df.isnull().sum().sort_values(ascending=False)
print(missing.head())

invalid_age = df[(df['customer_age'] < 18) | (df['customer_age'] > 100)]
print(invalid_age[['customer_id','customer_age']])
df.loc[(df['customer_age'] < 18) | (df['customer_age'] > 100), 'customer_age'] = np.nan

invalid_shipping = df['shipping_days'] <= 0
print(invalid_shipping.sum())
df.loc[invalid_shipping, 'shipping_days'] = np.nan

invalid_discount = (df['discount_pct'] < 0) | (df['discount_pct'] > 100)
print(invalid_discount.sum())
df.loc[invalid_discount, 'discount_pct'] = np.nan

print(df['city'].value_counts())

df['city'] = df['city'].astype('string').str.strip().str.title()
print(df['city'].value_counts())

df['membership_tier'] = df['membership_tier'].astype('string').str.strip().str.title()
print(df['membership_tier'].value_counts())

df['payment_method'] = df['payment_method'].astype('string').str.strip().str.replace('_',' ').str.title()
print(df['payment_method'].value_counts())

df['product_category'] = df['product_category'].astype('string').str.strip().str.title()
print(df['product_category'].value_counts())

columns = ['total_spend_12m','annual_income','previous_orders','satisfaction_score']
plt.hist(df['total_spend_12m'],bins=20)
plt.xlabel('Total Spend 12 Months')
plt.ylabel('Customers')
plt.title('Distribution of Total Spend 12 Months')
#plt.show()

print(df['total_spend_12m'].skew())

spend_range = df['total_spend_12m'].max() - df['total_spend_12m'].min()
print(round(spend_range,2))

variance = df['total_spend_12m'].var()
print(round(variance,2))

a = df.iloc[0]
b = df.iloc[1]

eucledian_distance = np.sqrt((a['customer_age'] - b['customer_age'])**2 + (a['previous_orders'] - b['previous_orders'])**2)
print(round(eucledian_distance,2))

distance_features = ['customer_age','previous_orders','total_spend_12m']
X_distance = df[distance_features]
imputer = SimpleImputer(strategy='mean')
X_distance_imputed = imputer.fit_transform(X_distance)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_distance_imputed)
scaled_distance = np.linalg.norm(X_scaled[0] - X_scaled[1])
print(round(scaled_distance,2))

sample = df.sample(n=500,random_state=42)
print(round(df['total_spend_12m'].mean(),2))
print(round(sample['total_spend_12m'].mean(),2))
sample_mean = round(sample['total_spend_12m'].mean(),2)
sample_spend = sample['total_spend_12m'].dropna()
standard_error = stats.sem(sample_spend)
ci = stats.t.interval(confidence = 0.95, df = len(sample_spend) - 1, loc = sample_mean, scale = standard_error)
print(round(ci[0], 2), (round(ci[1], 2)))

Pune = df.loc[df['city'] == 'Pune', 'total_spend_12m'].dropna()
Mumbai = df.loc[df['city'] == 'Mumbai', 'total_spend_12m'].dropna()
print('Pune: ',round(Pune.mean(),2))
print('Mumbai: ',round(Mumbai.mean(),2))

t_stat, p_value = stats.ttest_ind(Pune, Mumbai,equal_var = False)
print(round(t_stat,2),round(p_value,2))

features = [
    "customer_age",
    "previous_orders",
    "total_spend_12m",
    "days_since_last_order",
    "support_tickets_6m",
    "return_rate_6m",
    "satisfaction_score",
    "page_views_30d",
    "next_30d_spend",
]
target = "churned_90d"

x = df[features]
y = df[target]

print(y.value_counts())
print(x.value_counts(normalize = True))

X_train, X_test, Y_train, Y_test = train_test_split(
    x, y, test_size=0.20, random_state=42, stratify=y
)

print("Training Observation = ", len(X_train))
print("Testing Observation = ", len(X_test))

model = Pipeline([
  ('imputer' , SimpleImputer(strategy='median')),
  ('scaler' , StandardScaler()),
  ('classifier' , LogisticRegression(max_iter=1000)),
])
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
probability = model.predict_proba(X_test)[:,1]
print(probability[:5])

print('Accuracy: ', accuracy_score(Y_test, predictions))
print('Precision: ', precision_score(Y_test, predictions))
print('Recall: ', recall_score(Y_test, predictions))
print('F1: ', f1_score(Y_test, predictions))
print('ROC-AUC: ', roc_auc_score(Y_test, probability))
print(confusion_matrix(Y_test, predictions))

baseline_predictions = np.zeros(len(Y_test))
print(accuracy_score(baseline_predictions, Y_test))

balanced_model = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]
)
balanced_model.fit(X_train, Y_train)
balanced_predictions = balanced_model.predict(X_test)
balanced_probability = balanced_model.predict_proba(X_test)[:,1]

print("Balanced Accuracy: ",accuracy_score(Y_test,balanced_predictions))
print("Balanced Precision: ", precision_score(Y_test,balanced_predictions))
print("Balanced Recall: ", recall_score(Y_test,balanced_predictions))
print("Balanced F1: ", f1_score(Y_test,balanced_predictions))
print("Balanced ROC-AUC: ", roc_auc_score(Y_test, probability))
print(confusion_matrix(Y_test,balanced_predictions))

print("\n------ FINAL MODEL COMPARISON ------")

print("Normal Model")
print("Accuracy:", round(accuracy_score(Y_test, predictions), 3))

print("Recall:", round(recall_score(Y_test, predictions), 3))

print("ROC-AUC:", round(roc_auc_score(Y_test, probability), 3))


print("\nBalanced Model")

print("Accuracy:", round(accuracy_score(Y_test, balanced_predictions), 3))

print("Recall:", round(recall_score(Y_test, balanced_predictions), 3))

print("ROC-AUC:", round(roc_auc_score(Y_test, balanced_probability), 3))

customer_predictions = df.loc[X_test.index,["customer_id",*features]]
customer_predictions["actual_churn"] = Y_test.values

customer_predictions["predicted_churn"] = balanced_predictions
customer_predictions["churn_probablity"] = balanced_probability
print(customer_predictions.sort_values("churn_probablity", ascending=False).head(20))
classifier = (balanced_model.named_steps["classifier"])

coefficients = pd.Series(classifier.coef_[0], index=features)

print(coefficients.sort_values(ascending=False))

customer_index = customer_predictions.loc[
    customer_predictions["customer_id"] == "CUST02379"
].index[0]

one_customer = X_test.loc[[customer_index]]

customer_imputer = balanced_model.named_steps["imputer"]
customer_scaler = balanced_model.named_steps["scaler"]
customer_imputed = customer_imputer.transform(one_customer)
customer_scaled = customer_scaler.transform(customer_imputed)[0]
contributions = customer_scaled * classifier.coef_[0]

explaination = pd.DataFrame(
    {
        "Feature": features,
        "Original_Value": one_customer.iloc[0].values,
        "Coefficient": classifier.coef_[0],
        "Contributions": contributions,
    }
)

print(explaination.round(3))

similarity_features = [
    "customer_age", "previous_orders", "total_spend_12m"
]

similarity_data = df[similarity_features].copy()

similarity_imputer = SimpleImputer(strategy="median")
similarity_imputed = (similarity_imputer.fit_transform(similarity_data))

similarity_scaler = StandardScaler()

similarity_scaled = (similarity_scaler.fit_transform(similarity_imputed))

# CUST02292

target_position = (df.index.get_loc(df[df["customer_id"] == "CUST02292"].index[0]))

distances = np.linalg.norm(similarity_scaled - similarity_scaled[target_position], axis=1)

similar_customers = df[
    [
        "customer_id", "customer_age", "previous_orders", "total_spend_12m"
    ]
].copy()

similar_customers["distance"] = distances

similar_customers = (similar_customers[similar_customers["customer_id"] != "CUST02292" ].sort_values("distance") )

print(similar_customers.head(5))


# Risk value = Churn Probality * historical customer value

customer_predictions["risk_value_score"] = (customer_predictions["churn_probablity"] * customer_predictions["total_spend_12m"])

priority_customers = (customer_predictions.sort_values("risk_value_score", ascending=False))

print(priority_customers[
    ["customer_id", "total_spend_12m", "churn_probablity", "risk_value_score"]
].head(10))

correct_churners = customer_predictions[
    (customer_predictions["actual_churn"] == 1) &
    (customer_predictions["predicted_churn"] == 1)
]

saved_revenue = correct_churners["next_30d_spend"].sum()

print("Saved Revenue:", saved_revenue)

cap_df = pd.DataFrame({
    "Actual": Y_test.to_numpy(),
    "Probability":probability
})

print(cap_df.head())
cap_df = cap_df.sort_values("Probability",ascending=False).reset_index(drop=True)
print(cap_df.head(10))

cap_df["Cumulative_Churners"] = cap_df["Actual"].cumsum()
print(cap_df.head())

total_customers = len(cap_df)
cap_df["Customer_Percent"] = np.arange(1,total_customers + 1)/total_customers * 100

total_churners = cap_df["Actual"].sum()
print(total_churners)
y = cap_df["Cumulative_Churners_percent"] = cap_df["Cumulative_Churners"]/total_churners
print(y)

model_x = np.insert(cap_df["Customer_Percent"], 0, 0)

model_y = np.insert(cap_df["Cumulative_Churners_percent"], 0, 0)

random_x = np.array([0,1])
random_y = np.array([0,1])

positive_rate = total_churners/total_customers

perfect_x = np.array([0,positive_rate,1])
perfect_y = np.array([0,1,1])

plt.figure(figsize=(10,6))

plt.plot(random_x, random_y, color="red",linestyle="--",label="Random Model")

plt.plot(model_x, model_y, color="blue",label="Logistic Regression Model")

plt.plot(perfect_x, perfect_y, color="green",linestyle="-.",label="Perfect Model")

plt.title("Cumulative Accuracy Profile (CAP) Curve")
plt.xlabel("Cumulative % of Customers")
plt.ylabel("Cumulative % of Churners")
plt.grid()
#plt.show()

def cap_capture(
        percentage
):
    num_of_customers = int(total_customers * percentage)
    selected_customers = cap_df.head(num_of_customers)
    captured_churners = selected_customers["Actual"].sum()
    churner_rate = captured_churners/total_customers
    return (
        num_of_customers,
        captured_churners,
        churner_rate
    )

for percentage in [0.1,0.2,0.3,0.4,0.5]:
    number_of_customers,churners_captured,churner_rate = cap_capture(percentage)
    print(
        f"Top Percentage: {percentage*100:.0f}%,"
        f"Number of Customers: {number_of_customers:},"
        f"Churners Captured: {churners_captured:},"
        f"Churner Rate: {round(churner_rate * 100,2)}%"
    )