import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer

def load_and_clean_data():
    df = pd.read_csv("./data_science_master_course_dataset.csv")
    print(df.shape)

    print(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    print(df.shape)
    missing = df.isnull().sum().sort_values(ascending=False)
    print(missing.head(10))
    invalid_age = df[(df["customer_age"] < 18) | (df["customer_age"] > 100)]
    print(invalid_age[["customer_age", "customer_id"]])
    df.loc[(df["customer_age"] < 18) | (df["customer_age"] > 100), "customer_age"] = np.nan

    invalid_shipping = df["shipping_days"] <= 0
    print(invalid_shipping.sum())
    df.loc[invalid_shipping, 'shipping_days'] = np.nan

    #df.loc[df["shipping_days"] <= 0, "shipping_days"] = np.nan
    invalid_discount = (df["discount_pct"] < 0) | (df["discount_pct"] > 100)
    print(invalid_discount.sum())
    df.loc[invalid_discount, 'discount_pct'] = np.nan

    df["city"] = df["city"].astype("string").str.strip().str.title()
    print(df["city"].value_counts())

    df["membership_tier"] = df["membership_tier"].astype("string").str.strip().str.title()
    print(df["membership_tier"].value_counts())

    df["payment_method"] = (
        df["payment_method"]
        .astype("string")
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    print(df["payment_method"].value_counts())

    df["product_category"] = df["product_category"].astype("string").str.strip().str.title()

    print(df["product_category"].value_counts())

    columns = ["total_spend_12m", "annual_income", "previous_orders", "satisfaction_score"]

    print(df[columns].describe().round(2))
    plt.hist(df["total_spend_12m"], bins=20)
    plt.xlabel("Total Spend (12 Months)")
    plt.ylabel("Customers")
    plt.title("Customer Spending Distribution of Total Spend 12m")
    # plt.show()

    return df