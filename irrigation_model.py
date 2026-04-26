#Import Packages
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import math
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print(train_df.head())

#target ordered encoding
target_encoding = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

train_df["Irrigation_Need_Encoded"] = train_df["Irrigation_Need"].map(target_encoding) #generate encoded target column


cat_cols = train_df.select_dtypes(include=["object"]).columns.drop("Irrigation_Need")
cat_cols = cat_cols.tolist()

num_cols = train_df.select_dtypes(include=["number"]).columns.drop("id")
num_cols = num_cols.tolist() #get numerical columns

#=========================
#Exploratory Data Analysis
#=========================

corr = train_df[num_cols].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Correlation Matrix")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

#higher correlated columns found
t_num_cols = ["Soil_Moisture", "Temperature_C", "Rainfall_mm", "Wind_Speed_kmh"]


for col in cat_cols:
    print("\n", col.upper())
    print(
        train_df.groupby(col)["Irrigation_Need"]
        .value_counts(normalize=True)
    )

#categories with higher distribution variance
t_cat_cols = ["Crop_Type", "Crop_Growth_Stage","Irrigation_Type", "Water_Source", "Mulching_Used"]

#===================
#Feature Enginnering
#===================

#Filter by relevant features

X_train = train_df[t_num_cols + t_cat_cols]
X_test = test_df[t_num_cols + t_cat_cols]

#Set target for prediction
target = "Irrigation_Need_Encoded"
y_train = train_df[target]

#Apply One Hot Encoding for categorical columns
X_train = pd.get_dummies(X_train, columns=t_cat_cols, drop_first=True)
X_test = pd.get_dummies(X_test, columns=t_cat_cols, drop_first=True)

X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

#==============
#Model Testing
#==============

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.5,
    random_state=42,
    stratify=y_train
)

xgb_model = XGBClassifier(
    n_estimators=100
)

xgb_model.fit(X_tr, y_tr)
val_pred = xgb_model.predict(X_val)

print("Accuracy:", accuracy_score(y_val, val_pred))
print(classification_report(y_val, val_pred))


#Predictions for Submission
xgb_model.fit(X_train, y_train)
y_test = xgb_model.predict(X_test)

inverse_target_encoding = {
        0 : "Low",
        1 : "Medium",
        2 : "High"
    }

submission = pd.DataFrame({
    "id": test_df["id"].values,
    "prediction": pd.Series(y_test).map(inverse_target_encoding)
})

submission.to_csv('submission.csv', index=False)