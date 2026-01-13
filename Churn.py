from dataclasses import replace

import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# =========================
# 1) LOAD DATA
# =========================
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# =========================
# 2) FEATURE / TARGET
# =========================
"""print(df.info())"""
df=df.drop(columns="customerID")

df["TotalCharges"]=df["TotalCharges"].replace(" ",pd.NA)
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"])
df.loc[df["TotalCharges"].isna(),"TotalCharges"]=0

df["Churn"]=df["Churn"].map({"No":0 ,"Yes":1}).astype(int)
print(df.columns)
categorical_cols = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]
df_encoded=pd.get_dummies(df,columns=categorical_cols,drop_first=True)

X=df_encoded.drop(columns=["Churn"])
Y=df["Churn"]
print(X.dtypes)
from sklearn.model_selection import train_test_split
X_train,X_test,Y_Train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)
from sklearn.linear_model import LogisticRegression
my_model=LogisticRegression(max_iter=10000)
my_model.fit(X_train,Y_Train)
Y_pred=my_model.predict(X_test)
Y_prob=my_model.predict_proba(X_test)[:,1]
print(confusion_matrix(Y_test,Y_pred))
print(classification_report(Y_test,Y_pred))
print("rou-auc",roc_auc_score(Y_test,Y_prob))
import numpy as np
from sklearn.metrics import precision_score, recall_score

thresholds = np.arange(0.2, 0.61, 0.05)

print("Threshold | Precision | Recall")
print("-" * 30)

for t in thresholds:
    Y_pred_tuned = (Y_prob >= t).astype(int)

    precision = precision_score(Y_test, Y_pred_tuned)
    recall = recall_score(Y_test, Y_pred_tuned)

    print(f"{t:.2f}      | {precision:.2f}     | {recall:.2f}")
final_threshold = 0.35
Y_pred_final = (Y_prob >= final_threshold).astype(int)
from sklearn.metrics import confusion_matrix, classification_report

print("FINAL MODEL (Threshold = 0.4)")
print(confusion_matrix(Y_test, Y_pred_final))
print(classification_report(Y_test, Y_pred_final))








