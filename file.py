# CUSTOMER CHURN PREDICTION PROJECT
# Dataset: telco.csv
# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# LOAD DATA 
df = pd.read_csv("telco.csv")

# SHOW DATA
print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# HANDLE MISSING VALUES
# Numeric columns
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical columns
categorical_cols = df.select_dtypes(include=['object', 'string']).columns

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# TARGET COLUMN

target_column = "Churn Label"

# Check if target column exists
if target_column not in df.columns:
    print("\nERROR:")
    print(f"Column '{target_column}' not found.")
    print("\nAvailable Columns are:\n")
    print(df.columns)
    exit()

# ENCODE CATEGORICAL DATA
le = LabelEncoder()

for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# EDA - EXPLORATORY DATA ANALYSIS
# Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x=df[target_column])
plt.title("Churn Distribution")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Histograms
df.hist(figsize=(15,12))
plt.tight_layout()
plt.show()

# FEATURES & TARGET

X = df.drop(target_column, axis=1)
y = df[target_column]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# LOGISTIC REGRESSION

print("\n================================")
print("LOGISTIC REGRESSION")
print("================================")

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)

print("\nAccuracy:")
print(lr_accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, lr_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC Curve
lr_probs = lr_model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, lr_probs)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print("\nROC AUC Score:")
print(roc_auc_score(y_test, lr_probs))

# RANDOM FOREST

print("\n================================")
print("RANDOM FOREST")
print("================================")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nAccuracy:")
print(rf_accuracy)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# Confusion Matrix
cm_rf = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ROC Curve
rf_probs = rf_model.predict_proba(X_test)[:,1]

fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, rf_probs)

plt.figure(figsize=(6,5))
plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.show()

print("\nROC AUC Score:")
print(roc_auc_score(y_test, rf_probs))

# FEATURE IMPORTANCE

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Important Features:\n")
print(feature_importance.head(10))

# Plot Feature Importance
plt.figure(figsize=(10,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance.head(10)
)

plt.title("Top 10 Important Features")
plt.show()

# SAVE CLEANED DATA

df.to_csv("cleaned_telco.csv", index=False)

print("\n================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("================================")