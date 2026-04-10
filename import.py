import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.switch_backend('TkAgg')  # Fix graph issue

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("===== CUSTOMER CHURN PREDICTION SYSTEM =====")

# Load dataset
file_path = "Telco-Customer-Churn.csv"

try:
    data = pd.read_csv(file_path)
    print("\n✅ Dataset Loaded Successfully!")
except Exception as e:
    print("\n❌ ERROR:", e)
    exit()

# Show data
print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Info:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

# Preprocessing
if 'customerID' in data.columns:
    data.drop('customerID', axis=1, inplace=True)

data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'].fillna(data['TotalCharges'].median(), inplace=True)

data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

data = pd.get_dummies(data, drop_first=True)

print("\n✅ Data Preprocessing Completed")

# Split
X = data.drop('Churn', axis=1)
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\n✅ Model Trained Successfully!")

# Prediction
y_pred = model.predict(X_test)

print("\nPredicted Values:", y_pred[:10])

# Accuracy
acc = accuracy_score(y_test, y_pred)
print("\n🎯 Accuracy:", round(acc * 100, 2), "%")

# Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Plot confusion matrix
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# Feature importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop Features:\n", importance.head(10))

# Plot feature importance
plt.figure()
sns.barplot(x='Importance', y='Feature', data=importance.head(10))
plt.title("Feature Importance")
plt.show()

# Sample prediction
sample = X.iloc[[0]]
pred = model.predict(sample)

print("\nSample Prediction:")
print("👉 CHURN" if pred[0] == 1 else "👉 STAY")

input("\nPress Enter to exit...")
