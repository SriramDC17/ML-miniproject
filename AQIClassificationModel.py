# =========================================
# Q1: IMPORTS + DATASET LOADING
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("station_day.csv")

print("Shape of dataset:", df.shape)
print(df.head())


# =========================================
# Q1: TARGET VARIABLE (USE EXISTING)
# =========================================

# Drop rows where target is missing
df = df.dropna(subset=['AQI_Bucket'])

# Target variable
y = df['AQI_Bucket']


# =========================================
# Q2: DATA PREPROCESSING
# =========================================

# 1. Handle missing values
df = df.ffill()

# 2. Keep only numeric columns for features
X = df.select_dtypes(include=[np.number])

# Remove AQI (since it directly determines category)
X = X.drop(columns=['AQI'], errors='ignore')

print("Feature shape:", X.shape)


# =========================================
# Q2: FEATURE SCALING
# =========================================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =========================================
# Q2: VISUALIZATION
# =========================================

# AQI Category distribution
plt.figure()
sns.countplot(x=y)
plt.title("AQI Category Distribution")
plt.xticks(rotation=45)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,8))
sns.heatmap(pd.DataFrame(X).corr(), cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()


# =========================================
# Q3: MODEL TRAINING (Single Model - Random Forest)
# =========================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier()

# Training
model.fit(X_train, y_train)


# =========================================
# Q4: PERFORMANCE EVALUATION
# =========================================

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))


# =========================================
# Q5: FINAL PREDICTION
# =========================================

# Example prediction
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)

print("\nSample Prediction:", prediction[0])
