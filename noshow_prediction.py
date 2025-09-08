# noshow_prediction.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load dataset
df = pd.read_csv("health.csv")

# 2. Quick check
print("\nFirst 5 rows:")
print(df.head())
print("\nInfo:")
print(df.info())
print("\nTarget distribution (No-show):")
print(df['No-show'].value_counts())

# 3. Data cleaning
df['ScheduledDay'] = pd.to_datetime(df['ScheduledDay'])
df['AppointmentDay'] = pd.to_datetime(df['AppointmentDay'])
df['waiting_days'] = (df['AppointmentDay'] - df['ScheduledDay']).dt.days

# Remove invalid ages
df = df[df['Age'] >= 0]

# Encode categorical
df['Gender'] = df['Gender'].map({'F':0, 'M':1})
df['No-show'] = df['No-show'].map({'No':0, 'Yes':1})  # target variable

# 4. Features & Target
X = df[['Age','Gender','Scholarship','Hipertension','Diabetes','Alcoholism',
        'SMS_received','waiting_days']]
y = df['No-show']

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Decision Tree
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 7. Predictions & Metrics
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8. Feature Importance
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
print("\nFeature Importances:")
print(feat_importances)

# Plot importance
feat_importances.sort_values().plot(kind='barh', figsize=(8,5))
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# 9. Save cleaned dataset for Power BI
df.to_csv("health_cleaned.csv", index=False)
print("\nCleaned dataset saved as health_cleaned.csv")
