
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Sample customer dataset
data = {
    "Age": [22, 45, 30, 50, 35, 60, 28, 42, 55, 25],
    "MonthlyCharges": [500, 1200, 700, 1500, 800, 1800, 600, 1100, 1600, 550],
    "Tenure": [2, 36, 8, 48, 12, 60, 4, 30, 50, 3],
    "SupportCalls": [5, 1, 4, 0, 3, 0, 6, 2, 1, 5],
    "Churn": [1, 0, 1, 0, 0, 0, 1, 0, 0, 1]
}

df = pd.DataFrame(data)

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("CUSTOMER CHURN PREDICTION")
print("Model Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Predict for a new customer
new_customer = pd.DataFrame([{
    "Age": 29,
    "MonthlyCharges": 900,
    "Tenure": 3,
    "SupportCalls": 5
}])

result = model.predict(new_customer)[0]

if result == 1:
    print("Prediction: Customer is likely to leave.")
else:
    print("Prediction: Customer is likely to stay.")
