import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("crop_data.csv")   # Kaggle Crop Recommendation dataset

X = data.drop("label", axis=1)
y = data["label"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print("Accuracy :", accuracy_score(y_test, pred))

# Save model
pickle.dump(model, open("crop_model.pkl", "wb"))
print("crop_model.pkl Saved Successfully 🎉")
