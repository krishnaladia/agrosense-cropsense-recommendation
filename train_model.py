import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create folders to save the model and PPT charts
os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/Crop_recommendation.csv")
print("Dataset shape:", df.shape)

# 2. Separate inputs (X) and target crop (y)
X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = df["label"]

# Split into 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Test accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("\nModel Accuracy: {:.2f}%".format(acc * 100))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 5. Save Confusion Matrix chart for your PPT
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Crop Recommendation - Confusion Matrix")
plt.xlabel("Predicted Crop")
plt.ylabel("Actual Crop")
plt.tight_layout()
plt.savefig("assets/confusion_matrix.png", dpi=150)
plt.close()

# 6. Save Feature Importance chart for your PPT
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="#2e7d32")
plt.title("Feature Importance in Crop Prediction")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("assets/feature_importance.png", dpi=150)
plt.close()

# 7. Save the trained model
joblib.dump(model, "models/crop_model.pkl")
print("Done! Model saved in models/ and charts saved in assets/")