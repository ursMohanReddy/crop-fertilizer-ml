import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# 1. LOAD both files
df = pd.read_csv("data/Crop_recommendation_10k.csv")
real = pd.read_csv("data/Crop_recommendation.csv")

X = df[FEATURES]
y = df["label"]

# 2. SPLIT: 80% train, 20% test (stratify keeps every crop equally split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# 3. THE MODELS TO COMPARE
# StandardScaler puts all features on a similar scale (needed by KNN and Logistic Regression)
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

# 4. TRAIN each model and test it
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = acc
    print(f"{name:22s} accuracy: {acc * 100:.2f}%")

# 5. PICK THE BEST
best_name = max(results, key=results.get)
best_model = models[best_name]
print("\nBest model:", best_name)

# 6. HONEST TEST on the REAL 2200 rows (model never saw these)
real_pred = best_model.predict(real[FEATURES])
real_acc = accuracy_score(real["label"], real_pred)
print(f"Accuracy on REAL data (2200 rows): {real_acc * 100:.2f}%")
print("\nPer-crop report on real data:")
print(classification_report(real["label"], real_pred))

# 7. CHARTS
plt.figure(figsize=(8, 4))
plt.bar(list(results.keys()), [v * 100 for v in results.values()])
plt.ylabel("Accuracy (%)")
plt.title("Model comparison (test set)")
plt.xticks(rotation=20)
plt.ylim(80, 100)
plt.tight_layout()
plt.savefig("charts/model_comparison.png")
plt.close()

fig, ax = plt.subplots(figsize=(12, 12))
ConfusionMatrixDisplay.from_predictions(
    real["label"], real_pred, ax=ax, xticks_rotation=90, colorbar=False
)
plt.title("Confusion matrix on real data")
plt.tight_layout()
plt.savefig("charts/confusion_matrix_real.png")
plt.close()

# 8. SAVE the best model
joblib.dump(best_model, "models/crop_model.pkl")
print("\nSaved: models/crop_model.pkl")
