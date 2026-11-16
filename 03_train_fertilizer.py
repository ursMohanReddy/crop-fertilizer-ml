import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

NUM = ["Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]
CAT = ["Soil Type", "Crop Type"]
TARGET = "Fertilizer Name"

# 1. LOAD (the real file has a trailing space in "Humidity ", so we strip names)
df = pd.read_csv("data/Fertilizer_Prediction_10k.csv")
real = pd.read_csv("data/Fertilizer_Prediction.csv")
df.columns = [c.strip() for c in df.columns]
real.columns = [c.strip() for c in real.columns]

X = df[NUM + CAT]
y = df[TARGET]

# 2. SPLIT 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# 3. PREPROCESSING: scale numbers, one-hot encode text columns
def make_pre(scale):
    num_part = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num_part, NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])

models = {
    "Logistic Regression": Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(max_iter=3000))]),
    "Decision Tree": Pipeline([("pre", make_pre(False)), ("clf", DecisionTreeClassifier(random_state=42))]),
    "KNN": Pipeline([("pre", make_pre(True)), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    "Naive Bayes": Pipeline([("pre", make_pre(True)), ("clf", GaussianNB())]),
    "Random Forest": Pipeline([("pre", make_pre(False)), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
}

# 4. TRAIN and test each model
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = acc
    print(f"{name:22s} accuracy: {acc * 100:.2f}%")

# 5. BEST MODEL
best_name = max(results, key=results.get)
best_model = models[best_name]
print("\nBest model:", best_name)

# 6. HONEST TEST on the 99 REAL rows
real_pred = best_model.predict(real[NUM + CAT])
real_acc = accuracy_score(real[TARGET], real_pred)
print(f"Accuracy on REAL data (99 rows): {real_acc * 100:.2f}%")
print("\nPer-fertilizer report on real data:")
print(classification_report(real[TARGET], real_pred, zero_division=0))

# 7. CHARTS
plt.figure(figsize=(8, 4))
plt.bar(list(results.keys()), [v * 100 for v in results.values()])
plt.ylabel("Accuracy (%)")
plt.title("Fertilizer model comparison (test set)")
plt.xticks(rotation=20)
plt.ylim(50, 101)
plt.tight_layout()
plt.savefig("charts/fertilizer_model_comparison.png")
plt.close()

fig, ax = plt.subplots(figsize=(7, 7))
ConfusionMatrixDisplay.from_predictions(real[TARGET], real_pred, ax=ax, xticks_rotation=45, colorbar=False)
plt.title("Fertilizer confusion matrix on real data")
plt.tight_layout()
plt.savefig("charts/fertilizer_confusion_matrix.png")
plt.close()

# 8. SAVE
joblib.dump(best_model, "models/fertilizer_model.pkl")
print("\nSaved: models/fertilizer_model.pkl")
