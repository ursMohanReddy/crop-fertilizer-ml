import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/Crop_recommendation_10k.csv")

print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nSummary statistics:")
print(df.describe())

print("\nExamples per crop:")
print(df["label"].value_counts())

os.makedirs("charts", exist_ok=True)
features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

df[features].hist(figsize=(12, 8), bins=30)
plt.suptitle("Distribution of each feature")
plt.tight_layout()
plt.savefig("charts/feature_distributions.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation between features")
plt.tight_layout()
plt.savefig("charts/correlation_heatmap.png")
plt.close()

df.groupby("label")[["N", "P", "K"]].mean().plot(kind="bar", figsize=(12, 6))
plt.title("Average N, P, K for each crop")
plt.ylabel("Average value")
plt.tight_layout()
plt.savefig("charts/npk_per_crop.png")
plt.close()

print("\nDone! Charts saved in the 'charts' folder.")
