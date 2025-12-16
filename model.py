# knn_spaceship.py
import pandas as pd
import numpy as np
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv("data.csv")
print("Shape:", df.shape)
print("\nTarget distribution:\n", df["Transported"].value_counts(normalize=True))

cabin_split = df["Cabin"].str.split("/", expand=True)
if cabin_split.shape[1] == 3:
    df["CabinDeck"] = cabin_split[0]
    df["CabinNum"] = pd.to_numeric(cabin_split[1], errors="coerce")
    df["CabinSide"] = cabin_split[2]

if "PassengerId" in df.columns:
    df["GroupId"] = df["PassengerId"].str.split("_").str[0]

plots_dir = Path("plots")
plots_dir.mkdir(exist_ok=True)

plt.figure(figsize=(6,4))
sns.countplot(x="Transported", data=df)
plt.title("Target balance")
plt.tight_layout()
plt.savefig(plots_dir / "target_balance.png", dpi=150)
plt.close()

plt.figure(figsize=(6,4))
sns.histplot(data=df, x="Age", bins=30, hue="Transported", kde=True, stat="density")
plt.title("Age distribution by Transported")
plt.tight_layout()
plt.savefig(plots_dir / "age_by_transport.png", dpi=150)
plt.close()

print("\nMissing rate (top 10):\n", df.isnull().mean().sort_values(ascending=False).head(10))

y = df["Transported"]
X = df.drop(columns=["Transported", "Name"])

num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

k_values = [3,5,7,9,11,15,21]
weights = ["uniform", "distance"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
for k in k_values:
    for w in weights:
        model = Pipeline([
            ("prep", preprocess),
            ("knn", KNeighborsClassifier(n_neighbors=k, weights=w))
        ])
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        results.append((k, w, scores.mean(), scores.std()))

print("\nCV accuracy (mean ± std):")
for k,w,mean,std in results:
    print(f"k={k:2d}, weights={w:8s}: {mean:.4f} ± {std:.4f}")

best_k, best_w, _, _ = max(results, key=lambda x: x[2])
print("\nBest setting:", best_k, best_w)

final_model = Pipeline([
    ("prep", preprocess),
    ("knn", KNeighborsClassifier(n_neighbors=best_k, weights=best_w))
])
final_model.fit(X_train, y_train)
preds = final_model.predict(X_test)

print("\nHoldout metrics:")
print("Accuracy:", accuracy_score(y_test, preds))
print("F1:", f1_score(y_test, preds))
print("\nConfusion matrix:\n", confusion_matrix(y_test, preds))
print("\nClassification report:\n", classification_report(y_test, preds))
