"""
BCS 404: Introduction to Data Science with Python - Project Work
Exploratory Data Analysis, Statistical Analysis and Machine Learning
on the Titanic dataset.

Author : Benjamin Baah (Index No. 01256165B)
Lecturer: Dr. Joseph Dadzie
Institution: Accra Technical University, Department of Computer Science

This script reproduces every result reported in the write-up. It is also the
source used to build the accompanying Jupyter notebook. Running it end to end
regenerates all figures in ../figures and prints all numeric results.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths and global plotting style
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "train.csv"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 11

results = {}  # collects numeric outputs for the report


def save(fig_name):
    plt.savefig(FIG / fig_name, dpi=150)
    plt.close()


# ============================================================================
# TASK 1: DATA ACQUISITION
# ============================================================================
print("=" * 70)
print("TASK 1: DATA ACQUISITION")
print("=" * 70)

df = pd.read_csv(DATA)

print("\nDataset dimensions (rows, columns):", df.shape)
print("\nColumn names:\n", list(df.columns))
print("\nFirst five observations:\n", df.head())
print("\nData types:\n", df.dtypes)

results["shape"] = list(df.shape)
results["columns"] = list(df.columns)
results["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
results["head"] = df.head().to_dict(orient="records")

# ============================================================================
# TASK 2: DATA CLEANING
# ============================================================================
print("\n" + "=" * 70)
print("TASK 2: DATA CLEANING")
print("=" * 70)

missing = df.isnull().sum()
missing_pct = (df.isnull().mean() * 100).round(2)
missing_tbl = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
missing_tbl = missing_tbl[missing_tbl["missing_count"] > 0]
print("\nMissing values before cleaning:\n", missing_tbl)
results["missing_before"] = missing_tbl.reset_index().rename(
    columns={"index": "column"}
).to_dict(orient="records")

# Duplicates
n_dup = int(df.duplicated().sum())
print("\nDuplicated rows detected:", n_dup)
results["duplicates"] = n_dup
df = df.drop_duplicates().reset_index(drop=True)

# --- Handle missing values ---
# Age: numeric, moderate missingness -> impute with median grouped by Pclass & Sex
age_before_na = int(df["Age"].isnull().sum())
df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(
    lambda s: s.fillna(s.median())
)
# any residual NA -> global median (safety)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked: categorical, very few missing -> mode
emb_mode = df["Embarked"].mode()[0]
emb_before_na = int(df["Embarked"].isnull().sum())
df["Embarked"] = df["Embarked"].fillna(emb_mode)

# Cabin: >75% missing -> drop the column (too sparse to impute reliably)
cabin_pct = float((df["Cabin"].isnull().mean() * 100).round(2))
df = df.drop(columns=["Cabin"])

results["age_imputed_count"] = age_before_na
results["embarked_imputed_count"] = emb_before_na
results["embarked_mode"] = emb_mode
results["cabin_missing_pct"] = cabin_pct

missing_after = df.isnull().sum()
print("\nMissing values after cleaning:\n", missing_after[missing_after > 0])
print("Remaining missing values total:", int(df.isnull().sum().sum()))
results["missing_after_total"] = int(df.isnull().sum().sum())
results["shape_after_clean"] = list(df.shape)

# ============================================================================
# TASK 3: DATA VISUALISATION
# ============================================================================
print("\n" + "=" * 70)
print("TASK 3: DATA VISUALISATION")
print("=" * 70)

# 1. Histogram of passenger ages
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True, color="#4C72B0")
plt.title("Distribution of Passenger Ages")
plt.xlabel("Age (years)")
plt.ylabel("Number of Passengers")
save("fig1_age_histogram.png")

# 2. Bar chart of passenger class distribution
plt.figure(figsize=(8, 5))
order = sorted(df["Pclass"].unique())
sns.countplot(x="Pclass", data=df, order=order, palette="viridis")
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class (1 = Upper, 2 = Middle, 3 = Lower)")
plt.ylabel("Number of Passengers")
save("fig2_pclass_bar.png")

# 3. Boxplot of Age by Passenger Class
plt.figure(figsize=(8, 5))
sns.boxplot(x="Pclass", y="Age", data=df, palette="Set2")
plt.title("Age Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Age (years)")
save("fig3_age_by_class_box.png")

# 4. Scatter plot of Age vs Fare
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="Age", y="Fare", hue="Survived", data=df, alpha=0.7, palette="coolwarm"
)
plt.title("Age versus Fare (coloured by Survival)")
plt.xlabel("Age (years)")
plt.ylabel("Fare (British Pounds)")
plt.legend(title="Survived", labels=["No (0)", "Yes (1)"])
save("fig4_age_fare_scatter.png")

# 5. Correlation heatmap
num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
corr = df[num_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap of Numerical Variables")
save("fig5_correlation_heatmap.png")

# 6. Pairplot of selected numerical variables
pair_cols = ["Age", "Fare", "Pclass", "Survived"]
pp = sns.pairplot(df[pair_cols], hue="Survived", palette="coolwarm",
                  corner=True, diag_kind="kde")
pp.figure.suptitle("Pairplot of Selected Numerical Variables", y=1.02)
pp.savefig(FIG / "fig6_pairplot.png", dpi=150, bbox_inches="tight")
plt.close("all")

print("Six figures saved to:", FIG)

# ============================================================================
# TASK 4: STATISTICAL ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("TASK 4: STATISTICAL ANALYSIS")
print("=" * 70)

# 1. Descriptive statistics
desc = df.describe(include="all")
desc_num = df.describe()
print("\nDescriptive statistics (numeric):\n", desc_num.round(2))
results["describe_numeric"] = desc_num.round(3).to_dict()

# 2. Frequency distributions
freq = {}
for col in ["Survived", "Pclass", "Sex", "Embarked"]:
    counts = df[col].value_counts().sort_index()
    pct = (df[col].value_counts(normalize=True).sort_index() * 100).round(2)
    freq[col] = {"counts": counts.to_dict(), "pct": pct.to_dict()}
    print(f"\nFrequency distribution - {col}:")
    print(pd.DataFrame({"count": counts, "pct": pct}))
results["frequency"] = freq
results["survival_rate_pct"] = round(float(df["Survived"].mean() * 100), 2)

# Survival by sex & class (used in discussion)
results["survival_by_sex"] = (
    df.groupby("Sex")["Survived"].mean().mul(100).round(2).to_dict()
)
results["survival_by_class"] = (
    df.groupby("Pclass")["Survived"].mean().mul(100).round(2).to_dict()
)

# 3. Correlation analysis + strongest positive / negative
corr_pairs = (
    corr.where(~np.eye(len(corr), dtype=bool))  # drop diagonal
    .stack()
    .reset_index()
)
corr_pairs.columns = ["var1", "var2", "corr"]
# de-duplicate mirror pairs
corr_pairs["key"] = corr_pairs.apply(
    lambda r: tuple(sorted([r["var1"], r["var2"]])), axis=1
)
corr_pairs = corr_pairs.drop_duplicates("key").drop(columns="key")

strongest_pos = corr_pairs.loc[corr_pairs["corr"].idxmax()]
strongest_neg = corr_pairs.loc[corr_pairs["corr"].idxmin()]

print("\nCorrelation matrix:\n", corr.round(3))
print(
    f"\nStrongest POSITIVE correlation: {strongest_pos['var1']} & "
    f"{strongest_pos['var2']} = {strongest_pos['corr']:.3f}"
)
print(
    f"Strongest NEGATIVE correlation: {strongest_neg['var1']} & "
    f"{strongest_neg['var2']} = {strongest_neg['corr']:.3f}"
)
results["corr_matrix"] = corr.round(3).to_dict()
results["strongest_positive"] = {
    "pair": [strongest_pos["var1"], strongest_pos["var2"]],
    "value": round(float(strongest_pos["corr"]), 3),
}
results["strongest_negative"] = {
    "pair": [strongest_neg["var1"], strongest_neg["var2"]],
    "value": round(float(strongest_neg["corr"]), 3),
}

# ============================================================================
# TASK 5: MACHINE LEARNING - LOGISTIC REGRESSION
# ============================================================================
print("\n" + "=" * 70)
print("TASK 5: MACHINE LEARNING (Logistic Regression)")
print("=" * 70)

ml = df.copy()
# Encode categorical predictors
ml["Sex"] = ml["Sex"].map({"male": 0, "female": 1})
ml = pd.get_dummies(ml, columns=["Embarked"], drop_first=True)

feature_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
feature_cols += [c for c in ml.columns if c.startswith("Embarked_")]

X = ml[feature_cols]
y = ml["Survived"]
results["features_used"] = feature_cols

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
results["train_size"] = int(X_train.shape[0])
results["test_size"] = int(X_test.shape[0])

# Scale for stable convergence
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
report_txt = classification_report(y_test, y_pred)

print("\nAccuracy:", round(acc, 4))
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report_txt)

results["accuracy"] = round(float(acc), 4)
results["confusion_matrix"] = cm.tolist()
results["classification_report"] = report

# Coefficients (odds interpretation) for discussion
coefs = pd.Series(model.coef_[0], index=feature_cols).sort_values()
print("\nModel coefficients (standardised):\n", coefs.round(3))
results["coefficients"] = coefs.round(4).to_dict()

# Confusion matrix figure
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred: Died", "Pred: Survived"],
            yticklabels=["Actual: Died", "Actual: Survived"])
plt.title(f"Confusion Matrix (Accuracy = {acc:.2%})")
plt.ylabel("Actual")
plt.xlabel("Predicted")
save("fig7_confusion_matrix.png")

# ============================================================================
# SAVE RESULTS + CLEANED DATA
# ============================================================================
with open(BASE / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
df.to_csv(BASE / "data" / "titanic_cleaned.csv", index=False)

print("\n" + "=" * 70)
print("All results saved to results.json; cleaned data to data/titanic_cleaned.csv")
print("=" * 70)
