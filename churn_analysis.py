# %% [markdown]
# # CM2604 Machine Learning - Coursework Part 1
# ## Telco Customer Churn Prediction (KNN, Logistic Regression, Random Forest)
#
# This notebook follows the coursework tasks in order:
# 1. Load and check the data
# 2. Exploratory Data Analysis (Task 1)
# 3. Data preprocessing and feature engineering (Task 2)
# 4. Baseline models with default settings (Task 2)
# 5. Hyperparameter tuning with Grid Search and 5 fold CV (Task 2)
# 6. Model comparison on the test set (Task 2)
# 7. Simple fairness check for AI ethics (Task 3)

# %%
# Import the libraries we need
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, classification_report)

# Hide warning messages from newer library versions (they do not change results).
# The os line also hides them in the extra worker processes used by n_jobs=-1.
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# Use the same random seed everywhere so the results can be repeated
SEED = 42

# Make the plots look clean
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

# Folder where the plots are saved for the report
FIG_DIR = "figures/"


def save_fig(name):
    # Save the current plot into the figures folder
    plt.tight_layout()
    plt.savefig(FIG_DIR + name + ".png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 1. Load and check the data

# %%
# Read the Telco Customer Churn csv file (downloaded from Kaggle)
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Rows and columns:", df.shape)
df.head()

# %%
# Look at the column types and count of non empty values
df.info()

# %%
# TotalCharges is stored as text, so we try to turn it into a number.
# Any value that is not a number (for example a blank space) becomes NaN.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("Missing values in each column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Check which customers have a missing TotalCharges value
print("\nTenure of customers with missing TotalCharges:")
print(df.loc[df["TotalCharges"].isnull(), "tenure"].value_counts())

# %%
# All 11 missing values belong to new customers with tenure 0.
# They have not been billed yet, so their total charge is really 0.
# So we fill the missing values with 0 instead of dropping the rows.
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Check for duplicate rows and duplicate customer IDs
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate customer IDs:", df["customerID"].duplicated().sum())

# %%
# customerID is only a label and has no meaning for prediction, so we remove it
df = df.drop(columns=["customerID"])

# Summary statistics for the numeric columns
df.describe().round(2)

# %% [markdown]
# ## 2. Exploratory Data Analysis (Task 1)

# %%
# Class distribution of the target column
churn_counts = df["Churn"].value_counts()
churn_pct = df["Churn"].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": churn_counts, "percent": churn_pct.round(2)}))

plt.figure(figsize=(5, 4))
ax = sns.countplot(x="Churn", data=df, hue="Churn", palette=["#4C72B0", "#DD8452"], legend=False)
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Class distribution of Churn")
save_fig("01_class_distribution")

# %%
# Distribution of the three numeric columns, split by churn
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, bins=30, ax=axes[i], element="step")
    axes[i].set_title(col + " by Churn")
save_fig("02_numeric_histograms")

# %%
# Box plots to look for outliers in the numeric columns
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x="Churn", y=col, hue="Churn", ax=axes[i], legend=False)
    axes[i].set_title(col + " box plot")
save_fig("03_boxplots")

# Count outliers with the IQR rule (values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR)
for col in num_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(col, "outliers by IQR rule:", n_out)

# %%
# Churn rate (percent of customers who left) for each value of the categorical columns
cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "gender"]

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
axes = axes.flatten()
for i, col in enumerate(cat_cols):
    rate = df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values()
    rate.plot(kind="barh", ax=axes[i], color="#DD8452")
    axes[i].set_title("Churn rate (%) by " + col)
    axes[i].set_xlabel("Churn rate (%)")
    axes[i].set_xlim(0, 50)
save_fig("04_churn_rate_by_category")

# %%
# Print the churn rate table for the most important columns
for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "SeniorCitizen", "gender"]:
    print(df.groupby(col)["Churn"].apply(lambda s: round((s == "Yes").mean() * 100, 1)), "\n")

# %%
# Tenure against monthly charges, coloured by churn
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.4, s=15)
plt.title("Tenure vs Monthly Charges")
save_fig("05_tenure_vs_monthly")

# %%
# Correlation between the numeric columns and the target (Churn as 1 or 0)
corr_df = df[num_cols + ["SeniorCitizen"]].copy()
corr_df["Churn"] = (df["Churn"] == "Yes").astype(int)

plt.figure(figsize=(6, 5))
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix (numeric columns)")
save_fig("06_correlation")

# %% [markdown]
# ## 3. Data preprocessing and feature engineering (Task 2)

# %%
data = df.copy()

# Columns like OnlineSecurity have the value "No internet service".
# This means the same as "No" for that service, and the InternetService
# column already tells us the customer has no internet. So we merge them
# into "No" to avoid repeated information.
internet_extras = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
for col in internet_extras:
    data[col] = data[col].replace("No internet service", "No")
data["MultipleLines"] = data["MultipleLines"].replace("No phone service", "No")

# %%
# Feature engineering: make a new column with the number of extra services
# each customer has. Customers with more services may be less likely to leave.
data["NumServices"] = (data[internet_extras] == "Yes").sum(axis=1)

# Feature engineering: average amount paid per month over the whole tenure.
# For tenure 0 we use the monthly charge.
data["AvgCharge"] = np.where(data["tenure"] > 0,
                             data["TotalCharges"] / data["tenure"].replace(0, 1),
                             data["MonthlyCharges"])

print(data.groupby("NumServices")["Churn"].apply(lambda s: round((s == "Yes").mean() * 100, 1)))

# %%
# AI ethics step: we remove the gender column.
# The EDA showed gender has almost no link to churn (26.9% vs 26.2%),
# so it adds no value and could add bias against a group.
data = data.drop(columns=["gender"])

# %%
# Encode the target: Yes = 1 (churn), No = 0
data["Churn"] = (data["Churn"] == "Yes").astype(int)

# Encode Yes/No columns as 1 and 0
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling",
               "MultipleLines"] + internet_extras
for col in binary_cols:
    data[col] = (data[col] == "Yes").astype(int)

# One hot encode the columns that have more than two values.
# drop_first=True removes one dummy column to avoid repeated information.
multi_cols = ["InternetService", "Contract", "PaymentMethod"]
data = pd.get_dummies(data, columns=multi_cols, drop_first=True, dtype=int)

print("Shape after encoding:", data.shape)
data.head()

# %%
# Split into features (X) and target (y)
X = data.drop(columns=["Churn"])
y = data["Churn"]

# Split into 80% train and 20% test.
# stratify=y keeps the same churn ratio (about 26.5%) in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

print("Train size:", X_train.shape, " churn rate:", round(y_train.mean() * 100, 2))
print("Test size: ", X_test.shape, " churn rate:", round(y_test.mean() * 100, 2))

# %% [markdown]
# Scaling note: KNN uses distances and Logistic Regression uses gradient based
# training, so both need Z-score scaling. Random Forest splits on one feature
# at a time, so it does not need scaling. The scaler is put inside a Pipeline,
# so it is only fitted on the training folds and no test data leaks in.

# %%
# 5 fold stratified cross validation, used for tuning and checking
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Main metric is F1 for the churn class (see report for the reason)
MAIN_METRIC = "f1"


def evaluate(model, name):
    # Predict on the test set and return the main scores in a dictionary
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC_AUC": roc_auc_score(y_test, prob),
    }

# %% [markdown]
# ## 4. Experiment 1 - Baseline models (default settings)

# %%
baseline_models = {
    "KNN": Pipeline([("scaler", StandardScaler()),
                     ("model", KNeighborsClassifier())]),
    "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "Random Forest": RandomForestClassifier(random_state=SEED),
}

baseline_results = []
for name, model in baseline_models.items():
    # Cross validation F1 on the training data
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring=MAIN_METRIC)
    # Train on the full training set and test on the test set
    model.fit(X_train, y_train)
    row = evaluate(model, name)
    row["CV_F1"] = cv_f1.mean()
    baseline_results.append(row)

baseline_df = pd.DataFrame(baseline_results).set_index("Model").round(3)
baseline_df

# %% [markdown]
# ## 5. Experiment 2 - Hyperparameter tuning with Grid Search
#
# Class imbalance: about 73% of customers stay, so a model can get high
# accuracy by mostly predicting "No churn". To help with this we let the
# grid search try class_weight="balanced" for Logistic Regression and
# Random Forest, and we tune using F1 instead of accuracy.

# %%
# KNN: try different numbers of neighbours, weighting and distance types
knn_pipe = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])
knn_grid = {
    "model__n_neighbors": list(range(3, 72, 2)),   # odd values from 3 to 71 so there are no ties
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"],
}
knn_search = GridSearchCV(knn_pipe, knn_grid, cv=cv, scoring=MAIN_METRIC, n_jobs=-1)
knn_search.fit(X_train, y_train)
print("Best KNN settings:", knn_search.best_params_)
print("Best CV F1:", round(knn_search.best_score_, 3))

# %%
# Plot how the CV F1 score changes with k (using the best distance type)
knn_cv = pd.DataFrame(knn_search.cv_results_)
for w in ["uniform", "distance"]:
    part = knn_cv[(knn_cv["param_model__metric"] == knn_search.best_params_["model__metric"]) &
                  (knn_cv["param_model__weights"] == w)]
    plt.plot(part["param_model__n_neighbors"], part["mean_test_score"], marker="o", label=w)
plt.xlabel("k (number of neighbours)")
plt.ylabel("Mean CV F1")
plt.title("KNN: CV F1 for different k (" + knn_search.best_params_["model__metric"] + ")")
plt.legend(title="weights")
save_fig("07_knn_k_values")

# %%
# Logistic Regression: try different regularisation strengths and types
lr_pipe = Pipeline([("scaler", StandardScaler()),
                    ("model", LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED))])
lr_grid = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],    # smaller C means stronger regularisation
    "model__penalty": ["l1", "l2"],
    "model__class_weight": [None, "balanced"],
}
lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring=MAIN_METRIC, n_jobs=-1)
lr_search.fit(X_train, y_train)
print("Best LR settings:", lr_search.best_params_)
print("Best CV F1:", round(lr_search.best_score_, 3))

# %%
# Random Forest: try different numbers of trees, depths and leaf sizes
rf = RandomForestClassifier(random_state=SEED)
rf_grid = {
    "n_estimators": [100, 300],
    "max_depth": [5, 10, 15, None],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", "log2"],
    "class_weight": [None, "balanced"],
}
rf_search = GridSearchCV(rf, rf_grid, cv=cv, scoring=MAIN_METRIC, n_jobs=-1)
rf_search.fit(X_train, y_train)
print("Best RF settings:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))

# %% [markdown]
# ## 6. Model comparison on the test set

# %%
tuned_models = {
    "KNN": knn_search.best_estimator_,
    "Logistic Regression": lr_search.best_estimator_,
    "Random Forest": rf_search.best_estimator_,
}
tuned_cv = {"KNN": knn_search.best_score_,
            "Logistic Regression": lr_search.best_score_,
            "Random Forest": rf_search.best_score_}

tuned_results = []
for name, model in tuned_models.items():
    row = evaluate(model, name)
    row["CV_F1"] = tuned_cv[name]
    tuned_results.append(row)

tuned_df = pd.DataFrame(tuned_results).set_index("Model").round(3)
tuned_df

# %%
# Put baseline and tuned results side by side
compare = pd.concat({"Baseline": baseline_df, "Tuned": tuned_df}, axis=0)
print(compare)

# Bar chart of F1 and ROC AUC before and after tuning
plot_df = compare[["F1", "ROC_AUC"]].reset_index().rename(columns={"level_0": "Setting"})
plot_df = plot_df.melt(id_vars=["Setting", "Model"], var_name="Metric", value_name="Score")
g = sns.catplot(data=plot_df, x="Model", y="Score", hue="Setting", col="Metric",
                kind="bar", height=4, aspect=1.2)
g.set(ylim=(0, 1))
for ax in g.axes.flat:
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
save_fig("08_baseline_vs_tuned")

# %%
# Confusion matrices of the tuned models
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, (name, model) in enumerate(tuned_models.items()):
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=axes[i],
                                          display_labels=["No churn", "Churn"],
                                          cmap="Blues", colorbar=False)
    axes[i].set_title(name + " (tuned)")
save_fig("09_confusion_matrices")

# %%
# ROC curves of the tuned models on one plot
fig, ax = plt.subplots(figsize=(6, 5))
for name, model in tuned_models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.set_title("ROC curves (tuned models)")
ax.legend()
save_fig("10_roc_curves")

# %%
# Full report for each tuned model
for name, model in tuned_models.items():
    print("=====", name, "=====")
    print(classification_report(y_test, model.predict(X_test), target_names=["No churn", "Churn"]))

# %%
# Check for overfitting: compare train F1 with test F1
for name, model in tuned_models.items():
    tr = f1_score(y_train, model.predict(X_train))
    te = f1_score(y_test, model.predict(X_test))
    print(f"{name}: train F1 = {tr:.3f}, test F1 = {te:.3f}")

# %%
# Which features matter most?
# Left: Logistic Regression coefficients (on scaled data)
# Right: Random Forest feature importance
lr_best = lr_search.best_estimator_.named_steps["model"]
coef = pd.Series(lr_best.coef_[0], index=X.columns).sort_values()

rf_best = rf_search.best_estimator_
imp = pd.Series(rf_best.feature_importances_, index=X.columns).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
coef.plot(kind="barh", ax=axes[0], color=np.where(coef > 0, "#DD8452", "#4C72B0"))
axes[0].set_title("Logistic Regression coefficients\n(positive = more likely to churn)")
imp.plot(kind="barh", ax=axes[1], color="#55A868")
axes[1].set_title("Random Forest feature importance")
save_fig("11_feature_importance")

# %% [markdown]
# ## 7. Simple fairness check (Task 3 - AI ethics)
#
# We check if the best model works equally well for different groups.
# Gender was not used for training, but we still check it here.

# %%
# Pick the best model using the cross validation F1 (not the test set),
# so the test set stays a fair and unseen check
best_name = tuned_df["CV_F1"].idxmax()
best_model = tuned_models[best_name]
print("Best model by CV F1:", best_name)

test_pred = pd.Series(best_model.predict(X_test), index=X_test.index)
groups = {
    "gender": df.loc[X_test.index, "gender"],
    "SeniorCitizen": df.loc[X_test.index, "SeniorCitizen"].map({0: "No", 1: "Yes"}),
}

rows = []
for gname, gcol in groups.items():
    for value in gcol.unique():
        idx = gcol[gcol == value].index
        rows.append({
            "Group": gname + " = " + str(value),
            "Customers": len(idx),
            "Actual churn rate": y_test[idx].mean(),
            "Predicted churn rate": test_pred[idx].mean(),
            "Recall": recall_score(y_test[idx], test_pred[idx]),
            "Precision": precision_score(y_test[idx], test_pred[idx]),
        })
fair_df = pd.DataFrame(rows).set_index("Group").round(3)
fair_df
