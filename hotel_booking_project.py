# # Hotel Booking Cancellation Prediction
#
# This notebook predicts whether a hotel booking will be canceled.
#
# ## Project goals
#
# - Inspect the data before modeling.
# - Treat missing values using strategies that fit the actual dataset.
# - Handle suspicious values and outliers without throwing away useful rows.
# - Encode categorical variables safely.
# - Scale features only for models that need scaling.
# - Compare several classification models with cross-validation.
# - Evaluate the final models on a held-out test set.

# ## 1. Import Libraries

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.ticker import PercentFormatter
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid", palette="deep")

# ## 2. Helper Functions for Missing Values
#
# These functions keep the missing-value work reusable and consistent. Missing indicators are added before imputation for columns that contain null values so the model can still learn whether a value was originally missing which may carry useful info.

def missing_summary(df):
    summary = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(3),
        "dtype": df.dtypes.astype(str)
    })
    return summary[summary["missing_count"] > 0].sort_values("missing_count", ascending=False)


def add_missing_indicator(train_df, test_df, column_name):
    indicator = f"{column_name}_was_missing"
    train_df[indicator] = train_df[column_name].isna().astype(int)
    test_df[indicator] = test_df[column_name].isna().astype(int)
    return train_df, test_df

# ## 3. Helper Functions for Imputation

def impute_numeric_median(train_df, test_df, column_name):
    median_value = train_df[column_name].median()
    train_df[column_name] = train_df[column_name].fillna(median_value)
    test_df[column_name] = test_df[column_name].fillna(median_value)
    return train_df, test_df, median_value


def impute_categorical_constant(train_df, test_df, column_name, fill_value="Missing"):
    train_df[column_name] = train_df[column_name].fillna(fill_value)
    test_df[column_name] = test_df[column_name].fillna(fill_value)
    return train_df, test_df

# ## 4. Helper Functions for Encoding and Outliers
#
# Rare grouping is learned from the training data only. Percentile caps are also learned from the training data only, which prevents the test set from influencing preprocessing choices.

def rare_group_from_train(train_df, test_df, column_name, min_count=100, other_label="Other"):
    freq = train_df[column_name].value_counts()
    common_categories = set(freq[freq >= min_count].index)
    rare_categories = freq[freq < min_count].index

    train_df[column_name] = train_df[column_name].where(train_df[column_name].isin(common_categories), other_label)
    test_df[column_name] = test_df[column_name].where(test_df[column_name].isin(common_categories), other_label)
    return train_df, test_df, list(rare_categories)


def percentile_caps_from_train(train_df, columns, lower=None, upper=0.99):
    caps = {}
    for col in columns:
        lower_cap = train_df[col].quantile(lower) if lower is not None else None
        upper_cap = train_df[col].quantile(upper) if upper is not None else None
        caps[col] = {"lower": lower_cap, "upper": upper_cap}
    return caps


def apply_caps(df, caps):
    df = df.copy()
    for col, limits in caps.items():
        if limits["lower"] is not None:
            df[col] = df[col].clip(lower=limits["lower"])
        if limits["upper"] is not None:
            df[col] = df[col].clip(upper=limits["upper"])
    return df

# ## 5. Helper Functions for Evaluation and Plots
#
# The evaluation helper calculates the same metrics for every model. The outlier plot helper compares a feature before and after capping.

def evaluate_on_test(y_true, y_pred, y_prob):
    return pd.DataFrame({
        "Accuracy": [accuracy_score(y_true, y_pred)],
        "Precision": [precision_score(y_true, y_pred)],
        "Recall": [recall_score(y_true, y_pred)],
        "F1": [f1_score(y_true, y_pred)],
        "ROC_AUC": [roc_auc_score(y_true, y_prob)]
    }).round(4)


def plot_box_before_after(train_before, train_after, column_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(x=train_before[column_name], ax=axes[0])
    axes[0].set_title(f"{column_name} - Before capping")
    sns.boxplot(x=train_after[column_name], ax=axes[1])
    axes[1].set_title(f"{column_name} - After capping")
    plt.tight_layout()
    plt.show()

# ## 6. Load the Dataset

df = pd.read_csv("data.csv")
df.head()

# ## 7. Basic Dataset Overview
#

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nTarget distribution:")
display(df["is_canceled"].value_counts())
display((df["is_canceled"].value_counts(normalize=True) * 100).round(2))

# ## 8. Split the Data First
#
# The train/test split happens before imputation, capping, encoding, and scaling. This protects the test set so it remains a fair final evaluation set.

target = "is_canceled"

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df[target],
    random_state=42
)

train_df = train_df.copy()
test_df = test_df.copy()

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)

# # Exploratory Data Analysis Before Preprocessing

# ## 9. Create an EDA Copy
#
# This copy keeps exploration separate from preprocessing so that the exploration part does not accidentally change the real training data.

eda_train = train_df.copy()
eda_train["total_guests_raw"] = eda_train["adults"] + eda_train["children"].fillna(0) + eda_train["babies"]

# ## 10. Missing Values Plot
#
# This chart shows which columns actually contain missing values. It supports the later imputation choices.

missing_counts = eda_train.isna().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=True)
missing_pct = (missing_counts / len(eda_train) * 100).round(3)

plt.figure(figsize=(8, 3.5))

if len(missing_counts) > 0:
    sns.barplot(x=missing_counts.values, y=missing_counts.index, color="#4C78A8")
    plt.title("Missing Values in Training Data")
    plt.xlabel("Missing rows")
    plt.ylabel("")
    for row_idx, (count, pct) in enumerate(zip(missing_counts.values, missing_pct.values)):
        plt.text(count, row_idx, f" {count} ({pct}%)", va="center")
else:
    plt.text(0.5, 0.5, "No missing values", ha="center", va="center")
    plt.axis("off")

plt.tight_layout()
plt.show()

# ## 11. Target Balance Plot
#
# This plot checks whether cancellations and non-cancellations are very imbalanced.The target is moderately imbalanced, so metrics like F1, recall, and ROC-AUC are more informative than accuracy alone.

target_counts = eda_train[target].value_counts().sort_index()
target_pct = eda_train[target].value_counts(normalize=True).sort_index() * 100

plt.figure(figsize=(6, 4))
sns.barplot(x=target_counts.index.astype(str), y=target_counts.values, palette=["#4C78A8", "#F58518"])

for bar_idx, (count, pct) in enumerate(zip(target_counts.values, target_pct.values)):
    plt.text(bar_idx, count, f"{pct:.1f}%", ha="center", va="bottom")

plt.title("Target Balance")
plt.xlabel("is_canceled")
plt.ylabel("Bookings")
plt.tight_layout()
plt.show()

# ## 12. Cancellation by Hotel Type
#
# This plot checks whether city and resort hotels have different cancellation behavior. This is useful because `hotel` is later used as a categorical feature.

hotel_rates = (
    eda_train.groupby("hotel")[target]
    .agg(bookings="size", cancel_rate="mean")
    .reset_index()
    .sort_values("cancel_rate", ascending=False)
)

plt.figure(figsize=(6, 4))
sns.barplot(data=hotel_rates, x="hotel", y="cancel_rate", palette=["#4C78A8", "#54A24B"])
plt.title("Cancellation Rate by Hotel")
plt.xlabel("")
plt.ylabel("Cancellation rate")
plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# ## 13. Cancellation by Deposit Type
#
# Deposit type is one of the strongest business signals in this dataset. Non-refundable bookings often behave very differently from no-deposit bookings.

deposit_rates = (
    eda_train.groupby("deposit_type")[target]
    .agg(bookings="size", cancel_rate="mean")
    .reset_index()
    .sort_values("cancel_rate", ascending=False)
)

plt.figure(figsize=(7, 4))
sns.barplot(data=deposit_rates, x="deposit_type", y="cancel_rate", color="#E45756")
plt.title("Cancellation Rate by Deposit Type")
plt.xlabel("")
plt.ylabel("Cancellation rate")
plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# ## 14. Cancellation by Arrival Month
#
# This plot checks seasonal cancellation patterns. Month is categorical, so the natural calendar order is used instead of alphabetical order.

month_order = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

month_rates = (
    eda_train.groupby("arrival_date_month")[target]
    .agg(bookings="size", cancel_rate="mean")
    .reindex(month_order)
    .reset_index()
)

plt.figure(figsize=(10, 4))
sns.lineplot(data=month_rates, x="arrival_date_month", y="cancel_rate", marker="o", color="#F58518")
plt.title("Cancellation Rate by Arrival Month")
plt.xlabel("")
plt.ylabel("Cancellation rate")
plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ## 15. Cancellation by Lead-Time Band
#
# Lead time measures how far in advance the booking was made. Grouping it into bands makes the pattern easier to read than a raw scatter plot.

lead_bins = [-1, 7, 30, 90, 180, 365, np.inf]
lead_labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]

lead_summary = (
    eda_train.assign(lead_time_bin=pd.cut(eda_train["lead_time"], bins=lead_bins, labels=lead_labels))
    .groupby("lead_time_bin", observed=False)[target]
    .agg(bookings="size", cancel_rate="mean")
    .reset_index()
)

plt.figure(figsize=(8, 4))
sns.barplot(data=lead_summary, x="lead_time_bin", y="cancel_rate", color="#4C78A8")
plt.title("Cancellation Rate by Lead-Time Band")
plt.xlabel("Lead time in days")
plt.ylabel("Cancellation rate")
plt.gca().yaxis.set_major_formatter(PercentFormatter(1.0))
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

# ## 16. ADR Distribution by Cancellation Status
#
# ADR has extreme values, so this visualization caps only the plot at the 99th percentile. The actual outlier handling happens later using train-based capping.

adr_upper = eda_train["adr"].quantile(0.99)
adr_plot = eda_train.loc[eda_train["adr"].between(0, adr_upper)].copy()

plt.figure(figsize=(8, 4))
sns.histplot(
    data=adr_plot,
    x="adr",
    hue=target,
    bins=50,
    stat="density",
    common_norm=False,
    element="step",
    palette=["#4C78A8", "#F58518"]
)
plt.title("ADR Distribution by Cancellation Status")
plt.xlabel("ADR, visually capped at the 99th percentile")
plt.ylabel("Density")
plt.tight_layout()
plt.show()

# ## 17. Numeric Correlations with the Target
#
# Correlation helps identify numerical features that are worth paying attention to before modeling.

numeric_for_corr = eda_train.select_dtypes(include=[np.number]).columns

corr_to_target = (
    eda_train[numeric_for_corr]
    .corr(numeric_only=True)[target]
    .drop(target)
    .sort_values(key=lambda s: s.abs(), ascending=False)
    .head(12)
    .sort_values()
)

plt.figure(figsize=(8, 5))
bar_colors = ["#E45756" if value < 0 else "#4C78A8" for value in corr_to_target.values]
sns.barplot(x=corr_to_target.values, y=corr_to_target.index, palette=bar_colors)
plt.axvline(0, color="black", linewidth=1)
plt.title("Top Numeric Correlations with Cancellation")
plt.xlabel("Correlation with is_canceled")
plt.ylabel("")
plt.tight_layout()
plt.show()

# # Step 1 - Outlier Handling and Data Quality Checks
#
# The goal is not to delete every unusual value. Some large values are valid hotel-booking behavior, so the notebook uses logical cleaning plus selective capping.

# ## 18. Create Total Guests and Check Data Quality
#
# `total_guests` is created first so impossible bookings with zero guests can be detected. The table then counts suspicious values before cleaning, giving a transparent record of what will be changed.

for part in [train_df, test_df]:
    part["total_guests"] = part["adults"] + part["children"].fillna(0) + part["babies"]

quality_summary = pd.DataFrame({
    "condition": [
        "total_guests == 0",
        "adr < 0",
        "adults > 10",
        "children > 3",
        "babies > 2",
        "adr > 1000"
    ],
    "train_count": [
        int((train_df["total_guests"] == 0).sum()),
        int((train_df["adr"] < 0).sum()),
        int((train_df["adults"] > 10).sum()),
        int((train_df["children"] > 3).sum()),
        int((train_df["babies"] > 2).sum()),
        int((train_df["adr"] > 1000).sum())
    ],
    "test_count": [
        int((test_df["total_guests"] == 0).sum()),
        int((test_df["adr"] < 0).sum()),
        int((test_df["adults"] > 10).sum()),
        int((test_df["children"] > 3).sum()),
        int((test_df["babies"] > 2).sum()),
        int((test_df["adr"] > 1000).sum())
    ]
})

quality_summary

# ## 19. Remove Impossible Rows and Mark Invalid ADR
#
# Rows with zero guests are not meaningful hotel stays, so they are removed. Negative ADR is impossible, so it is changed to missing and filled later using the training median.

train_df = train_df.loc[train_df["total_guests"] > 0].copy()
test_df = test_df.loc[test_df["total_guests"] > 0].copy()

train_df.loc[train_df["adr"] < 0, "adr"] = np.nan
test_df.loc[test_df["adr"] < 0, "adr"] = np.nan

print("Train shape after logical cleaning:", train_df.shape)
print("Test shape after logical cleaning :", test_df.shape)

# ## 20. Learn Outlier Caps from Training Data
#
# Caps are calculated from the training set only. This keeps the test set unseen while reducing the influence of extreme values.

cap_cols_99 = ["adr", "lead_time", "days_in_waiting_list"]
cap_cols_995 = ["stays_in_week_nights", "stays_in_weekend_nights", "adults"]

caps_99 = percentile_caps_from_train(train_df, cap_cols_99, upper=0.99)
caps_995 = percentile_caps_from_train(train_df, cap_cols_995, upper=0.995)
caps = {**caps_99, **caps_995}

caps

# ## 21. Apply Caps and Fill Invalid ADR
#
# The same train-learned caps are applied to both train and test. ADR is filled after capping using the training median.

train_before_caps = train_df.copy()
test_before_caps = test_df.copy()

train_df = apply_caps(train_df, caps)
test_df = apply_caps(test_df, caps)

adr_median = train_df["adr"].median()
train_df["adr"] = train_df["adr"].fillna(adr_median)
test_df["adr"] = test_df["adr"].fillna(adr_median)

print("ADR median used after negative-value fix:", round(adr_median, 3))

# ## 22. Visual Check After Capping

for feature in ["adr", "lead_time", "days_in_waiting_list"]:
    plot_box_before_after(train_before_caps, train_df, feature)

# # Step 2 - Missing-Value Analysis and Imputation

# ## 23. Missing Values Before Imputation

print("Missing values in TRAIN before imputation:")
display(missing_summary(train_df))

print("Missing values in TEST before imputation:")
display(missing_summary(test_df))

# ## 24. Add Missing Indicators
#
# Indicators preserve missingness as information. This is useful when missingness itself is related to cancellation behavior.

train_df, test_df = add_missing_indicator(train_df, test_df, "children")
train_df, test_df = add_missing_indicator(train_df, test_df, "country")

# ## 25. Impute Children
#
# Only a few `children` values are missing. The median is the safest simple choice because the feature is mostly zero and contains rare high values.

train_df, test_df, children_median = impute_numeric_median(train_df, test_df, "children")
print("Children median used:", children_median)

# ## 26. Impute Country
#
# For `country`, missing is treated as its own category instead of guessing a country. This avoids pretending we know information that is not present plus it has alot of missing values.

train_df, test_df = impute_categorical_constant(train_df, test_df, "country", fill_value="Missing")

# ## 27. Confirm Missing Values Are Gone
#

print("Missing values in TRAIN after imputation:")
display(missing_summary(train_df))

print("Missing values in TEST after imputation:")
display(missing_summary(test_df))

# # Step 3 - Encoding

# ## 28. Group Rare Countries
#
# Countries with very few examples are grouped into `Other`. This reduces noise and prevents the model from learning unstable patterns from tiny groups.

train_df, test_df, rare_countries = rare_group_from_train(
    train_df,
    test_df,
    column_name="country",
    min_count=100,
    other_label="Other"
)

print("Number of rare countries grouped into 'Other':", len(rare_countries))
print("Top grouped country levels:")
display(train_df["country"].value_counts().head(15))

# ## 29. Inspect Country Signal After Grouping
#
# This table checks that grouped country still carries useful cancellation information before it is one-hot encoded.

country_signal = (
    train_df.groupby("country")[target]
    .agg(bookings="size", cancel_rate="mean")
    .sort_values("bookings", ascending=False)
)

print("Country levels after rare grouping:", train_df["country"].nunique())
display(country_signal.head(15).round(4))

# ## 30. Choose Categorical Columns for One-Hot Encoding
#
# These columns are nominal categories, meaning there is no natural numerical order. One-hot encoding is appropriate for them.

ohe_columns = [
    "hotel",
    "arrival_date_month",
    "meal",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "country"
]

train_pre_ohe = train_df.copy()
test_pre_ohe = test_df.copy()

# ## 31. Fit One-Hot Encoder on Training Data
#
# The encoder learns categories from the training set only. `handle_unknown="ignore"` prevents errors if the test set contains a category not seen during training.

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

train_ohe = ohe.fit_transform(train_pre_ohe[ohe_columns])
test_ohe = ohe.transform(test_pre_ohe[ohe_columns])

ohe_feature_names = ohe.get_feature_names_out(ohe_columns)

# ## 32. Add Encoded Columns Back to the Dataset
#
# The original categorical text columns are replaced by the new one-hot encoded columns.

train_ohe_df = pd.DataFrame(train_ohe, columns=ohe_feature_names, index=train_pre_ohe.index)
test_ohe_df = pd.DataFrame(test_ohe, columns=ohe_feature_names, index=test_pre_ohe.index)

train_df = pd.concat([train_pre_ohe.drop(columns=ohe_columns), train_ohe_df], axis=1)
test_df = pd.concat([test_pre_ohe.drop(columns=ohe_columns), test_ohe_df], axis=1)

print("Train shape after encoding:", train_df.shape)
print("Test shape after encoding :", test_df.shape)

# # Step 4 - Prepare Final Feature Matrices
#
# The target is separated from the predictors. Two versions of the feature matrix are created: unscaled for tree models and scaled for scale-sensitive models.

# ## 33. Separate Features and Target

X_train = train_df.drop(columns=[target])
y_train = train_df[target].astype(int)

X_test = test_df.drop(columns=[target])
y_test = test_df[target].astype(int)

print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)

# ## 34. Select Columns to Scale
#
# Only true numeric/count features are standardized. One-hot encoded columns already use 0/1 values and do not need scaling.

numeric_cols = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "children_was_missing", "country_was_missing", "total_guests"
]

numeric_cols = [c for c in numeric_cols if c in X_train.columns]
print("Number of numeric columns scaled:", len(numeric_cols))

# ## 35. Define Numeric Scaling Step
#
# Scaling is added as a pipeline step instead of being fitted once before cross-validation. This keeps scaling inside each CV fold and avoids optimistic cross-validation scores.

def make_numeric_scaler():
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False
    )

# # Step 5 - Model Comparison with Cross-Validation
#
# Cross-validation compares models more reliably than a single validation split.

# ## 36. Define Cross-Validation and Metrics
#
# Stratified folds keep the cancellation ratio similar in every fold. Multiple metrics are used because accuracy alone can hide weak cancellation detection.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_rows = []

# ## 37. Define Models That Use Scaled Features
#
# Logistic Regression and Naive Bayes are evaluated in pipelines that standardize numeric columns during fitting.

models_scaled = {
    "Logistic Regression": Pipeline([
        ("scale", make_numeric_scaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    ]),
    "Naive Bayes": Pipeline([
        ("scale", make_numeric_scaler()),
        ("model", GaussianNB())
    ])
}

# ## 38. Define Tree-Based Models
#
# Decision Tree and Random Forest do not require feature scaling, so they use the unscaled feature matrix.

models_unscaled = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=50,
        min_samples_leaf=20,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=20,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
}

# ## 39. Cross-Validate Scaled Models
#
# Each pipeline fits the scaler only on the training part of each fold, then validates on that fold's validation part.

for name, model in models_scaled.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        "Model": name,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Precision": scores["test_precision"].mean(),
        "CV_Recall": scores["test_recall"].mean(),
        "CV_F1": scores["test_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    })

# ## 40. Cross-Validate Tree-Based Models
#
# The tree models are evaluated with the same folds and metrics, but they use the unscaled features.

for name, model in models_unscaled.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        "Model": name,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Precision": scores["test_precision"].mean(),
        "CV_Recall": scores["test_recall"].mean(),
        "CV_F1": scores["test_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    })

# ## 41. Cross-Validate SVM on a Subset
#
# SVM is slower than the other models, so it uses a stratified training subset and appends its scores directly to the same cross-validation results list.

# SVM is evaluated on a stratified subset because full RBF SVM is slow.
X_svm, _, y_svm, _ = train_test_split(
    X_train,
    y_train,
    train_size=20000,
    stratify=y_train,
    random_state=42
)

svm_model = Pipeline([
    ("scale", make_numeric_scaler()),
    ("model", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        class_weight="balanced",
        random_state=42
    ))
])

svm_scores = cross_validate(
    svm_model,
    X_svm,
    y_svm,
    cv=3,
    scoring=scoring,
    n_jobs=-1
)

cv_rows.append({
    "Model": "SVM (subset)",
    "CV_Accuracy": svm_scores["test_accuracy"].mean(),
    "CV_Precision": svm_scores["test_precision"].mean(),
    "CV_Recall": svm_scores["test_recall"].mean(),
    "CV_F1": svm_scores["test_f1"].mean(),
    "CV_ROC_AUC": svm_scores["test_roc_auc"].mean()
})

# ## 42. Display Cross-Validation Results
#
# Models are sorted by ROC-AUC because ROC-AUC measures how well the model separates canceled and non-canceled bookings across thresholds.

cv_results = pd.DataFrame(cv_rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
cv_results.round(4)

# # Step 6 - Final Test-Set Evaluation
#
# After model comparison, each model is fit on the training data and evaluated once on the held-out test set.

# ## 43. Start Final Results Table
#
# The final result rows will be collected here before being combined into one table.

final_results = []

# ## 44. Evaluate Scaled Models on the Test Set
#
# These models use pipelines that fit scaling on the full training set, then apply the same scaling to the test set.

for name, model in models_scaled.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    row = evaluate_on_test(y_test, y_pred, y_prob)
    row.insert(0, "Model", name)
    final_results.append(row)

# ## 45. Evaluate Tree-Based Models on the Test Set
#
# Tree models use the original unscaled feature matrix.

for name, model in models_unscaled.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    row = evaluate_on_test(y_test, y_pred, y_prob)
    row.insert(0, "Model", name)
    final_results.append(row)

# ## 46. Evaluate the Subset-Trained SVM
#
# The SVM is trained on the same subset used for its practical comparison, then evaluated on the full test set.

svm_model.fit(X_svm, y_svm)
y_pred = svm_model.predict(X_test)
y_prob = svm_model.predict_proba(X_test)[:, 1]

row = evaluate_on_test(y_test, y_pred, y_prob)
row.insert(0, "Model", "SVM (trained on subset)")
final_results.append(row)

# ## 47. Display Final Test Results
#
# This table is the most important performance table because it uses the untouched test set.

final_results_df = pd.concat(final_results, ignore_index=True)
final_results_df = final_results_df.sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

final_results_df.round(4)

# ## 48. Final Model Performance Graph

metric_plot_df = final_results_df.melt(
    id_vars="Model",
    value_vars=["ROC_AUC", "F1", "Recall", "Precision"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 5))
sns.barplot(data=metric_plot_df, y="Model", x="Score", hue="Metric")
plt.xlim(0, 1)
plt.title("Final Test Model Comparison")
plt.xlabel("Score")
plt.ylabel("")
plt.legend(title="")
plt.tight_layout()
plt.show()

# ## 49. Select the Final Model
#
# After comparing the models, the final model is selected from the best full-data model. SVM is kept as a comparison model because it was trained on a subset.

final_model_name = final_results_df.loc[~final_results_df["Model"].str.contains("SVM")].iloc[0]["Model"]
final_model_name

# ## 50. Random Forest Feature Importance
#
# Random Forest provides built-in feature importance. Because categorical columns were one-hot encoded, their importances are grouped back to the original feature names to keep the interpretation readable. These values show model influence, not causation, and should be treated as a quick interpretation rather than a perfect explanation.

rf_importance_model = models_unscaled["Random Forest"]

feature_importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_importance_model.feature_importances_
})

feature_importance_df["Original_Feature"] = feature_importance_df["Feature"]

for col in ohe_columns:
    encoded_mask = feature_importance_df["Feature"].str.startswith(f"{col}_")
    feature_importance_df.loc[encoded_mask, "Original_Feature"] = col

grouped_feature_importance = (
    feature_importance_df
    .groupby("Original_Feature", as_index=False)["Importance"]
    .sum()
    .sort_values("Importance", ascending=False)
    .head(15)
)

plt.figure(figsize=(9, 5))
sns.barplot(data=grouped_feature_importance, x="Importance", y="Original_Feature", color="#4C78A8")
plt.title("Top Random Forest Feature Importances")
plt.xlabel("Importance")
plt.ylabel("")
plt.tight_layout()
plt.show()

grouped_feature_importance.round(4)

# ## 51. Fit the Final Model
#
# The selected final model is trained on all training rows, then its test predictions are used for the confusion matrix and classification report.

if final_model_name in models_scaled:
    final_model = models_scaled[final_model_name]
    final_model.fit(X_train, y_train)
    final_preds = final_model.predict(X_test)
else:
    final_model = models_unscaled[final_model_name]
    final_model.fit(X_train, y_train)
    final_preds = final_model.predict(X_test)

print("Selected final model:", final_model_name)

# ## 52. Confusion Matrix and Classification Report

cm = confusion_matrix(y_test, final_preds)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {final_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

print(classification_report(y_test, final_preds))
