
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# ----------------------------------
# 1. Load the dataset
# ----------------------------------

df = pd.read_csv(
    r'C:\Users\user\OneDrive\Desktop\PayGuard\data\creditcard.csv'
)

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("\nFraud distribution:")
print(df["Class"].value_counts())

print(
    "Fraud percentage:",
    round(df["Class"].mean() * 100, 3),
    "%"
)


# ----------------------------------
# 2. Sort transactions by time
# ----------------------------------

df = df.sort_values("Time").reset_index(drop=True)

# Keep Amount for business cost calculation
amounts = df["Amount"]

# Remove Time and Class from model features
X = df.drop(columns=["Class", "Time"])

# Target column
Y = df["Class"]


# ----------------------------------
# 3. Split into train, validation, test
# ----------------------------------

Train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:Train_end]
X_val = X.iloc[Train_end:val_end]
X_test = X.iloc[val_end:]

Y_train = Y.iloc[:Train_end]
Y_val = Y.iloc[Train_end:val_end]
Y_test = Y.iloc[val_end:]

# Amount values for validation and test
amount_val = amounts.iloc[Train_end:val_end]
amount_test = amounts.iloc[val_end:]


# Display split information
for name, target in [
    ("Train", Y_train),
    ("Validation", Y_val),
    ("Test", Y_test)
]:
    print(f"\n{name} set")
    print("Total transactions:", len(target))
    print("Fraud transactions:", target.sum())
    print("Fraud percentage:", round(target.mean() * 100, 3), "%")


# ----------------------------------
# 4. Train Naive Bayes baseline
# ----------------------------------

naive_model = make_pipeline(
    StandardScaler(),
    GaussianNB()
)

naive_model.fit(X_train, Y_train)

nb_scores = naive_model.predict_proba(X_val)[:, 1]

print("\nNaive Bayes Baseline")
print(
    "Average Precision:",
    average_precision_score(Y_val, nb_scores)
)


# ----------------------------------
# 5. Train Logistic Regression
# ----------------------------------

logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
)

logistic_model.fit(X_train, Y_train)

lr_scores = logistic_model.predict_proba(X_val)[:, 1]


# ----------------------------------
# 6. Train Random Forest
# ----------------------------------

random_forest_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, Y_train)

rf_scores = random_forest_model.predict_proba(X_val)[:, 1]


# ----------------------------------
# 7. Compare model performance
# ----------------------------------

print("\n===== MODEL COMPARISON =====")

print(
    "Naive Bayes AP:",
    round(average_precision_score(Y_val, nb_scores), 4)
)

print(
    "Logistic Regression AP:",
    round(average_precision_score(Y_val, lr_scores), 4)
)

print(
    "Random Forest AP:",
    round(average_precision_score(Y_val, rf_scores), 4)
)


# ----------------------------------
# 8. Select threshold using business cost
# ----------------------------------

# Example assumption:
# One false-positive alert costs 5 Amount units
# This is an illustrative assumption, NOT an actual PayGuard cost.

REVIEW_COST_PER_ALERT = 5.0


def calculate_business_cost(
    actual,
    predictions,
    amounts,
    review_cost_per_alert
):

    # Genuine transactions incorrectly flagged
    false_positives = (predictions == 1) & (actual == 0)

    # Fraudulent transactions that were missed
    false_negatives = (predictions == 0) & (actual == 1)

    fp_count = false_positives.sum()

    missed_fraud_amount = amounts[false_negatives].sum()

    total_cost = (
        missed_fraud_amount +
        (fp_count * review_cost_per_alert)
    )

    return total_cost, fp_count, false_negatives.sum(), missed_fraud_amount

# Test different thresholds on validation data

# ----------------------------------
# 8. Cost sensitivity analysis
# ----------------------------------

thresholds = np.arange(0.01, 1.00, 0.01)

models = {
    "Logistic Regression": (logistic_model, lr_scores),
    "Random Forest": (random_forest_model, rf_scores)
}

# Different assumed costs for reviewing one alert
review_cost_scenarios = [1, 5, 10, 25, 50]

best_model = None
best_model_name = None
best_threshold = None
lowest_cost = float("inf")

print("\n===== COST SENSITIVITY ANALYSIS =====")

for review_cost in review_cost_scenarios:

    print(f"\nReview cost per alert: {review_cost}")

    scenario_results = []

    for model_name, (model, scores) in models.items():

        model_best_cost = float("inf")
        model_best_threshold = None

        for threshold in thresholds:

            predictions = (scores >= threshold).astype(int)

            cost, fp, fn, missed_amount = calculate_business_cost(
                Y_val,
                predictions,
                amount_val,
                review_cost
            )

            if cost < model_best_cost:
                model_best_cost = cost
                model_best_threshold = threshold

        scenario_results.append(
            (model_name, model, model_best_threshold, model_best_cost)
        )

        print(
            f"{model_name}: "
            f"Best Threshold = {model_best_threshold:.2f}, "
            f"Estimated Cost = {model_best_cost:.2f}"
        )

        # Use review cost 5 as our original example assumption
        if review_cost == 5 and model_best_cost < lowest_cost:

            lowest_cost = model_best_cost
            best_model = model
            best_model_name = model_name
            best_threshold = model_best_threshold


print("\n===== SELECTED MODEL USING REVIEW COST 5 =====")
print("Model:", best_model_name)
print("Threshold:", best_threshold)
print("Validation estimated cost:", lowest_cost)

# ----------------------------------
# 9. Final test evaluation
# ----------------------------------

print("\n===== SELECTED MODEL =====")
print("Model:", best_model_name)
print("Selected threshold:", best_threshold)
print("Validation estimated cost:", lowest_cost)

# Generate predictions on untouched test data
test_scores = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_scores >= best_threshold
).astype(int)

print("\n===== FINAL TEST RESULTS =====")

print("Accuracy:", accuracy_score(Y_test, test_predictions))

print(
    "Precision:",
    precision_score(Y_test, test_predictions, zero_division=0)
)

print(
    "Recall:",
    recall_score(Y_test, test_predictions, zero_division=0)
)

print(
    "F1 Score:",
    f1_score(Y_test, test_predictions, zero_division=0)
)

print(
    "Average Precision:",
    average_precision_score(Y_test, test_scores)
)


# Display confusion matrix
cm = confusion_matrix(
    Y_test,
    test_predictions,
    labels=[0, 1]
)

print("\nTest Confusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# Calculate estimated test business cost
test_cost, test_fp, test_fn, missed_amount = calculate_business_cost(
    Y_test,
    test_predictions,
    amount_test,
    5.0
)

print("\nEstimated Test Business Cost:", test_cost)
print("False Positive Alerts:", test_fp)
print("Missed Fraud Transactions:", test_fn)
print("Amount of Missed Fraud:", missed_amount)


# ----------------------------------
# 10. Save the final model
# ----------------------------------

model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "fraud_model.joblib"

joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold,
        "feature_columns": X_train.columns.tolist()
    },
    model_path
)

print("\nFinal model saved successfully!")
print("Model location:", model_path)
