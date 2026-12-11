
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# Existing transformed datasets
artifact_path = "artifact/12_10_2026_15_40_43"

train_arr = np.load(
    f"{artifact_path}/data_transformation/transformed/train.npy"
)

test_arr = np.load(
    f"{artifact_path}/data_transformation/transformed/test.npy"
)

# Separate features and labels
x_train = train_arr[:, :-1]
y_train = train_arr[:, -1]

x_test = test_arr[:, :-1]
y_test = test_arr[:, -1]

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)

# Original XGBoost model
model = XGBClassifier(
    random_state=42,
    n_jobs=4,
    eval_metric="logloss"
)

print("\nTraining XGBoost model...")

model.fit(x_train, y_train)

# Predictions
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

train_f1 = f1_score(y_train, y_train_pred)
test_f1 = f1_score(y_test, y_test_pred)

print("\n========== TRAINING METRICS ==========")

print("F1 Score:", train_f1)

print("Precision:", precision_score(
    y_train, y_train_pred, zero_division=0
))

print("Recall:", recall_score(
    y_train, y_train_pred, zero_division=0
))

print("\n========== TESTING METRICS ==========")

print("F1 Score:", test_f1)

print("Precision:", precision_score(
    y_test, y_test_pred, zero_division=0
))

print("Recall:", recall_score(
    y_test, y_test_pred, zero_division=0
))

print("\nF1 Score Difference:", abs(train_f1 - test_f1))

print("\n========== CONFUSION MATRIX ==========")

print(confusion_matrix(y_test, y_test_pred))

print("\nExperiment completed successfully.")
