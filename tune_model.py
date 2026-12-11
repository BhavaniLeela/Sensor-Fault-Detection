
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline

# Original training dataset
artifact_path = "artifact/12_10_2026_15_40_43"

train_df = pd.read_csv(
    f"{artifact_path}/data_ingestion/ingested/train.csv"
)

# Separate features and target
X = train_df.drop(columns=["class"])

y = train_df["class"].map({
    "neg": 0,
    "pos": 1
}).astype(int)

print("Original training shape:", X.shape)
print("Class distribution:")
print(y.value_counts())

# Preprocessing and model pipeline
pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="constant",
            fill_value=0
        )
    ),
    (
        "scaler",
        RobustScaler()
    ),
    (
        "resampler",
        SMOTETomek(
            sampling_strategy="minority",
            random_state=42
        )
    ),
    (
        "model",
        XGBClassifier(
            random_state=42,
            n_jobs=4,
            eval_metric="logloss",
            tree_method="hist"
        )
    )
])

# Hyperparameter search space
param_grid = {
    "model__n_estimators": [100, 150, 200],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__min_child_weight": [1, 3, 5],
    "model__subsample": [0.7, 0.8, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 1.0],
    "model__reg_alpha": [0, 0.1, 1],
    "model__reg_lambda": [1, 3, 5]
}

# Stratified cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=5,
    scoring="f1",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    return_train_score=True,
    error_score="raise"
)

print("\nStarting hyperparameter tuning...")

search.fit(X, y)

print("\n========== BEST PARAMETERS ==========")
print(search.best_params_)

print("\n========== BEST CV F1 SCORE ==========")
print(search.best_score_)

print("\n========== TRAINING F1 SCORE ==========")
print(
    search.cv_results_["mean_train_score"][
        search.best_index_
    ]
)

print("\nHyperparameter tuning completed successfully.")
