import numpy as np
import os

# --- Boilerplate: Imports ---
try:
    from my_ml_lib.datasets import load_spambase, DatasetNotFoundError
    from my_ml_lib.preprocessing import StandardScaler
    from my_ml_lib.linear_models.classification import LogisticRegression
    from my_ml_lib.model_selection import KFold, train_test_split
except ImportError as e:
    print(f"Error importing library components: {e}")
    print("Please ensure your my_ml_lib structure and _init_.py files are correct.")
    exit()
# --- End Boilerplate ---

# --- Boilerplate: Configuration ---
DATA_FOLDER = r"C:\Users\Lenovo\Downloads\AI24BTECH11011_A3\data"
TEST_SIZE = 0.2       
RANDOM_STATE = 42 
N_SPLITS_CV = 5        # Folds for cross-validation
ALPHAS_TO_TEST = [0.01, 0.1, 1, 10, 100]
# --- End Boilerplate ---

# Step 1 - Load Data
try:
    X, y = load_spambase(data_folder=DATA_FOLDER)
except DatasetNotFoundError as e:
    print(f"Error: {e}")
    exit()

# Step 2 - Split Data into Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, shuffle=True, random_state=RANDOM_STATE
)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

# --- Helper Function for Cross-Validation ---
def find_best_alpha(X_train_cv, y_train_cv, alphas, n_splits, random_state):
    """Performs K-Fold CV to find the best alpha for Logistic Regression."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    mean_scores = []

    for alpha in alphas:
        fold_scores = []
        for train_idx, val_idx in kf.split(X_train_cv):
            X_tr, X_val = X_train_cv[train_idx], X_train_cv[val_idx]
            y_tr, y_val = y_train_cv[train_idx], y_train_cv[val_idx]

            model = LogisticRegression(alpha=alpha, max_iter=100, tol=1e-6)
            model.fit(X_tr, y_tr)
            score = model.score(X_val, y_val)
            fold_scores.append(score)

        mean_scores.append(np.mean(fold_scores))

    best_alpha = alphas[int(np.argmax(mean_scores))]
    return best_alpha, mean_scores

# Step 4 - Experiment with RAW Data
print("\n Experiment: RAW Data ")
best_alpha_raw, cv_scores_raw = find_best_alpha(
    X_train, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE
)
print(f"Cross-validation mean accuracies (raw): {np.round(cv_scores_raw, 4)}")
print(f"Best alpha (raw): {best_alpha_raw}")

# Step 5 - Train & Evaluate Final RAW Model
model_raw = LogisticRegression(alpha=best_alpha_raw, max_iter=100, tol=1e-4)
model_raw.fit(X_train, y_train)

train_error_raw = 1 - model_raw.score(X_train, y_train)
test_error_raw = 1 - model_raw.score(X_test, y_test)

# Step 6 - Experiment with STANDARDIZED Data
print("\n Experiment: STANDARDIZED Data ")
# Step 6a - Fit Scaler
scaler = StandardScaler()
scaler.fit(X_train)

# Step 6b - Transform Data
X_train_std = scaler.transform(X_train)
X_test_std = scaler.transform(X_test)

# Step 6c - Cross-Validate for Best Alpha
best_alpha_std, cv_scores_std = find_best_alpha(
    X_train_std, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE
)
print(f"Cross-validation mean accuracies (standardized): {np.round(cv_scores_std, 4)}")
print(f"Best alpha (standardized): {best_alpha_std}")

# Step 7 - Train & Evaluate Final STANDARDIZED Model
model_std = LogisticRegression(alpha=best_alpha_std, max_iter=100, tol=1e-4)
model_std.fit(X_train_std, y_train)

train_error_std = 1 - model_std.score(X_train_std, y_train)
test_error_std = 1 - model_std.score(X_test_std, y_test)

# --- Report Results ---
print("\n Summary Results ")
print(f"{'Preprocessing':<15}{'Best Alpha':>12}{'Train Error':>15}{'Test Error':>15}")
print("-" * 57)
print(f"{'Raw':<15}{best_alpha_raw:>12}{train_error_raw:>15.4f}{test_error_raw:>15.4f}")
print(f"{'Standardized':<15}{best_alpha_std:>12}{train_error_std:>15.4f}{test_error_std:>15.4f}")