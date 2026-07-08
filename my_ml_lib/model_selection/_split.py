# my_ml_lib/model_selection/_split.py
import numpy as np

def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    """
    Split X and y into random train and test subsets.

    Args:
        X (array-like): Feature data, shape (n_samples, n_features).
        y (array-like): Target labels, shape (n_samples,).
        test_size (float or int): Proportion (0.0-1.0 exclusive) or absolute number (1..n-1) for the test split.
        shuffle (bool): Whether to shuffle data before splitting.
        random_state (int, optional): Seed for shuffling reproducibility.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)
    n_samples = X.shape[0]
    if y.shape[0] != n_samples:
        raise ValueError("X and y must have the same number of samples.")

    # --- Step 1: Calculate n_test and n_train ---
    if isinstance(test_size, float):
        if not (0.0 < test_size < 1.0):
            raise ValueError("When float, test_size must be in (0.0, 1.0).")
        n_test = int(np.floor(test_size * n_samples))
    elif isinstance(test_size, int):
        if not (1 <= test_size <= n_samples - 1):
            raise ValueError("When int, test_size must be in [1, n_samples-1].")
        n_test = test_size
    else:
        raise TypeError("test_size must be float or int.")

    n_train = n_samples - n_test
    if n_train <= 0:
        raise ValueError("Not enough samples for the requested test_size.")

    # --- Step 2: Create and (optionally) shuffle indices ---
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    # --- Step 3: Split indices ---
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    # --- Step 4: Split arrays ---
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    return X_train, X_test, y_train, y_test


def train_test_val_split(X, y,
                         train_size=0.7,
                         val_size=0.1,
                         test_size=0.2,
                         shuffle=True,
                         random_state=None):
    """
    Split X and y into random train, validation, and test subsets.

    Args:
        X (array-like): Feature data, shape (n_samples, n_features).
        y (array-like): Target labels, shape (n_samples,).
        train_size (float): Proportion for the train split (0.0 to 1.0).
        val_size (float): Proportion for the validation split (0.0 to 1.0).
        test_size (float): Proportion for the test split (0.0 to 1.0). Must sum to 1.0 with others.
        shuffle (bool): Whether to shuffle data before splitting.
        random_state (int, optional): Seed for shuffling reproducibility.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)
    n_samples = X.shape[0]
    if y.shape[0] != n_samples:
        raise ValueError("X and y must have the same number of samples.")

    # --- Step 1: Validate proportions ---
    for name, s in (("train_size", train_size), ("val_size", val_size), ("test_size", test_size)):
        if not isinstance(s, (int, float)):
            raise TypeError(f"{name} must be a float.")
        if not (0.0 <= s <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0].")

    if not np.isclose(train_size + val_size + test_size, 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("train_size + val_size + test_size must sum to 1.0.")

    # --- Step 2: Calculate split sizes ---
    n_train = int(np.floor(train_size * n_samples))
    n_val   = int(np.floor(val_size * n_samples))
    n_test  = n_samples - n_train - n_val  # ensures all samples are used

    if min(n_train, n_val, n_test) < 0:
        raise ValueError(
            f"One of the splits is empty. Sizes: n_train={n_train}, n_val={n_val}, n_test={n_test}. "
            "Adjust the proportions."
        )

    # --- Step 3: Create and (optionally) shuffle indices ---
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    # --- Step 4: Split indices ---
    i1 = n_train
    i2 = n_train + n_val
    train_indices = indices[:i1]
    val_indices   = indices[i1:i2]
    test_indices  = indices[i2:]

    # --- Step 5: Split arrays ---
    X_train, X_val, X_test = X[train_indices], X[val_indices], X[test_indices]
    y_train, y_val, y_test = y[train_indices], y[val_indices], y[test_indices]

    return X_train, X_val, X_test, y_train, y_val, y_test