# my_ml_lib/preprocessing/_data.py
import numpy as np

class StandardScaler:
    """
    Standardize features by removing the mean and scaling to unit variance.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None  # standard deviation

    def fit(self, X, y=None):
        """
        Compute the mean and standard deviation to be used for later scaling.

        Args:
            X (np.ndarray): The data used to compute the mean and standard deviation,
                            shape (n_samples, n_features).
            y (None): Ignored. Present for API consistency.
        """
        X = np.asarray(X, dtype=float)
        # Compute per-feature mean and std
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0, ddof=0)

        # Avoid division by zero (if a feature is constant)
        self.scale_[self.scale_ == 0.0] = 1.0
        return self

    def transform(self, X):
        """
        Perform standardization by centering and scaling.

        Args:
            X (np.ndarray): The data to scale, shape (n_samples, n_features).

        Returns:
            np.ndarray: The scaled data.
        """
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError(
                "This StandardScaler instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator."
            )

        X = np.asarray(X, dtype=float)
        # Apply standardization: z = (x - mean) / std
        X_scaled = (X - self.mean_) / self.scale_
        return X_scaled

    def fit_transform(self, X, y=None):
        """
        Fit to data, then transform it.

        Args:
            X (np.ndarray): The data to fit and transform, shape (n_samples, n_features).
            y (None): Ignored.

        Returns:
            np.ndarray: The transformed data.
        """
        return self.fit(X, y).transform(X)


