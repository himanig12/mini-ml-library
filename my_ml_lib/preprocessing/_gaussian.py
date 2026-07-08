import numpy as np

class GaussianBasisFeatures:


    def __init__(self, n_centers=100, sigma=5.0, random_state=None):
        self.n_centers = int(n_centers)
        self.sigma = float(sigma)
        self.random_state = random_state
        self.centers_ = None
        self.n_features_in_ = None

    def fit(self, X, y=None):
        """
        Select n_centers random points from X as RBF centers.
        """
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if self.sigma <= 0:
            raise ValueError("sigma must be > 0")

        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        # If requested centers exceed samples, just use all samples (no replacement).
        m = min(self.n_centers, n_samples)

        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(n_samples, size=m, replace=False)
        self.centers_ = X[indices].astype(float, copy=True)
        return self

    def transform(self, X):
        """
        Transform input X into Gaussian RBF features.
        Output shape: (n_samples, n_centers_fit)
        """
        if self.centers_ is None:
            raise RuntimeError("GaussianBasisFeatures is not fitted yet. Call fit(X) first.")

        X = np.asarray(X, dtype=float)
        if self.n_features_in_ is not None and X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but fitted data had {self.n_features_in_}."
            )

        C = self.centers_
        # Efficient pairwise squared distances:
        # ||x||^2 + ||c||^2 - 2 x·c
        X_norm = np.sum(X * X, axis=1, keepdims=True)          # (n_samples, 1)
        C_norm = np.sum(C * C, axis=1, keepdims=True).T        # (1, n_centers)
        dist2 = X_norm + C_norm - 2.0 * (X @ C.T)
        # Numerical guard: small negatives to zero
        dist2 = np.maximum(dist2, 0.0)

        gamma = 1.0 / (2.0 * (self.sigma ** 2))
        Phi = np.exp(-gamma * dist2)                           # (n_samples, n_centers)
        return Phi

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

