import numpy as np

class LogisticRegression:
    """
    L2-Regularized Logistic Regression classifier using IRLS (Newton-Raphson).
    Follows scikit-learn style: fit(), predict_proba(), predict(), score().
    """
    def __init__(self, alpha=0.0, max_iter=100, tol=1e-5, fit_intercept=True):
        """
        Args:
            alpha (float): L2 regularization strength.
            max_iter (int): Maximum number of iterations for IRLS.
            tol (float): Tolerance for stopping criterion (change in weights).
            fit_intercept (bool): Whether to add a bias term.
        """
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.w_ = None  # Learned weights (includes intercept if fit_intercept is True)

    def _sigmoid(self, z):
        """Numerically stable sigmoid function."""
        # Clip inputs to avoid overflow in exp
        z = np.asarray(z, dtype=np.float64)
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def fit(self, X, y):
        """
        Fit the L2-regularized logistic regression model using IRLS.

        Args:
            X (np.ndarray): Training data, shape (n_samples, n_features).
            y (np.ndarray): Target values (0 or 1), shape (n_samples,).
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X.shape

        # --- Step 1: Augment X with intercept if required and init weights ---
        if self.fit_intercept:
            X_aug = np.hstack([np.ones((n_samples, 1), dtype=np.float64), X])
            self.w_ = np.zeros(X_aug.shape[1], dtype=np.float64)
        else:
            X_aug = X
            self.w_ = np.zeros(n_features, dtype=np.float64)

        # --- Step 2: Regularization matrix (no regularization on intercept) ---
        reg_matrix = self.alpha * np.eye(self.w_.shape[0], dtype=np.float64)
        if self.fit_intercept:
            reg_matrix[0, 0] = 0.0  # Do not regularize bias

        # --- Step 3: IRLS iterations ---
        for i in range(self.max_iter):
            w_old = self.w_.copy()

            # 3a: linear combination and predicted probabilities
            z = X_aug @ self.w_
            h = self._sigmoid(z)  # shape (n_samples,)

            # 3b: gradient: X^T (h - y) + alpha * w  (alpha component already in reg_matrix)
            gradient = X_aug.T @ (h - y) + (reg_matrix @ self.w_)

            # 3c: R matrix (diagonal) with small floor to avoid zeros
            r_diag = h * (1.0 - h)
            r_diag = np.maximum(r_diag, 1e-10)
            R = np.diag(r_diag)

            # 3d: Hessian: X^T R X + reg_matrix
            hessian = X_aug.T @ (R @ X_aug) + reg_matrix
            hessian += 1e-4 * np.eye(hessian.shape[0])

            # 3e: Solve for delta_w (H delta_w = gradient) and update
            try:
                delta_w = np.linalg.pinv(hessian) @ gradient
            except np.linalg.LinAlgError:
                # fallback to pseudo-inverse if Hessian is singular
                delta_w = np.linalg.pinv(hessian) @ gradient
                

            self.w_ = w_old - delta_w

            # 3f: convergence check
            weight_change = np.linalg.norm(self.w_ - w_old)
            if weight_change < self.tol:
                # converged
                break
        else:
            
            print(f"Warning: IRLS did not converge in {self.max_iter} iterations.")
            pass

        return self

    def predict_proba(self, X):
        """
        Predict class probabilities for samples in X.

        Returns array of shape (n_samples, 2): [P(y=0|X), P(y=1|X)]
        """
        if self.w_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() before predict_proba().")

        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        
        if self.fit_intercept:
            X_aug = np.hstack([np.ones((n_samples, 1), dtype=np.float64), X])
        else:
            X_aug = X

        z = X_aug @ self.w_
        prob_y1 = self._sigmoid(z)
        prob_y0 = 1.0 - prob_y1

        return np.column_stack([prob_y0, prob_y1])

    def predict(self, X):
        """
        Predict class labels (0 or 1) for samples in X.
        """
        probs = self.predict_proba(X)  
        prob_y1 = probs[:, 1]
        return (prob_y1 >= 0.5).astype(int)

    def score(self, X, y):
        """Returns the mean accuracy on the given test data and labels."""
        y = np.asarray(y).ravel()
        return np.mean(self.predict(X) == y)
