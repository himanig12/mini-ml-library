import numpy as np

class LogisticRegressionSGD:
    """
    L2-regularized Logistic Regression trained with mini-batch SGD.
    API mirrors your IRLS class: fit, predict_proba, predict, score.
    """
    def __init__(self, alpha=0.0, lr=0.05, max_iter=50, batch_size=256,
                 tol=1e-4, fit_intercept=True, random_state=None):
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.batch_size = int(batch_size)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.random_state = random_state
        self.w_ = None

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    def _add_bias(self, X):
        if not self.fit_intercept:
            return X
        return np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X])

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        Xb = self._add_bias(X)
        n, d = Xb.shape
        self.w_ = np.zeros(d, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        prev_loss = np.inf

        for _ in range(self.max_iter):
            idx = np.arange(n)
            rng.shuffle(idx)
            Xb, y = Xb[idx], y[idx]

            for i in range(0, n, self.batch_size):
                Xmb = Xb[i:i+self.batch_size]
                ymb = y[i:i+self.batch_size]
                z = Xmb @ self.w_
                p = self._sigmoid(z)
                err = p - ymb

                grad = (Xmb.T @ err) / max(1, len(ymb))
                if self.fit_intercept:
                    reg = np.r_[0.0, self.w_[1:]]
                else:
                    reg = self.w_
                grad += self.alpha * reg
                self.w_ -= self.lr * grad

            z_full = Xb @ self.w_
            p_full = self._sigmoid(z_full)
            eps = 1e-12
            loss = -np.mean(y * np.log(p_full + eps) + (1-y) * np.log(1 - p_full + eps))
            if self.fit_intercept:
                loss += 0.5 * self.alpha * np.sum(self.w_[1:]**2)
            else:
                loss += 0.5 * self.alpha * np.sum(self.w_**2)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

        return self

    def predict_proba(self, X):
        Xb = self._add_bias(np.asarray(X, dtype=np.float64))
        p1 = self._sigmoid(Xb @ self.w_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score(self, X, y):
        y = np.asarray(y).ravel()
        return np.mean(self.predict(X) == y)
