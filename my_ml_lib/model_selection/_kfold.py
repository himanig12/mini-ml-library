import numpy as np

class KFold:
    """
    K-Folds cross-validator.

    Splits dataset into k consecutive folds. Each fold is used once as a validation set
    while the k - 1 remaining folds form the training set.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds. Must be at least 2.
    shuffle : bool, default=False
        Whether to shuffle the data before splitting into batches.
    random_state : int or None, default=None
        Seed used when shuffle=True for reproducible splits.
    """
    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        if not isinstance(n_splits, int) or n_splits <= 1:
            raise ValueError("n_splits must be an integer greater than 1.")
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean value.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        """
        Generate indices to split data into training and test set.

        Yields
        ------
        train_indices : ndarray
        test_indices : ndarray
        """
        X = np.asarray(X)
        if X.ndim == 1:
            n_samples = X.shape[0]
        else:
            n_samples = X.shape[0]

        if self.n_splits > n_samples:
            raise ValueError(
                f"n_splits={self.n_splits} cannot be greater than the number of samples: {n_samples}."
            )

        indices = np.arange(n_samples)

        # Shuffling (once per call to split, like sklearn)
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(indices)

        # Compute fold sizes, distributing the remainder over the first folds
        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            start, end = current, current + fold_size
            test_indices = indices[start:end]

            # All indices except the test slice
            train_indices = np.concatenate((indices[:start], indices[end:]))

            yield train_indices, test_indices
            current = end

    def get_n_splits(self, X=None, y=None, groups=None):
        """Returns the number of splitting iterations in the cross-validator."""
        return self.n_splits
