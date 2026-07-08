import numpy as np
from itertools import combinations_with_replacement

class PolynomialFeatures:
    def __init__(self, degree=2, include_bias=True):
        self.degree = degree
        self.include_bias = include_bias
        self.n_input_features_ = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_input_features_ = X.shape[1]
        return self

    def transform(self, X):
        # Example for degree 2, include_bias=True, X = [a, b]
        # Output should be [1, a, b, a^2, ab, b^2]
        X = np.asarray(X)
        n_samples, n_features = X.shape
        
        # Store all generated features
        feature_list = []

        # If include_bias=True, add column of ones (the bias term)
        if self.include_bias:
            feature_list.append(np.ones(n_samples))

        # Generate combinations of features for powers up to degree
        for d in range(1, self.degree + 1):
            for comb in combinations_with_replacement(range(n_features), d):
                new_feature = np.prod(X[:, comb], axis=1)
                feature_list.append(new_feature)

        # Stack all features horizontally (column-wise)
        X_poly = np.vstack(feature_list).T
        return X_poly       


    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)