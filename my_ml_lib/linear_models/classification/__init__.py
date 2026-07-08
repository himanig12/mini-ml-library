from ._lda import LinearDiscriminantAnalysis
from ._logistic import LogisticRegression # Added
# Optional imports
from ._least_squares import LeastSquaresClassifier
from ._perceptron import Perceptron
from ._logistic_sgd import LogisticRegressionSGD

__all__ = [
    'LinearDiscriminantAnalysis',
    'LogisticRegression', # Added
    'LeastSquaresClassifier', # Optional
    'Perceptron'  ,
    'LogisticRegressionSGD'           # Optional
]