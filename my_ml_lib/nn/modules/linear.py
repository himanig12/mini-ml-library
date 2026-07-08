# my_ml_lib/nn/modules/linear.py
import numpy as np
from .base import Module
from my_ml_lib.nn.autograd import Value

class Linear(Module):
    """
    Applies a linear transformation to the incoming data: y = xW + b
    (Note: Implemented as x @ W + b where W is shape (in_features, out_features))
    """

    def __init__(self, in_features, out_features, bias=True):
        """
        Initializes the Linear layer.

        Args:
            in_features (int): Size of each input sample (number of input features).
            out_features (int): Size of each output sample (number of output features).
            bias (bool): If set to False, the layer will not learn an additive bias.
                         Default: True
        """
        # Initialize base class and store dimensions ---
        super().__init__() # CRITICAL: Initializes _parameters and _modules
        self.in_features = in_features
        self.out_features = out_features

        #  Initialize learnable parameters (Weight and Bias) ---
        # We use He initialization scaling, suitable for ReLU activations.
        scale = np.sqrt(2.0 / in_features)
        self.weight = Value(scale * np.random.randn(in_features, out_features), label='weight')

        if bias:
            self.bias = Value(np.zeros(out_features), label='bias')
        else:
            self.register_parameter('bias', None)

    def __call__(self, x: Value) -> Value:                   
        """
        Defines the forward pass of the Linear layer.

        Args:
            x (Value): Input Value object, expected shape (batch_size, in_features).

        Returns:
            Value: Output Value object, shape (batch_size, out_features).
        """
        # Ensure Value type for graph construction
        x = x if isinstance(x, Value) else Value(x)

        # Basic shape checks for clarity/debuggability
        if x.data.ndim != 2:
            raise ValueError(f"Linear expects 2D input (batch_size, in_features), got shape {x.data.shape}")
        if x.data.shape[1] != self.in_features:
            raise ValueError(f"Input features ({x.data.shape[1]}) != in_features ({self.in_features})")

        # Step 1: Matrix multiplication
        out = x @ self.weight  # uses Value.__matmul__

        # Step 2: Bias addition (broadcasts over batch dimension)
        if self._parameters.get('bias', None) is not None:
            out = out + self.bias  # uses Value.__add__

        return out

    def __repr__(self):
        """Provides a developer-friendly string representation of the layer."""
        has_bias = self._parameters.get('bias', None) is not None
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={has_bias})"

