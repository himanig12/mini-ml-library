# In my_ml_lib/nn/modules/activations.py
from .base import Module
# Assuming Value class has .relu() and .sigmoid() methods implemented

class ReLU(Module):
    """Applies the Rectified Linear Unit function element-wise."""

    def __call__(self, x):
        """
        Forward pass: Applies ReLU activation.

        Args:
            x (Value): Input Value object.

        Returns:
            Value: Output Value object (result of x.relu()).
        """
        # TODO: Call the relu method on the input Value object
        out = x.relu()
        return out

    def __repr__(self):
        return "ReLU()"


class Sigmoid(Module):
    """Applies the Sigmoid function element-wise."""

    def __call__(self, x):
        """
        Forward pass: Applies Sigmoid activation.

        Args:
            x (Value): Input Value object.

        Returns:
            Value: Output Value object (result of x.sigmoid()).
        """
        # TODO: Call the sigmoid method on the input Value object
        # Sigmoid(x) = 1 / (1 + exp(-x))
        out = (1.0 / (1.0 + (-x).exp()))
        return out

    def __repr__(self):
        return "Sigmoid()"
