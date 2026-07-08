# my_ml_lib/nn/modules/containers.py 
from .base import Module
from collections import OrderedDict # Use OrderedDict if allowing dict input
from ..autograd import Value # Import Value for type hinting

class Sequential(Module):
    """
    A sequential container for stacking Modules.
    Modules will be executed in the order they are added.
    """
    def __init__(self, *args):
        """
        Initializes the Sequential container.

        Args:
            *args (Module): Sequence of modules to add.
                            Can also be an OrderedDict.
        """
        super().__init__() # CRITICAL: Initializes _parameters and _modules
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                if not isinstance(module, Module):
                    raise TypeError(f"Value for key '{key}' is not an nn.Module subclass: {type(module)}")
                self.add_module(key, module)
        else:
            for i, module in enumerate(args):
                if not isinstance(module, Module):
                    raise TypeError(f"Argument {i} is not an nn.Module subclass: {type(module)}")
                self.add_module(str(i), module)

        

    def __call__(self, x: Value) -> Value:
        """
        Defines the forward pass through the sequential layers.

        Args:
            x (Value): Input Value object.

        Returns:
            Value: Output of the final layer in the sequence.
        """
        # Forward through each registered submodule in order
        for module in self._modules.values():
            x = module(x)
            if not isinstance(x, Value):
                raise TypeError(f"Module {module} did not return a Value; got {type(x)}")
        return x

    def __repr__(self):
        """Provides a developer-friendly string representation of the container."""
        layer_strs = [f"  ({name}): {module}" for name, module in self._modules.items()]
        return f"Sequential(\n" + "\n".join(layer_strs) + "\n)"
