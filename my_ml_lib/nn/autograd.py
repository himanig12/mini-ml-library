# my_ml_lib/nn/autograd.py
import numpy as np
import math  # For exp, log etc.


class Value:
    """
    Stores a scalar or numpy array and its gradient.
    Builds a computation graph for automatic differentiation (backpropagation).
    Inspired by micrograd: https://github.com/karpathy/micrograd
    """

    def __init__(self, data, _parents=(), _op='', label=''):
        if not isinstance(data, np.ndarray):
            try:
                data = np.array(data, dtype=np.float64)
            except TypeError:
                raise TypeError(f"Data must be convertible to numpy array, got {type(data)}")
        if not np.issubdtype(data.dtype, np.floating):
            print(f"Warning: Casting data from {data.dtype} to float64.")
            data = data.astype(np.float64)

        self.data = data
        self.grad = np.zeros_like(data, dtype=np.float64)
        self._backward = lambda: None
        self._prev = set(_parents)
        self._op = _op
        self.label = label

    def __repr__(self):
        data_str = f"array(shape={self.data.shape})" if self.data.ndim > 0 else f"scalar({self.data.item():.4f})"
        grad_str = f"array(shape={self.grad.shape})" if self.grad.ndim > 0 else f"scalar({self.grad.item():.4f})"
        return f"Value(data={data_str}, grad={grad_str}, op='{self._op}')"

    # ---------------------- Addition ----------------------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out_data = self.data + other.data
        out = Value(out_data, (self, other), '+')

        def _backward():
            grad_self = out.grad
            grad_other = out.grad

            while grad_self.ndim > self.data.ndim:
                grad_self = grad_self.sum(axis=0)
            for i, dim in enumerate(self.data.shape):
                if dim == 1:
                    grad_self = grad_self.sum(axis=i, keepdims=True)

            while grad_other.ndim > other.data.ndim:
                grad_other = grad_other.sum(axis=0)
            for i, dim in enumerate(other.data.shape):
                if dim == 1:
                    grad_other = grad_other.sum(axis=i, keepdims=True)

            self.grad += grad_self
            other.grad += grad_other

        out._backward = _backward
        return out

    # ---------------------- Multiplication ----------------------
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out_data = self.data * other.data
        out = Value(out_data, (self, other), '*')

        def _backward():
            grad_self = out.grad * other.data
            grad_other = out.grad * self.data

            while grad_self.ndim > self.data.ndim:
                grad_self = grad_self.sum(axis=0)
            for i, dim in enumerate(self.data.shape):
                if dim == 1:
                    grad_self = grad_self.sum(axis=i, keepdims=True)

            while grad_other.ndim > other.data.ndim:
                grad_other = grad_other.sum(axis=0)
            for i, dim in enumerate(other.data.shape):
                if dim == 1:
                    grad_other = grad_other.sum(axis=i, keepdims=True)

            self.grad += grad_self
            other.grad += grad_other

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    # ---------------------- Power ----------------------
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Only scalar powers supported"
        p = float(other)
        out_data = self.data ** p
        out = Value(out_data, (self,), f'**{p}')

        def _backward():
            self.grad += out.grad * (p * (self.data ** (p - 1)))

        out._backward = _backward
        return out

    # ---------------------- ReLU ----------------------
    def relu(self):
        out_data = np.maximum(0, self.data)
        out = Value(out_data, (self,), 'ReLU')

        def _backward():
            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    # ---------------------- exp ----------------------
    def exp(self):
        clipped = np.clip(self.data, -500, 500)
        out_data = np.exp(clipped)
        out = Value(out_data, (self,), 'exp')

        def _backward():
            self.grad += out.grad * out_data

        out._backward = _backward
        return out

    # ---------------------- log ----------------------
    def log(self):
        eps = 1e-15
        safe = np.maximum(self.data, eps)
        out_data = np.log(safe)
        out = Value(out_data, (self,), 'log')

        def _backward():
            self.grad += out.grad * (1.0 / safe)

        out._backward = _backward
        return out

    # ---------------------- matmul ----------------------
    def __matmul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out_data = self.data @ other.data
        out = Value(out_data, (self, other), '@')

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    # ---------------------- sum ----------------------
    def sum(self, axis=None, keepdims=False):
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Value(out_data, (self,), 'sum')

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += np.ones_like(self.data) * grad

        out._backward = _backward
        return out

    # ---------------------- mean ----------------------
    def mean(self, axis=None, keepdims=False):
        out_data = self.data.mean(axis=axis, keepdims=keepdims)
        out = Value(out_data, (self,), 'mean')

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            N = np.prod(self.data.shape if axis is None else np.array(self.data.shape)[axis])
            self.grad += (np.ones_like(self.data) * grad) / N

        out._backward = _backward
        return out

    # ---------------------- backward() ----------------------
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for p in v._prev:
                    build(p)
                topo.append(v)

        build(self)

        for v in topo:
            v.grad = np.zeros_like(v.data)

        self.grad = np.ones_like(self.data)

        for v in reversed(topo):
            v._backward()
