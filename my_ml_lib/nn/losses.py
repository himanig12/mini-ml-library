# my_ml_lib/nn/losses.py

import numpy as np
from .modules.base import Module
from .autograd import Value



class BinaryCrossEntropyLoss(Module):
    """
    Computes the Binary Cross Entropy loss between logits and targets (0 or 1).
    Assumes the input is a single logit (pre-sigmoid score) per sample.
    """
    def __init__(self, reduction='mean'):
        """
        Args:
            reduction (str): Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'.
        """
        super().__init__()
        if reduction not in ['mean', 'sum', 'none']:
            raise ValueError(f"Invalid reduction type: {reduction}. Must be 'mean', 'sum', or 'none'.")
        self.reduction = reduction

    def __call__(self, logits: Value, targets: np.ndarray) -> Value:
        """
        Calculates the Binary Cross Entropy loss.

        Args:
            logits (Value): Input logits (pre-sigmoid scores), shape (batch_size,) or (batch_size, 1).
            targets (np.ndarray): Ground truth labels (0 or 1), shape (batch_size,).

        Returns:
            Value: The computed loss (scalar if reduction is 'mean' or 'sum').
        """
        # Ensure targets are float64 and column shape for broadcasting
        targets_np = targets.astype(np.float64).reshape(-1, 1)

        # --- Sigmoid with Value ops: p = 1 / (1 + exp(-logits)) ---
        ones_like_logits = Value(np.ones_like(logits.data))
        probs = (ones_like_logits + (-logits).exp()) ** -1

        # --- Targets as a Value constant ---
        targets_val = Value(targets_np)

        # --- BCE: -[ y*log(p) + (1-y)*log(1-p) ] ---
        # Value.log is numerically stable (internally clamps with epsilon).
        one_minus_y = Value(np.ones_like(targets_np)) - targets_val
        one_minus_p = Value(np.ones_like(probs.data)) - probs

        term1 = targets_val * probs.log()
        term2 = one_minus_y * one_minus_p.log()
        loss_elements = -(term1 + term2)  

        # --- Reduction ---
        if self.reduction == 'mean':
            return loss_elements.mean()
        elif self.reduction == 'sum':
            return loss_elements.sum()
        else:  # 'none'
            return loss_elements

    def __repr__(self):
        """String representation."""
        return f"BinaryCrossEntropyLoss(reduction='{self.reduction}')"


class CrossEntropyLoss(Module):
    """
    Computes the cross-entropy loss between input logits and target class indices.
    Combines LogSoftmax and NLLLoss.
    """
    def __init__(self, reduction='mean'):
        """
        Args:
            reduction (str): Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'.
        """
        super().__init__()
        if reduction not in ['mean', 'sum', 'none']:
            raise ValueError(f"Invalid reduction type: {reduction}. Must be 'mean', 'sum', or 'none'.")
        self.reduction = reduction

    def __call__(self, input_logits: Value, target: np.ndarray) -> Value:
        """
        Computes the cross-entropy loss using only Value operations.

        Args:
            input_logits (Value): Raw logits, shape (batch_size, n_classes).
            target (np.ndarray): Ground truth labels (class indices 0..n_classes-1), shape (batch_size,).

        Returns:
            Value: The computed loss.
        """
        batch_size, n_classes = input_logits.data.shape

        # --- Numerically stable LogSoftmax ---
        # log_softmax(x) = x - log(sum(exp(x)))  
        max_per_row = np.max(input_logits.data, axis=1, keepdims=True)         # numpy constant
        stable_logits = input_logits - Value(max_per_row)                       # Value broadcast
        exp_logits = stable_logits.exp()
        sum_exp = exp_logits.sum(axis=1, keepdims=True)
        log_sum_exp = sum_exp.log()
        log_probs = stable_logits - log_sum_exp                                 # shape (B, C)

        # --- One-hot targets as Value constant ---
        y_one_hot_np = np.zeros((batch_size, n_classes), dtype=np.float64)
        y_one_hot_np[np.arange(batch_size), target.astype(int)] = 1.0
        y_one_hot = Value(y_one_hot_np)

        # --- NLL per sample: -sum(y_one_hot * log_probs, axis=1) ---
        nll_per_sample = -(y_one_hot * log_probs).sum(axis=1)                   # shape (B,)

        # --- Reduction ---
        if self.reduction == 'mean':
            return nll_per_sample.mean()
        elif self.reduction == 'sum':
            return nll_per_sample.sum()
        else:  # 'none'
            return nll_per_sample

    def __repr__(self):
        """String representation."""
        return f"CrossEntropyLoss(reduction='{self.reduction}')"
