"""NumPy inference for the ELU actor used by the Cube Yaw training configuration."""

from __future__ import annotations

import numpy as np


def elu_actor_mean(
    observation: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Evaluate the normalized MLP with ELU(alpha=1) hidden layers and a linear output."""
    hidden = (observation[None, :] - mean) / std
    for weight, bias in zip(weights[:-1], biases[:-1], strict=True):
        hidden = hidden @ weight.T + bias
        # Clamp before expm1: positive activations must not overflow an unused exponential.
        hidden = np.maximum(hidden, 0.0) + np.expm1(np.minimum(hidden, 0.0))
    return (hidden @ weights[-1].T + biases[-1])[0]
