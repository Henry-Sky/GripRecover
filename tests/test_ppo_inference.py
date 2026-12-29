"""Check Mac actor inference against the ELU training network without opening a viewer."""

import numpy as np
import pytest

from utils.ppo_inference import elu_actor_mean


def test_negative_hidden_activations_use_elu_instead_of_relu():
    weights = [np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]
    biases = [np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
    observation = np.array([-2.0, 0.0, 3.0], dtype=np.float32)
    result = elu_actor_mean(observation, weights, biases, np.zeros(3), np.ones(3))
    np.testing.assert_allclose(result, [np.expm1(-2.0), 0.0, 3.0], rtol=1e-6)
    assert result[0] < 0  # ReLU would erase this contribution to the actor output.


def test_large_positive_hidden_values_do_not_overflow_exponential():
    weights = [np.eye(2, dtype=np.float32), np.eye(2, dtype=np.float32)]
    biases = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]
    observation = np.array([1000.0, -1000.0], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        result = elu_actor_mean(observation, weights, biases, np.zeros(2), np.ones(2))
    np.testing.assert_allclose(result, [1000.0, -1.0])


def test_actor_mean_matches_torch_elu_for_training_network_dimensions():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(8917)
    dimensions = (400, 512, 512, 256, 20)
    weights = [
        rng.normal(0, 1 / np.sqrt(n_in), (n_out, n_in)).astype(np.float32)
        for n_in, n_out in zip(dimensions[:-1], dimensions[1:], strict=True)
    ]
    biases = [rng.normal(0, 0.1, n).astype(np.float32) for n in dimensions[1:]]
    mean = rng.normal(0, 0.2, 400).astype(np.float32)
    std = rng.uniform(0.1, 2.0, 400).astype(np.float32)
    for observation in rng.normal(size=(8, 400)).astype(np.float32):
        hidden = torch.from_numpy((observation - mean) / std)
        for index, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            hidden = torch.nn.functional.linear(
                hidden, torch.from_numpy(weight), torch.from_numpy(bias)
            )
            if index < len(weights) - 1:
                hidden = torch.nn.functional.elu(hidden, alpha=1.0)
        actual = elu_actor_mean(observation, weights, biases, mean, std)
        np.testing.assert_allclose(actual, hidden.numpy(), rtol=2e-5, atol=2e-6)
