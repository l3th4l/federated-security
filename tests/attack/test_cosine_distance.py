"""Tests for cosine distance between parameter updates."""

import pytest
import torch

from attack import cosine_distance


@pytest.mark.attack
@pytest.mark.parametrize(
    ("weight_diff", "weight_diff_sim", "expected"),
    [
        ([1.0, 2.0], [1.0, 2.0], 0.0),  # Identical
        ([1.0, 2.0], [-1.0, -2.0], 2.0),  # Opposite
        ([1.0, 0.0], [0.0, 1.0], 1.0),  # Orthogonal
        ([1.0, 2.0], [2.0, 4.0], 0.0),  # Same direction
        ([1.0, 2.0], [-2.0, -4.0], 2.0),  # Opposite direction
    ],
)
def test_cosine_distance_basic(weight_diff, weight_diff_sim, expected):
    """Verify cosine distance for basic vector relationships."""
    true = {"weight": torch.tensor(weight_diff)}
    simulated = {"weight": torch.tensor(weight_diff_sim)}

    result = cosine_distance(true, simulated)

    assert result.ndim == 0
    assert result.item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.attack
def test_cosine_distance_is_symmetric():
    """Verify that swapping the inputs does not change the distance."""
    weight_a = {"weight": torch.tensor([1.0, 2.0, 3.0])}
    weight_b = {"weight": torch.tensor([3.0, 1.0, 2.0])}

    distance_ab = cosine_distance(weight_a, weight_b)
    distance_ba = cosine_distance(weight_b, weight_a)

    torch.testing.assert_close(distance_ab, distance_ba)


@pytest.mark.attack
def test_cosine_distance_is_scale_invariant():
    """Verify that positive scaling does not change cosine distance."""
    weight_true = {"weight": torch.tensor([1.0, 2.0, 3.0])}
    weight_sim = {"weight": torch.tensor([2.0, 4.0, 6.0])}

    distance = cosine_distance(weight_true, weight_sim)

    assert distance.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.attack
def test_cosine_distance_handles_multiple_parameters():
    """Verify that multiple parameter tensors are flattened and combined."""
    weight_true = {
        "layer1": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "layer2": torch.tensor([1.0, 1.0]),
    }
    weight_sim = {
        "layer1": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "layer2": torch.tensor([1.0, 1.0]),
    }

    distance = cosine_distance(weight_true, weight_sim)

    assert distance.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.attack
def test_cosine_distance_matches_manual_concatenation():
    """Verify the result against manually concatenated parameter vectors."""
    weight_true = {
        "layer1": torch.tensor([1.0, 2.0]),
        "layer2": torch.tensor([3.0, 4.0]),
    }
    weight_sim = {
        "layer1": torch.tensor([4.0, 3.0]),
        "layer2": torch.tensor([2.0, 1.0]),
    }

    true_vector = torch.cat(list(weight_true.values()))
    simulated_vector = torch.cat(list(weight_sim.values()))

    expected = 1 - torch.nn.functional.cosine_similarity(
        true_vector, simulated_vector, dim=0
    )

    actual = cosine_distance(weight_true, weight_sim)

    torch.testing.assert_close(actual, expected)


@pytest.mark.attack
@pytest.mark.parametrize(
    ("weight_true", "weight_sim"),
    [
        ([0.0, 0.0], [1.0, 2.0]),
        ([0.0, 0.0], [0.0, 0.0]),
    ],
)
def test_cosine_distance_zero_vectors(weight_true, weight_sim):
    """Verify the current zero-vector behaviour."""
    true = {"weight": torch.tensor(weight_true)}
    simulated = {"weight": torch.tensor(weight_sim)}

    distance = cosine_distance(true, simulated)

    assert torch.isfinite(distance)
    assert distance.item() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.attack
def test_cosine_distance_is_differentiable():
    """Verify gradients propagate through the simulated parameter update."""
    weight_true = {"weight": torch.tensor([1.0, 2.0, 3.0])}
    weight_sim = {"weight": torch.tensor([3.0, 1.0, 2.0], requires_grad=True)}

    distance = cosine_distance(weight_true, weight_sim)
    gradient = torch.autograd.grad(distance, weight_sim["weight"])[0]

    assert torch.isfinite(gradient).all()
    assert torch.linalg.vector_norm(gradient) > 0
