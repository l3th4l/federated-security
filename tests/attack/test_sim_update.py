"""Tests for differentiable simulated local training."""

import sys
from pathlib import Path

from tests.fedavg.test_fed_update_mnist import SmallCNN

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
import torch

from attack import rand_init, sim_update
from fed_avg import fed_update

NUM_REPEATS = 5
NUM_SAMPLES = 32
INPUT_SHAPE = (1, 28, 28)
NUM_CLASSES = 10

LEARNING_RATE = 0.01
NUM_EPOCHS = 5
BATCH_SIZE = 32

PARAM_RTOL = 1e-6
PARAM_ATOL = 1e-7


@pytest.mark.attack
def test_sim_update_matches_fed_update_multiple_epochs_same_data():
    """Verify that sim_update matches fed_update.

    The same data is reused across epochs.
    """
    for seed in range(NUM_REPEATS):
        torch.manual_seed(seed)

        model_server = SmallCNN()

        labels = torch.randint(
            low=0,
            high=NUM_CLASSES,
            size=(NUM_SAMPLES,),
        )

        _new_epochs = NUM_EPOCHS

        # Initialize dummy batches.
        dummy_batches = rand_init(
            num_samples=NUM_SAMPLES,
            input_shape=INPUT_SHAPE,
            epochs=_new_epochs,
            batch_size=BATCH_SIZE,
            device="cpu",
            mode="noise",
        )

        # Use the first batch as the fixed client dataset.
        dummy_batch = dummy_batches[0][0]

        # fed_update reuses this same dataset across all epochs.
        fed_params = fed_update(
            features=dummy_batch,
            labels=labels,
            model_server=model_server,
            learning_rate=LEARNING_RATE,
            epoch=_new_epochs,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        # Make sim_update reuse the same batch and labels across all epochs.
        sim_batches = [[dummy_batch] for _ in range(_new_epochs)]
        label_batches = [labels]

        sim_params = sim_update(
            dummy_batches=sim_batches,
            label_batches=label_batches,
            model_server=model_server,
            learning_rate=LEARNING_RATE,
            epoch=_new_epochs,
        )

        assert fed_params.keys() == sim_params.keys()

        for name in fed_params:
            torch.testing.assert_close(
                sim_params[name],
                fed_params[name],
                rtol=PARAM_RTOL,
                atol=PARAM_ATOL,
                msg=f"Parameter mismatch: {name}, seed={seed}",
            )


@pytest.mark.attack
def test_sim_update_differs_from_fed_update_with_epoch_specific_data():
    """Verify that sim_update differs from fed_update.

    Epoch-specific dummy batches are compared against fixed-data training.
    """
    for seed in range(NUM_REPEATS):
        torch.manual_seed(seed)

        model_server = SmallCNN()

        labels = torch.randint(
            low=0,
            high=NUM_CLASSES,
            size=(NUM_SAMPLES,),
        )

        _new_epochs = NUM_EPOCHS

        # Initialize independent dummy batches for each epoch.
        dummy_batches = rand_init(
            num_samples=NUM_SAMPLES,
            input_shape=INPUT_SHAPE,
            epochs=_new_epochs,
            batch_size=BATCH_SIZE,
            device="cpu",
            mode="noise",
        )

        # fed_update reuses the first batch across all epochs.
        dummy_batch = dummy_batches[0][0]

        fed_params = fed_update(
            features=dummy_batch,
            labels=labels,
            model_server=model_server,
            learning_rate=LEARNING_RATE,
            epoch=_new_epochs,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

        # sim_update uses independently generated batches for each epoch.
        label_batches = [labels]

        sim_params = sim_update(
            dummy_batches=dummy_batches,
            label_batches=label_batches,
            model_server=model_server,
            learning_rate=LEARNING_RATE,
            epoch=_new_epochs,
        )

        assert fed_params.keys() == sim_params.keys()

        for name in fed_params:
            assert not torch.allclose(
                sim_params[name],
                fed_params[name],
                rtol=PARAM_RTOL,
                atol=PARAM_ATOL,
            ), f"Parameters unexpectedly close: {name}, seed={seed}"


@pytest.mark.attack
def test_sim_update_differentiable_through_multiple_epochs():
    """Verify that gradients propagate through all unrolled local training epochs."""
    torch.manual_seed(42)

    model_server = SmallCNN()

    labels = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(NUM_SAMPLES,),
    )

    dummy_batches = rand_init(
        num_samples=NUM_SAMPLES,
        input_shape=INPUT_SHAPE,
        epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        device="cpu",
        mode="noise",
    )

    label_batches = [labels]

    sim_params = sim_update(
        dummy_batches=dummy_batches,
        label_batches=label_batches,
        model_server=model_server,
        learning_rate=LEARNING_RATE,
        epoch=NUM_EPOCHS,
    )

    # Construct a scalar objective from the final parameters.
    objective = sum(param.square().sum() for param in sim_params.values())

    # Differentiate the objective with respect to every epoch's dummy batch.
    dummy_inputs = [batch for epoch_batches in dummy_batches for batch in epoch_batches]

    gradients = torch.autograd.grad(
        objective,
        dummy_inputs,
        allow_unused=False,
    )

    assert len(gradients) == NUM_EPOCHS

    for epoch, grad in enumerate(gradients):
        assert torch.isfinite(grad).all(), f"Non-finite gradient at epoch {epoch}"

        assert grad.norm().item() > 0, f"Zero gradient at epoch {epoch}"
