"""Tests for server-side federated averaging."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import threading

import pytest
import torch
from test_fed_update_mnist import SmallCNN

import fed_avg as fed_avg_module

NUM_CLIENTS = 2
NUM_EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.01
NUM_SAMPLES = 101


def clone_parameters(model):
    """Return detached copies of all model parameters."""
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def parameters_are_equal(params_a, params_b):
    """Check whether two parameter dictionaries contain identical values."""
    return params_a.keys() == params_b.keys() and all(
        torch.equal(params_a[name], params_b[name]) for name in params_a
    )


def parameters_are_different(params_a, params_b):
    """Check whether at least one parameter differs between two dictionaries."""
    return any(not torch.equal(params_a[name], params_b[name]) for name in params_a)


def assert_parameters_finite(params):
    """Assert that all parameters contain only finite values."""
    for name, param in params.items():
        assert torch.isfinite(param).all(), (
            f"Non-finite values found in parameter {name}"
        )


@pytest.mark.fedavg
def test_fed_avg_client_initialization_and_aggregation(monkeypatch):
    """Verify client initialization and FedAvg aggregation.

    Checks independent local updates and sample-weighted aggregation.
    """
    torch.manual_seed(42)

    model_server = SmallCNN()
    initial_server_params = clone_parameters(model_server)

    # Synthetic dataset with an odd number of samples.
    # This also tests sample-weighted aggregation.
    features = torch.rand(NUM_SAMPLES, 1, 28, 28)
    labels = torch.arange(NUM_SAMPLES) % 10

    client_initial_params = []
    original_fed_update = fed_avg_module.fed_update
    lock = threading.Lock()

    # Record the model parameters received by each client.
    def fed_update_spy(*args, **kwargs):
        model = kwargs["model_server"]

        with lock:
            client_initial_params.append(clone_parameters(model))

        return original_fed_update(*args, **kwargs)

    monkeypatch.setattr(
        fed_avg_module,
        "fed_update",
        fed_update_spy,
    )

    client_states, updated_server, _ = fed_avg_module.fed_avg(
        features=features,
        labels=labels,
        model_server=model_server,
        learning_rate=LEARNING_RATE,
        epoch=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        num_clients=NUM_CLIENTS,
        shuffle=False,
    )

    # 1. Check that every client was initialized.
    assert len(client_initial_params) == NUM_CLIENTS

    for client_params in client_initial_params:
        assert parameters_are_equal(
            client_params,
            initial_server_params,
        )

    # 2. Check that every client returned an updated state.
    assert len(client_states) == NUM_CLIENTS

    for client_params in client_states:
        assert client_params.keys() == initial_server_params.keys()
        assert_parameters_finite(client_params)

        assert parameters_are_different(
            client_params,
            initial_server_params,
        )

    # Clients should have independently produced different updates.
    assert parameters_are_different(
        client_states[0],
        client_states[1],
    )

    # 3. Reconstruct the expected FedAvg aggregation.
    # torch.tensor_split partitions 101 samples into 51 and 50.
    client_sizes = [51, 50]
    total_samples = sum(client_sizes)

    expected_global_params = {}

    for name in initial_server_params:
        expected_global_params[name] = (
            client_sizes[0] * client_states[0][name]
            + client_sizes[1] * client_states[1][name]
        ) / total_samples

    # 4. Check that the server model contains the aggregated parameters.
    actual_server_params = clone_parameters(updated_server)

    for name in expected_global_params:
        torch.testing.assert_close(
            actual_server_params[name],
            expected_global_params[name],
            rtol=1e-5,
            atol=1e-7,
            msg=f"Incorrect FedAvg aggregation for {name}",
        )

    assert parameters_are_different(
        actual_server_params,
        initial_server_params,
    )
