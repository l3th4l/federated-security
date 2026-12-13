"""Tests for client update."""

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.func import functional_call
from torch.utils.data import Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fed_avg import fed_update

# Training configuration
NUM_EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.01

# Comparison tolerances
PARAM_RTOL = 5e-4
PARAM_ATOL = 2e-4

ACCURACY_TOLERANCE = 0.005
LOSS_TOLERANCE = 1e-4


def train_with_torch_sgd(
    model,
    features,
    labels,
    learning_rate,
    epoch,
    batch_size,
    shuffle=True,
):
    """Train a model using PyTorch's standard SGD optimizer."""
    model = copy.deepcopy(model)
    model.train()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
    )

    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(42)

    for _ in range(epoch):
        if shuffle:
            indices = torch.randperm(
                len(features),
                generator=generator,
            )
        else:
            indices = torch.arange(len(features))

        for start in range(0, len(features), batch_size):
            batch_indices = indices[start : start + batch_size]

            x_batch = features[batch_indices]
            y_batch = labels[batch_indices]

            optimizer.zero_grad()

            outputs = model(x_batch)
            loss = loss_fn(outputs, y_batch)

            loss.backward()
            optimizer.step()

    return {name: param.detach().clone() for name, param in model.named_parameters()}


class SmallCNN(nn.Module):
    """Small CNN for MNIST classification."""

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):  # noqa: D102
        x = self.features(x)
        return self.classifier(x)


def evaluate(model, params, features, labels):
    """Evaluate a model using a supplied parameter dictionary."""
    buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}

    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        outputs = functional_call(
            model,
            (params, buffers),
            (features,),
        )

        loss = loss_fn(outputs, labels).item()
        accuracy = (outputs.argmax(dim=1) == labels).float().mean().item()

    return loss, accuracy


@pytest.mark.integration
def test_fed_update_matches_sgd_on_mnist():
    """Compare manual SGD against PyTorch SGD on MNIST."""
    torch.manual_seed(42)

    # 1. Load MNIST.
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )

    # 2. Create deterministic random subsets.
    generator = torch.Generator().manual_seed(42)

    train_indices = torch.randperm(
        len(train_dataset),
        generator=generator,
    )[:2000]

    test_indices = torch.randperm(
        len(test_dataset),
        generator=generator,
    )[:1000]

    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)

    train_features = torch.stack([train_subset[i][0] for i in range(len(train_subset))])
    train_labels = torch.tensor([train_subset[i][1] for i in range(len(train_subset))])

    test_features = torch.stack([test_subset[i][0] for i in range(len(test_subset))])
    test_labels = torch.tensor([test_subset[i][1] for i in range(len(test_subset))])

    # 3. Initialize the server model.
    model_server = SmallCNN()

    initial_params = {
        name: param.detach().clone() for name, param in model_server.named_parameters()
    }

    initial_train_loss, initial_train_accuracy = evaluate(
        model_server,
        initial_params,
        train_features,
        train_labels,
    )

    initial_test_loss, initial_test_accuracy = evaluate(
        model_server,
        initial_params,
        test_features,
        test_labels,
    )

    # 4. Train using manual SGD.
    client_params = fed_update(
        features=train_features,
        labels=train_labels,
        model_server=model_server,
        learning_rate=LEARNING_RATE,
        epoch=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # 5. Train using standard PyTorch SGD.
    sgd_params = train_with_torch_sgd(
        model=model_server,
        features=train_features,
        labels=train_labels,
        learning_rate=LEARNING_RATE,
        epoch=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # 6. Evaluate both implementations.
    final_train_loss, final_train_accuracy = evaluate(
        model_server,
        client_params,
        train_features,
        train_labels,
    )

    final_test_loss, final_test_accuracy = evaluate(
        model_server,
        client_params,
        test_features,
        test_labels,
    )

    sgd_train_loss, sgd_train_accuracy = evaluate(
        model_server,
        sgd_params,
        train_features,
        train_labels,
    )

    sgd_test_loss, sgd_test_accuracy = evaluate(
        model_server,
        sgd_params,
        test_features,
        test_labels,
    )

    # 7. Verify manual SGD parameters are finite.
    assert all(torch.isfinite(param).all() for param in client_params.values()), (
        "Client parameters contain NaN or Inf values."
    )

    # 8. Verify parameters actually changed.
    assert any(
        not torch.equal(initial_params[name], client_params[name])
        for name in initial_params
    ), "Client parameters did not change."

    # 9. Compare final parameters against PyTorch SGD.
    for name in client_params:
        torch.testing.assert_close(
            client_params[name],
            sgd_params[name],
            rtol=PARAM_RTOL,
            atol=PARAM_ATOL,
            msg=lambda msg, name=name: f"Parameter mismatch in {name}: {msg}",
        )

    # 10. Compare training and test accuracy.
    assert abs(final_train_accuracy - sgd_train_accuracy) <= ACCURACY_TOLERANCE, (
        f"Training accuracy mismatch: "
        f"manual={final_train_accuracy:.4f}, "
        f"PyTorch={sgd_train_accuracy:.4f}"
    )

    assert abs(final_test_accuracy - sgd_test_accuracy) <= ACCURACY_TOLERANCE, (
        f"Test accuracy mismatch: "
        f"manual={final_test_accuracy:.4f}, "
        f"PyTorch={sgd_test_accuracy:.4f}"
    )

    # 11. Compare training and test losses.
    assert abs(final_train_loss - sgd_train_loss) <= LOSS_TOLERANCE, (
        f"Training loss mismatch: "
        f"manual={final_train_loss:.6f}, "
        f"PyTorch={sgd_train_loss:.6f}"
    )

    assert abs(final_test_loss - sgd_test_loss) <= LOSS_TOLERANCE, (
        f"Test loss mismatch: manual={final_test_loss:.6f}, PyTorch={sgd_test_loss:.6f}"
    )

    # 12. Verify the server model remains unchanged.
    for name, param in model_server.named_parameters():
        torch.testing.assert_close(
            param,
            initial_params[name],
        )

    # 13. Print results.
    print("\nMNIST training results:")
    print(f"Training loss:  {initial_train_loss:.4f} -> {final_train_loss:.4f}")
    print(f"Training acc:   {initial_train_accuracy:.4f} -> {final_train_accuracy:.4f}")
    print(f"Test loss:      {initial_test_loss:.4f} -> {final_test_loss:.4f}")
    print(f"Test accuracy:  {initial_test_accuracy:.4f} -> {final_test_accuracy:.4f}")

    print("\nSGD comparison:")
    print(f"Manual SGD test accuracy:  {final_test_accuracy:.4f}")
    print(f"PyTorch SGD test accuracy: {sgd_test_accuracy:.4f}")
