"""Run federated training and evaluate a gradient inversion attack."""

import copy

import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from attack import attack as gradient_inversion_attack
from fed_avg import fed_avg
from model import SmallCNN

# Training configuration
NUM_EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 0.01
NUM_CLIENTS = 2
NUM_SAMPLES = 101
ATTACK_LR = 0.02

# Attack configuration
CLIENT_ID = 0
MAX_ITER = 700

# Visualization configuration
IMAGE_GRID_ROWS = 5


def train_client_models(model_server):
    """Train federated clients on a subset of MNIST."""
    mnist = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
    )

    indices = torch.randperm(len(mnist))[:NUM_SAMPLES]

    features = mnist.data[indices].unsqueeze(1).float() / 255.0
    labels = mnist.targets[indices]

    client_states, updated_server, client_indices = fed_avg(
        features=features,
        labels=labels,
        model_server=model_server,
        learning_rate=LEARNING_RATE,
        epoch=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        num_clients=NUM_CLIENTS,
        shuffle=False,
    )

    return client_states, updated_server, client_indices, features, labels


def main():
    """Run federated training followed by gradient inversion."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize server model
    model_server = SmallCNN().to(device)

    # Preserve the initial server model before FedAvg modifies it
    model_server_initial = copy.deepcopy(model_server)

    # Train federated clients
    client_states, updated_server, client_indices, features, labels = (
        train_client_models(model_server)
    )

    # Select client 0
    client_state = client_states[CLIENT_ID]

    # Reconstruct client model from its updated parameters
    model_client = SmallCNN().to(device)
    model_client.load_state_dict(client_state, strict=False)

    # Retrieve the actual data labels belonging to client 0
    indices_client = client_indices[CLIENT_ID]
    labels_client = labels.to(device)[indices_client]

    # Run gradient inversion attack
    dummy_batches, loss_history = gradient_inversion_attack(
        model_server=model_server_initial,
        model_client=model_client,
        learning_rate=LEARNING_RATE,
        batch_size_client=BATCH_SIZE,
        labels=labels_client,
        epoch=NUM_EPOCHS,
        init_mode="noise",
        input_shape=(1, 28, 28),
        max_iter=MAX_ITER,
        attack_lr=ATTACK_LR,
    )

    visualize_reconstructions(dummy_batches, IMAGE_GRID_ROWS)

    return dummy_batches, loss_history


def visualize_reconstructions(dummy_batches, rows=4):
    """Display reconstructed images in a square grid."""
    num_images = rows * rows

    # Select reconstructed batches from the final local epoch
    reconstructed_batches = dummy_batches[-1]

    # Flatten batches into individual images
    images = torch.cat(
        [batch.detach().cpu() for batch in reconstructed_batches],
        dim=0,
    )

    num_images = min(num_images, len(images))

    fig, axes = plt.subplots(rows, rows, figsize=(8, 8))
    axes = axes.flatten()

    for i in range(rows * rows):
        axes[i].axis("off")

        if i < num_images:
            image = images[i].squeeze()
            axes[i].imshow(image, cmap="gray", vmin=0, vmax=1)
            axes[i].set_title(f"Reconstruction {i + 1}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
