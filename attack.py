"""Gradient inversion attack implementation for federated learning."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call


def cosine_distance(weight_diff, weight_diff_sim):
    """Calculate the cosine distance between two parameter updates.

    Flattens and concatenates the parameter differences before computing
    their cosine distance.

    Args:
        weight_diff: Dictionary containing the true parameter differences.
        weight_diff_sim: Dictionary containing the simulated parameter
            differences.

    Returns:
        Scalar tensor representing the cosine distance. A value of 0
        indicates identical directions, while a value of 1 indicates
        orthogonal vectors.
    """
    if weight_diff.keys() != weight_diff_sim.keys():
        raise ValueError("Parameter dictionaries must contain identical keys.")

    keys = sorted(weight_diff.keys())

    # Flatten and concatenate all parameter differences

    w_true = torch.cat([weight_diff[key].reshape(-1) for key in keys])
    w_sim = torch.cat([weight_diff_sim[key].reshape(-1) for key in keys])

    # Cosine distance
    return 1 - F.cosine_similarity(w_true, w_sim, dim=0)


def rand_init(
    num_samples, input_shape, epochs, batch_size, device, mode="noise", dataset=None
):
    """Initialize dummy input batches for the inversion attack.

    Generates independent dummy batches for each local training epoch.
    Inputs can be initialized with random noise or sampled from a dataset.

    Args:
        num_samples: Total number of samples to reconstruct.
        input_shape: Shape of an individual input sample, excluding the
            batch dimension.
        epochs: Number of local training epochs to simulate.
        batch_size: Number of samples per dummy batch.
        device: Device on which to create the dummy inputs.
        mode: Initialization method. Either "noise" or "dataset".
        dataset: Optional dataset used when mode is "dataset".

    Returns:
        Nested list of learnable dummy input batches, organized by epoch
        and batch.

    Raises:
        ValueError: If mode is unknown or dataset is missing when
            mode is "dataset".
    """
    num_batches = math.ceil(num_samples / batch_size)

    dummy_batches = []

    for _epoch in range(epochs):
        epoch_batches = []

        for batch in range(num_batches):
            current_batch_size = min(batch_size, num_samples - batch * batch_size)

            if mode == "noise":
                # Random initialisation in [0, 1]
                x = torch.rand(current_batch_size, *input_shape, device=device)

            elif mode == "dataset":
                if dataset is None:
                    raise ValueError("A dataset must be provided when mode='dataset'")

                indices = torch.randint(
                    low=0, high=len(dataset), size=(current_batch_size,)
                )

                x = torch.stack([dataset[i][0] for i in indices]).to(device)

            else:
                raise ValueError(f"Unknown mode: {mode}")

            epoch_batches.append(nn.Parameter(x))

        dummy_batches.append(epoch_batches)

    return dummy_batches


def attack(
    model_server,
    model_client,
    learning_rate,
    batch_size_client,
    labels,
    epoch,
    init_mode="noise",
    dataset=None,
    input_shape=(3, 32, 32),
    max_iter=100,
    attack_lr=0.1,
):
    """Perform gradient inversion using an observed client model update.

    Optimizes dummy input batches to reproduce the parameter update
    observed between the global server model and a locally trained
    client model.

    The attack assumes that the client labels are known and that the
    local training configuration is available.

    Args:
        model_server: Global model before client training.
        model_client: Client model after local training.
        learning_rate: Learning rate used during client-side training.
        batch_size_client: Client's local training batch size.
        labels: Known labels of the client's training samples.
        epoch: Number of local training epochs.
        init_mode: Initialization method for dummy inputs. Either
            "noise" or "dataset".
        dataset: Optional dataset used for dummy input initialization.
        input_shape: Shape of an individual input sample.
        max_iter: Maximum number of dummy input optimization iterations.
        attack_lr: Learning rate for gradient inversion loss optimizer.

    Returns:
        A tuple containing:
            - dummy_batches: Optimized dummy inputs organized by epoch
              and batch.
            - loss_history: List of cosine distance losses recorded
              during optimization.
    """
    device = next(model_server.parameters()).device
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)

    # Original server parameters
    params_server = {
        name: param.detach().clone() for name, param in model_server.named_parameters()
    }

    # Final client parameters
    params_client = {
        name: param.detach().clone() for name, param in model_client.named_parameters()
    }

    # True parameter difference
    weight_diff = {
        name: params_server[name] - params_client[name] for name in params_server
    }

    # Initialize dummy features and labels
    num_samples = len(labels)

    dummy_batches = rand_init(
        num_samples=num_samples,
        input_shape=input_shape,
        epochs=epoch,
        batch_size=batch_size_client,
        device=next(model_server.parameters()).device,
        mode=init_mode,
        dataset=dataset,
    )

    label_batches = [
        labels[i : i + batch_size_client]
        for i in range(0, num_samples, batch_size_client)
    ]

    optimizer = torch.optim.Adam(
        [x for epoch_batches in dummy_batches for x in epoch_batches], lr=attack_lr
    )

    # TODO Add convergence criterion
    # converged = False
    # get sim features, sim labels

    loss_history = []

    # while not converged:
    for i in range(max_iter):
        optimizer.zero_grad()

        # change to sim features and sim labels
        params_sim = sim_update(
            dummy_batches, label_batches, model_server, learning_rate, epoch
        )

        # calculate sim weight diff
        weight_diff_sim = {
            name: params_server[name] - params_sim[name] for name in params_server
        }

        # Similarity loss
        loss_sim = cosine_distance(weight_diff, weight_diff_sim)

        # Add epoch-invariant prior later
        loss = loss_sim  # + lambda_inv * loss_inv(features_sim)

        # Backpropagate into dummy inputs
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if i % 10 == 0:
            print(f"Iteration {i}: loss = {loss_sim.item():.6f}")

    return dummy_batches, loss_history


def sim_update(dummy_batches, label_batches, model_server, learning_rate, epoch):
    """Simulate differentiable local SGD on dummy client data.

    Starts from the server model parameters and simulates the client's
    local training trajectory using the supplied dummy inputs and labels.

    Unlike the actual client training function, this implementation
    preserves the computation graph through successive parameter updates
    so that the inversion attack can optimize the dummy inputs.

    Args:
        dummy_batches: Nested list of learnable dummy input batches,
            organized by epoch and batch.
        label_batches: Known label batches corresponding to the dummy
            input batches.
        model_server: Global model providing the initial parameters
            and model architecture.
        learning_rate: Learning rate used for simulated local SGD.
        epoch: Number of local training epochs to simulate.

    Returns:
        Dictionary mapping parameter names to simulated client
        parameters after local training.
    """
    # Initial parameters (keep them as constants)
    params = {
        name: param.detach().clone().requires_grad_(True)
        for name, param in model_server.named_parameters()
    }

    # Model buffers (e.g. BatchNorm running statistics)
    buffers = {name: buf.detach().clone() for name, buf in model_server.named_buffers()}

    loss_fn = nn.CrossEntropyLoss()

    for e in range(epoch):
        for b in range(len(dummy_batches[e])):
            # get batch
            x_batch = dummy_batches[e][b]
            y_batch = label_batches[b]

            # calls the server model but with the parameters oof our simulated client
            outputs = functional_call(model_server, (params, buffers), (x_batch,))
            loss = loss_fn(outputs, y_batch)

            # loss.backwards() detaches the gradients
            # Extract gradients while preserving the graph
            gradients = torch.autograd.grad(
                loss, tuple(params.values()), create_graph=True
            )

            # Differentiable SGD update
            params = {
                name: param - learning_rate * grad
                for (name, param), grad in zip(params.items(), gradients, strict=False)
            }

    # return weights
    return params
