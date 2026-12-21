"""Implementes FedAvg."""

import copy
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from torch.func import functional_call


def fed_update(
    features, labels, model_server, learning_rate, epoch, batch_size, shuffle=True
):
    """Perform local training for one client using manual SGD updates.

    Args:
        features: Client training features.
        labels: Client training labels.
        model_server: Global model received from the server.
        learning_rate: Local SGD learning rate.
        epoch: Number of local epochs.
        batch_size: Local batch size.
        shuffle: Whether to reshuffle the client's data every epoch.

    Returns:
        Dictionary containing the client's updated parameters.
    """
    model_server = copy.deepcopy(model_server)
    device = next(model_server.parameters()).device
    features = features.to(device)
    labels = labels.to(device, dtype=torch.long)

    num_samples = len(features)

    # Initial parameters (keep them as constants)
    params = {
        name: param.detach().clone().requires_grad_(True)
        for name, param in model_server.named_parameters()
    }

    # Model buffers (e.g. BatchNorm running statistics)
    buffers = {name: buf.detach().clone() for name, buf in model_server.named_buffers()}

    loss_fn = nn.CrossEntropyLoss()

    for _epoch in range(epoch):
        if shuffle:
            indices = torch.randperm(num_samples, device=device)
        else:
            indices = torch.arange(num_samples, device=device)

        for start in range(0, num_samples, batch_size):
            batch_indices = indices[start : start + batch_size]

            x_batch = features[batch_indices]
            y_batch = labels[batch_indices]

            outputs = functional_call(model_server, (params, buffers), (x_batch,))

            loss = loss_fn(outputs, y_batch)

            # Calculate gradients.
            gradients = torch.autograd.grad(
                loss, tuple(params.values()), create_graph=False
            )

            # Manual SGD update.
            params = {
                name: (param - learning_rate * grad).detach().requires_grad_(True)
                for (name, param), grad in zip(params.items(), gradients, strict=False)
            }

    # return weights
    return params


def fed_avg(
    features,
    labels,
    model_server,
    learning_rate,
    epoch,
    batch_size,
    num_clients=2,
    shuffle=True,
):
    """Simulate federated training with FedAvg.

    Clients are partitioned once before local training.
    Each client trains independently and concurrently.
    Their updated parameters are aggregated using FedAvg.

    Returns:
        client_states: Individual client parameter dictionaries.
        model_server: Updated global model after FedAvg.
    """
    device = next(model_server.parameters()).device

    features = features.to(device)
    labels = labels.to(device, dtype=torch.long)

    num_samples = len(features)

    # Randomly partition the dataset between clients.
    partition_indices = torch.randperm(num_samples, device=device)
    client_indices = torch.tensor_split(partition_indices, num_clients)

    client_data = [(features[indices], labels[indices]) for indices in client_indices]

    # All clients start from the same global model.
    client_states = [None] * num_clients

    # Train clients concurrently.
    def train_client(client_id):
        x_client, y_client = client_data[client_id]

        return fed_update(
            features=x_client,
            labels=y_client,
            model_server=model_server,
            learning_rate=learning_rate,
            epoch=epoch,
            batch_size=batch_size,
            shuffle=shuffle,
        )

    with ThreadPoolExecutor(max_workers=num_clients) as executor:
        futures = [
            executor.submit(train_client, client_id) for client_id in range(num_clients)
        ]

        for client_id, future in enumerate(futures):
            client_states[client_id] = future.result()

    # FedAvg aggregation.
    client_sizes = [len(client_data[i][0]) for i in range(num_clients)]

    total_samples = sum(client_sizes)

    global_params = {}

    for name, _ in model_server.named_parameters():
        aggregated_param = (
            sum(client_sizes[i] * client_states[i][name] for i in range(num_clients))
            / total_samples
        )

        global_params[name] = aggregated_param

    # Update global model parameters.
    with torch.no_grad():
        for name, param in model_server.named_parameters():
            param.copy_(global_params[name])

    return client_states, model_server, client_indices
