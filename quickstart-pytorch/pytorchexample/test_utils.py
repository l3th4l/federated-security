from .utils import *

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(1, 4, kernel_size=3)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(4 * 6 * 6, 10)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)

def test_simulation(
    model_server,
    labels,
    num_samples,
    input_shape,
    batch_size,
    epochs,
    learning_rate,
    device,
):
    print("\n========== TEST A: SIMULATION ==========")

    dummy_batches = rand_init(
        num_samples,
        input_shape,
        epochs,
        batch_size,
        device,
    )

    label_batches = [
        labels[i:i + batch_size]
        for i in range(0, num_samples, batch_size)
    ]

    params_sim = sim_update(
        dummy_batches,
        label_batches,
        model_server,
        learning_rate,
        epochs,
    )

    assert params_sim is not None
    assert len(params_sim) == len(
        dict(model_server.named_parameters())
    )

    print("Simulation completed successfully.")

    return dummy_batches, label_batches, params_sim

def test_gradient_flow(
    model_server,
    model_client,
    dummy_batches,
    label_batches,
    learning_rate,
    epochs,
):
    print("\n========== TEST B: GRADIENT FLOW ==========")

    params_server = {
        name: param.detach().clone()
        for name, param in model_server.named_parameters()
    }

    params_client = {
        name: param.detach().clone()
        for name, param in model_client.named_parameters()
    }

    weight_diff = {
        name: params_server[name] - params_client[name]
        for name in params_server
    }

    params_sim = sim_update(
        dummy_batches,
        label_batches,
        model_server,
        learning_rate,
        epochs,
    )

    weight_diff_sim = {
        name: params_server[name] - params_sim[name]
        for name in params_server
    }

    loss = cosine_distance(weight_diff, weight_diff_sim)
    loss.backward()

    all_connected = True

    for e, epoch_batches in enumerate(dummy_batches):
        for b, x in enumerate(epoch_batches):

            if x.grad is None:
                print(f"Epoch {e}, Batch {b}: NO GRADIENT")
                all_connected = False
            else:
                grad_norm = x.grad.norm().item()

                print(
                    f"Epoch {e}, Batch {b}: "
                    f"gradient norm = {grad_norm:.8f}"
                )

    assert all_connected, "Some dummy batches received no gradients!"

    print("Gradient flow test passed.")

    # Clear gradients before subsequent optimization.
    for epoch_batches in dummy_batches:
        for x in epoch_batches:
            x.grad = None

    return True

def test_reconstruction(
    model_server,
    model_client,
    features,
    labels,
    learning_rate,
    batch_size,
    epochs,
    input_shape,
    device,
):
    print("\n========== TEST C: RECONSTRUCTION ==========")

    reconstructed_batches, loss_history = attack(
        model_server=model_server,
        model_client=model_client,
        learning_rate=learning_rate,
        batch_size_client=batch_size,
        labels=labels,
        epoch=epochs,
        input_shape=input_shape,
        max_iterations=100,
        reconstruction_lr=0.1,
    )

    initial_loss = loss_history[0]
    final_loss = loss_history[-1]

    print(f"\nInitial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")

    if final_loss < initial_loss:
        print("Reconstruction optimization improved the loss.")
    else:
        print("Warning: reconstruction loss did not decrease.")

    return reconstructed_batches, loss_history

def test_reconstruction_quality(
    original_features,
    reconstructed_batches,
    batch_size,
):
    print("\n========== TEST D: RECONSTRUCTION QUALITY ==========")

    original_batches = [
        original_features[i:i + batch_size]
        for i in range(0, len(original_features), batch_size)
    ]

    for e, epoch_batches in enumerate(reconstructed_batches):
        for b, reconstructed in enumerate(epoch_batches):

            original = original_batches[b]

            mse = F.mse_loss(
                reconstructed.detach(),
                original,
            ).item()

            print(
                f"Epoch {e}, Batch {b}: "
                f"MSE = {mse:.6f}"
            )


def train_client(
    model_server,
    features,
    labels,
    learning_rate,
    batch_size,
    epochs,
):
    model_client = copy.deepcopy(model_server)
    optimizer = torch.optim.SGD(
        model_client.parameters(),
        lr=learning_rate,
    )

    loss_fn = nn.CrossEntropyLoss()

    # Fixed batch ordering for this initial experiment.
    for epoch in range(epochs):
        for start in range(0, len(features), batch_size):
            x_batch = features[start:start + batch_size]
            y_batch = labels[start:start + batch_size]

            optimizer.zero_grad()

            outputs = model_client(x_batch)
            loss = loss_fn(outputs, y_batch)

            loss.backward()
            optimizer.step()

    return model_client


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Experiment configuration
    num_samples = 32
    input_shape = (1, 8, 8)
    num_classes = 10
    batch_size = 8
    epochs = 2
    learning_rate = 0.01

    # Generate synthetic client data.
    features = torch.rand(
        num_samples,
        *input_shape,
        device=device,
    )

    labels = torch.randint(
        0,
        num_classes,
        (num_samples,),
        device=device,
    )

    # Initialize server model.
    model_server = SmallCNN().to(device)

    # Train actual client.
    model_client = train_client(
        model_server,
        features,
        labels,
        learning_rate,
        batch_size,
        epochs,
    )

    # TEST A: Differentiable simulation
    dummy_batches, label_batches, params_sim = test_simulation(
        model_server,
        labels,
        num_samples,
        input_shape,
        batch_size,
        epochs,
        learning_rate,
        device,
    )

    # TEST B: Gradient flow
    test_gradient_flow(
        model_server,
        model_client,
        dummy_batches,
        label_batches,
        learning_rate,
        epochs,
    )

    # TEST C: Reconstruction
    reconstructed_batches, loss_history = test_reconstruction(
        model_server,
        model_client,
        features,
        labels,
        learning_rate,
        batch_size,
        epochs,
        input_shape,
        device,
    )

    # TEST D: Reconstruction quality
    test_reconstruction_quality(
        features,
        reconstructed_batches,
        batch_size,
    )

    print("\n========== ALL TESTS COMPLETED ==========")


if __name__ == "__main__":
    main()


