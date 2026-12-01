import torch
import glob
from pytorchexample.task import Net
from pytorchexample.utils import attack

import os
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Find the first matching client update file
matching_files = sorted(
    glob.glob("attack_data/round_1_client_*.pt")
)

if not matching_files:
    raise FileNotFoundError("No files matching 'round_1_client_*' found in attack_data/")

input_file = matching_files[0]
print(f"Using file: {input_file}")

# Load recorded client update
data = torch.load(
    input_file,
    map_location="cpu",
    weights_only=True
)

# Reconstruct server model
model_server = Net().to(device)
model_server.load_state_dict(data["server_state"])

# Reconstruct client model
model_client = Net().to(device)
model_client.load_state_dict(data["client_state"])

# Retrieve original labels
labels = data["labels"].to(device)

dummy_batches, loss_history = attack(
    model_server=model_server,
    model_client=model_client,
    learning_rate=0.01,
    batch_size_client=32,
    labels=labels,
    epoch=2,
    input_shape=(3, 32, 32),
    init_mode="noise",
    max_iter=350
)

os.makedirs("reconstructions", exist_ok=True)

## save images 

print("Number of epochs:", len(dummy_batches))

for epoch_idx, epoch_batches in enumerate(dummy_batches):
    print(f"Epoch {epoch_idx}: {len(epoch_batches)} batches")
    for batch_idx, batch in enumerate(epoch_batches):
        print(
            f"  Batch {batch_idx}: "
            f"shape={batch.shape}, "
            f"min={batch.min().item():.4f}, "
            f"max={batch.max().item():.4f}"
        )

def save_reconstruction_grid(dummy_batches, output_path, nrow=8):
    images = [
        batch.detach().cpu()
        for epoch_batches in dummy_batches
        for batch in epoch_batches
        if batch.numel() > 0
    ]

    if not images:
        raise ValueError("No reconstructed images found in dummy_batches.")

    images = torch.cat(images, dim=0)

    print("Combined image tensor:", images.shape)

    if images.ndim != 4 or images.shape[0] == 0:
        raise ValueError(f"Unexpected image tensor shape: {images.shape}")

    grid = make_grid(
        images,
        nrow=nrow,
        normalize=True,
        scale_each=True,
        padding=2
    )

    print("Generated grid:", grid.shape)

    if grid.shape[1] == 0 or grid.shape[2] == 0:
        raise ValueError(f"Generated an empty grid: {grid.shape}")

    grid = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(grid)
    ax.axis("off")

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    print(f"Saved reconstruction grid to {output_path}")

client_id = os.path.basename(input_file).removesuffix(".pt")

torch.save(
    dummy_batches,
    f"reconstructions/{client_id}_reconstruction.pt"
)

torch.save(
    loss_history,
    f"reconstructions/{client_id}_loss.pt"
)

save_reconstruction_grid(
    dummy_batches,
    f"reconstructions/{client_id}_grid.png"
)
