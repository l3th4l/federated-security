"""pytorchexample: A Flower / PyTorch app."""

import time
import torch
from flwr.app import ArrayRecord, Context, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    start = time.time()
    print("CLIENT: Starting training", flush=True)

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print("CLIENT: Model loaded", flush=True)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    # TODO relax to shuffle=True later 
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    # extract labels : important for the attack 
    dataset = trainloader.dataset

    if hasattr(dataset, "tensors"):
        # PyTorch TensorDataset
        labels = dataset.tensors[1]
    elif hasattr(dataset, "targets"):
        # torchvision datasets
        labels = torch.as_tensor(dataset.targets)
    elif hasattr(dataset, "column_names"):
        # Hugging Face datasets.Dataset
        if "label" in dataset.column_names:
            labels = torch.as_tensor(dataset["label"])
        elif "labels" in dataset.column_names:
            labels = torch.as_tensor(dataset["labels"])
        else:
            raise AttributeError(
                f"Could not find label column. "
                f"Available columns: {dataset.column_names}"
            )
    else:
        raise AttributeError(
            f"Cannot extract labels from dataset type {type(dataset)}"
        )

    labels = labels.to(dtype=torch.long).cpu()
    label_record = ConfigRecord({"labels": labels.tolist()})

    # Call the training function
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    print(
        f"CLIENT {partition_id}: Training finished "
        f"in {time.time() - start:.2f}s",
        flush=True
    )



    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record, "labels":  label_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
