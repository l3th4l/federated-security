
import os
import torch

from flwr.serverapp.strategy import FedAvg


class AttackFedAvg(FedAvg):
    def __init__(self, output_dir="attack_data", **kwargs):
        super().__init__(**kwargs)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.server_state = None

    def configure_train(self, server_round, arrays, config, grid):
        # Save the global model distributed to clients this round.
        self.server_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in arrays.to_torch_state_dict().items()
        }

        return super().configure_train(
            server_round, arrays, config, grid
        )

    def aggregate_train(self, server_round, replies):
        
        print(
            f"SERVER: Received replies for round {server_round}",
            flush=True
        )
        
        replies = list(replies)
        
        print(f"SERVER: Number of replies: {len(replies)}", flush=True)

        for msg in replies:
            if msg.has_error():
                continue

            client_state = (
                msg.content["arrays"].to_torch_state_dict()
            )
            labels = torch.tensor(
                msg.content["labels"]["labels"],
                dtype=torch.long            
            )

            node_id = msg.metadata.src_node_id

            torch.save(
                {
                    "server_state": self.server_state,
                    "client_state": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in client_state.items()
                    },
                    "labels": labels.detach().cpu(),
                },
                os.path.join(
                    self.output_dir,
                    f"round_{server_round}_client_{node_id}.pt",
                ),
            )

        # Continue with ordinary FedAvg aggregation.
        return super().aggregate_train(server_round, replies)

