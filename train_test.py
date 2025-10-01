import argparse
import os
import torch
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

class MLP(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, dim)
        self.fc2 = torch.nn.Linear(dim, dim)
        self.fc3 = torch.nn.Linear(dim, dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x


class Model(torch.nn.Module):
    
    def __init__(self, dim, num_layers):
        super().__init__()
        self.layers = torch.nn.ModuleList([MLP(dim) for _ in range(num_layers)])

    def forward(self, x):
        x = self.layers[0](x)
        for layer in self.layers[1:]:
            x = layer(x)
        return x


def apply_fsdp(model: Model):
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for layer in model.layers:
        fully_shard(
            layer,
            mp_policy=mp_policy,
            reshard_after_forward=True,
        )
    fully_shard(
        model,
        mp_policy=mp_policy,
        reshard_after_forward=True,
    )

def train(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    print(f"Training with rank {local_rank} and world_size {world_size}")
    
    
    torch.cuda.set_device(local_rank)
    
    print(f"Setting model to {local_rank} device")
    model = Model(args.dim, args.num_layers)
    
    print("Applying fsdp")
    apply_fsdp(model)
    
    print("starting training")
    for i in range(args.n_iters):
        
        x = torch.randn(1, args.dim).to("cuda")
        
        y = model(x) 
        
        y.sum().backward()
        
        print(f"Iteration {i} done")
    
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run distributed all-reduce test.")
    parser.add_argument("--dim", type=int, default=128, help="Dimension for the test matrix.")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of layers for the test matrix.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for the test matrix.")
    parser.add_argument("--n_iters", type=int, default=5, help="Number of iterations to time.")
    

    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    
    train(args)
    
