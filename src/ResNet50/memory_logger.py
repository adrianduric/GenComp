import os

import torch
import torch.distributed as dist
import wandb

MEMORY_COUNTERS = {
    "allocated": torch.cuda.memory_allocated,
    "max_allocated": torch.cuda.max_memory_allocated,
    "reserved": torch.cuda.memory_reserved,
    "max_reserved": torch.cuda.max_memory_reserved,
}


def read_memory_counters(device):
    """PyTorch's CUDA memory counters of this rank in bytes; the max_ counters cover the time since the last torch.cuda.reset_peak_memory_stats."""
    return {name: counter(device) for name, counter in MEMORY_COUNTERS.items()}


def write_memory_row(path, train_step, counters):
    """Appends one row (train_step and the counters) to this rank's memory CSV, writing the header first if the file is new."""
    new_file = not os.path.exists(path)
    with open(path, "a") as f:
        if new_file:
            f.write(",".join(["train_step", *counters]) + "\n")
        f.write(
            ",".join(str(value) for value in [train_step, *counters.values()]) + "\n"
        )


def log_memory_to_wandb(train_step, counters, device):
    """Gathers the counters of all ranks and logs rank 0's and, per counter, the maximum over the other ranks to W&B."""
    values = torch.tensor(list(counters.values()), dtype=torch.float64, device=device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        gathered = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, values)
    else:
        gathered = [values]
    gathered = torch.stack(gathered).cpu()
    if wandb.run is None or (dist.is_initialized() and dist.get_rank() != 0):
        return
    # train_step is a column of its own: the per-epoch metrics use W&B's own step counter
    payload = {"train_step": train_step}
    payload.update(
        {
            f"memory/rank0_{name}_bytes": gathered[0, i].item()
            for i, name in enumerate(counters)
        }
    )
    if len(gathered) > 1:
        other_ranks_max = gathered[1:].max(dim=0).values
        payload.update(
            {
                f"memory/other_ranks_max_{name}_bytes": other_ranks_max[i].item()
                for i, name in enumerate(counters)
            }
        )
    wandb.log(payload)


def log_memory(train_step, device, log_dir):
    """Records this rank's CUDA memory counters for the iteration that just ended, then resets the peak counters so that the next maxima cover one iteration."""
    counters = read_memory_counters(device)
    rank = dist.get_rank() if dist.is_initialized() else 0
    write_memory_row(
        os.path.join(log_dir, f"memory_rank{rank}.csv"), train_step, counters
    )
    log_memory_to_wandb(train_step, counters, device)
    torch.cuda.reset_peak_memory_stats(device)
