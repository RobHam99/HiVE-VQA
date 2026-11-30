import os

import torch
import torch.distributed as dist


def setup_dist(distributed):
    """Set up single-GPU or distributed (DDP) training. Returns (rank, local_rank).

    distributed=True expects the script to be launched with ``torchrun``, which
    sets RANK / WORLD_SIZE / LOCAL_RANK in the environment.
    distributed=False runs a single process on cuda:0."""
    launched_with_torchrun = "LOCAL_RANK" in os.environ
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if distributed and not launched_with_torchrun:
        raise RuntimeError(
            "Config has 'distributed: true' but the script was not launched with torchrun. "
            "Use: torchrun --nproc_per_node=<num_gpus> <script>.py --config <config>"
        )
    if not distributed and world_size > 1:
        raise RuntimeError(
            f"Config has 'distributed: false' but the script was launched with {world_size} processes. "
            "Set 'distributed: true' in the config, or launch with: python <script>.py --config <config>"
        )

    if not distributed:
        return 0, 0

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    return rank, local_rank


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def cleanup_dist():
    if is_distributed():
        dist.destroy_process_group()


def barrier():
    if is_distributed() and dist.get_world_size() > 1:
        dist.barrier()
