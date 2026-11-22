"""Small single-node distributed helpers for offline study scripts."""

from __future__ import annotations

import hashlib
import os
from datetime import timedelta


def layout() -> tuple[int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    if world < 1 or not 0 <= rank < world or not 0 <= local < local_world or local_world != world:
        raise ValueError("仅支持合法的单机多 GPU 进程布局")
    return rank, world, local


def setup_cuda() -> tuple[int, int, int]:
    import torch

    rank, world, local = layout()
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        raise RuntimeError(f"请求 {world} 张 GPU，但可见设备不足")
    if world > 1:
        import torch.distributed as dist

        torch.cuda.set_device(local)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl", timeout=timedelta(minutes=30), device_id=torch.device("cuda", local)
            )
        if dist.get_world_size() != world or dist.get_rank() != rank:
            raise RuntimeError("分布式进程组与启动参数不一致")
    return rank, world, local


def partition(items: list, rank: int, world: int) -> list:
    if world < 1 or not 0 <= rank < world:
        raise ValueError("分片参数无效")
    return items[rank::world]


def sum_values(values: list[float]) -> list[float]:
    rank, world, local = layout()
    if world == 1:
        return values
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("多 GPU 汇总前需要初始化进程组")
    tensor = torch.tensor(values, dtype=torch.float64, device=f"cuda:{local}")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def assert_replicas_synchronized(model) -> str | None:
    """Hash the full state in bounded chunks; fail before evaluating divergent replicas."""
    _, world, local = layout()
    if world == 1:
        return None
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError("校验多卡模型前需要初始化进程组")
    checksum = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        checksum.update(name.encode("utf-8") + b"\0")
        checksum.update(f"{tensor.dtype}:{tuple(tensor.shape)}".encode("ascii") + b"\0")
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        for offset in range(0, raw.numel(), 8 * 1024 * 1024):
            checksum.update(raw[offset : offset + 8 * 1024 * 1024].cpu().numpy().tobytes())
    payload = torch.tensor(list(checksum.digest()), dtype=torch.uint8, device=f"cuda:{local}")
    received = [torch.empty_like(payload) for _ in range(world)]
    dist.all_gather(received, payload)
    if any(not torch.equal(received[0], other) for other in received[1:]):
        raise RuntimeError("四卡模型参数不一致，停止验证与模型选择；请检查 DDP 梯度同步")
    return checksum.hexdigest()


def barrier() -> None:
    _, world, local = layout()
    if world > 1:
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("多 GPU 同步前需要初始化进程组")
        dist.barrier(device_ids=[local])


def shutdown() -> None:
    if layout()[1] > 1:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
