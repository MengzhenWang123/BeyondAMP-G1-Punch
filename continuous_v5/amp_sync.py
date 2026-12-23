"""Lightweight single/multi-GPU synchronization helper for continuous_v5."""

import datetime
import hashlib
import os
import numpy as np
import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

size = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("V5_RANK", os.environ.get("RANK", "0")))
local_n = int(os.environ.get("V5_LOCAL_N", "0"))
total_n = int(os.environ.get("V5_TOTAL_N", "0"))


def configure(n_local: int):
    global local_n, total_n
    local_n = int(n_local)
    if total_n <= 0:
        total_n = local_n * size


def start(alg):
    assert torch.cuda.device_count() == 1
    if size > 1 and not dist.is_initialized():
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=size,
            timeout=datetime.timedelta(seconds=120),
        )
    if size > 1:
        for net in (alg.actor_critic, alg.discriminator):
            for p in net.parameters():
                dist.broadcast(p.data, 0)
    check(alg, "init")


def check(alg, tag):
    h = hashlib.sha256()
    for net in (alg.actor_critic, alg.discriminator):
        for p in net.parameters():
            a = p.detach().cpu().numpy()
            assert np.isfinite(a).all(), f"Non-finite parameter at {tag}"
            h.update(a.tobytes())
    norm = alg.amp_normalizer
    for a in (norm.mean, norm.var, np.array([norm.count, alg.learning_rate]), alg.amp_data.weights.detach().cpu().numpy()):
        assert np.isfinite(a).all(), f"Non-finite state at {tag}"
        h.update(a.tobytes())
    digest = h.hexdigest()
    print("V5_SYNC_CHECK", rank, tag, digest, flush=True)
    if size > 1:
        t = torch.tensor(list(h.digest()), device="cuda", dtype=torch.int32)
        ref = t.clone()
        dist.broadcast(ref, 0)
        assert torch.equal(ref, t), f"Rank {rank} diverged at {tag}"
    if tag == "final" and size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def avg(t):
    if size > 1:
        t.mul_(local_n / float(total_n))
        dist.all_reduce(t)
    return t


def reduce_grads(opt):
    if size == 1:
        return
    grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
    vals = avg(_flatten_dense_tensors(grads))
    for g, x in zip(grads, _unflatten_dense_tensors(vals, grads)):
        g.copy_(x)


def update_stats(norm, a, b):
    if size == 1:
        for t in (a, b):
            norm.update(t.cpu().numpy())
        return
    vals = torch.stack([a.mean(0), a.square().mean(0), b.mean(0), b.square().mean(0)])
    stats = avg(vals).cpu().numpy().astype(np.float64)
    for t, i in ((a, 0), (b, 2)):
        norm.update_from_moments(stats[i], np.maximum(0, stats[i + 1] - stats[i] ** 2), t.shape[0] * total_n // local_n)


def advantages(x):
    if size == 1:
        return (x - x.mean()) / (x.std() + 1e-8)
    a = x.double()
    s = avg(torch.stack([a.mean(), a.square().mean()]))
    n = x.numel() * total_n // local_n
    return (x - s[0].float()) / (((s[1] - s[0].square()).clamp_min(0) * n / (n - 1)).sqrt().float() + 1e-8)
