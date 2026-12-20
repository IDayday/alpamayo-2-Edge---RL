"""One process per GPU. Every sampler uses the same immutable pre-update policy."""

import math
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from common import js, put, save, sha
from edge_model import fingerprint, gradient, step
from rcsd_fit import load, loss


def setup():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group(
        "nccl", timeout=timedelta(minutes=90), device_id=torch.device("cuda", rank)
    )
    assert dist.get_rank() == rank
    return rank


def agreement(pol):
    fp = fingerprint(pol.m)
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, fp)
    if len(set(values)) != 1:
        raise ValueError("action heads differ")
    return fp


def train_step(pol, batch, lr, seed):
    rank = dist.get_rank()
    world = dist.get_world_size()
    pol.m.zero_grad(set_to_none=True)
    metrics = torch.zeros(1, device="cuda")
    for j in range(rank, len(batch), world):
        p, tag = batch[j]
        row = load(p)
        assert row["tag"] == tag and row["bad"].any()
        generator = torch.Generator(device="cuda").manual_seed(seed + j)
        group_loss = loss(pol, row, generator)
        group_loss.backward()
        metrics += group_loss.detach()
    g = gradient(pol) if rank < len(batch) else torch.zeros_like(pol.master)
    dist.all_reduce(g)
    dist.all_reduce(metrics)
    g.div_(len(batch))
    total = metrics.item() / len(batch)
    assert math.isfinite(total)
    norm = step(pol, g, lr)
    return total, norm


def checkpoint(root, pol, state):
    n = state["version"]
    resume = root / f"resume_{n % 2}.pt"
    save(
        resume,
        dict(
            master=pol.master.detach().cpu(),
            opt=pol.opt.state_dict(),
            version=n,
            run=state["run"],
            updates=state["updates"],
        ),
    )
    edge = root / f"edge_{n:04d}.pt"
    save(edge, pol.export(pol.snapshot()))
    meta = dict(
        run_id=state["run"],
        version=n,
        updates=state["updates"],
        snapshot=str(edge),
        sha256=sha(edge),
    )
    put(edge.with_suffix(".json"), meta)
    put(root / "current.json", dict(state, resume=str(resume), resume_sha=sha(resume), meta=meta))


def restore(root, pol):
    state = js(root / "current.json")
    path = Path(state["resume"])
    assert state["run"] == root.name and path.parent == root and sha(path) == state["resume_sha"]
    ck = load(path)
    assert all(ck[k] == state[k] for k in ("version", "run", "updates"))
    pol.master.data.copy_(ck["master"])
    pol.copy_master()
    pol.opt.load_state_dict(ck["opt"])
    assert fingerprint(pol.m) == state["model"]
    return state
