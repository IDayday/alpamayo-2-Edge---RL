"""Train the original full action head from a sealed schedule on one machine."""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from common import js, lock, put, save, sha
from edge_model import gradient

from .loss import WindowStore, objective
from .model import build_policy, step
from .schedule import rate


def signature(p, world):
    sig = hashlib.sha256(p.master.detach().cpu().numpy().tobytes()).hexdigest()
    if world > 1:
        hashes = [None] * world
        dist.all_gather_object(hashes, sig)
        if len(set(hashes)) > 1:
            raise ValueError("Rank weights diverged")
    return sig


def restore(folder, digest, p, world, rank):
    record = folder / "resume.json"
    if not record.exists():
        return 0
    meta = js(record)
    file = folder / meta["file"]
    if meta["study"] != digest or meta["world"] != world or sha(file) != meta["sha256"]:
        raise ValueError("Resume state incompatible with this study or world size")
    state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    if state["study"] != digest or state["k"] != meta["k"]:
        raise ValueError("Wrong resume payload")
    with torch.no_grad():
        p.master.copy_(state["master"])
        p.copy_master()
    p.opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"][rank][0])
    torch.cuda.set_rng_state(state["rng"][rank][1])
    if signature(p, world) != meta["master"]:
        raise ValueError("FP32 master digest mismatch")
    return state["k"]


def checkpoint(folder, study, digest, p, k, rank, world):
    sig = signature(p, world)
    states = [(torch.get_rng_state(), torch.cuda.get_rng_state())]
    if world > 1:
        local = states[0]
        states = [None] * world
        dist.all_gather_object(states, local)
    if rank == 0:
        final = k == len(study["batches"])
        d = folder / f"u{k:05d}"
        d.mkdir(exist_ok=True)
        out = d / "head.pt"
        save(out, p.export(p.snapshot()))
        record = dict(
            phase=study["phase"],
            updates=k,
            sha256=sha(out),
            initial=study["initial"],
            collection=study["collection"],
            study=digest,
            master=sig,
            final=final,
        )
        put(out.with_suffix(".json"), record)
        # Two alternating slots keep the previous committed state usable after a crash.
        prev = js(folder / "resume.json")["file"] if (folder / "resume.json").exists() else None
        target = folder / ("state1.pt" if prev == "state0.pt" else "state0.pt")
        save(
            target,
            dict(
                k=k,
                study=digest,
                optimizer=p.opt.state_dict(),
                master=p.master.detach(),
                rng=states,
            ),
        )
        put(
            folder / "resume.json",
            dict(file=target.name, k=k, study=digest, world=world, master=sig, sha256=sha(target)),
        )
        if final:
            put(folder / "result.json", record)
    if world > 1:
        dist.barrier()


def run(args, rank, world):
    study = js(args.study)
    digest = sha(args.study)
    phase = study["phase"]
    cfg = study["settings"]
    c = cfg[phase]
    if (
        study["version"] != 1
        or len(study["batches"]) != c["steps"]
        or c["batch"] % world != 0
        or world > c["batch"]
    ):
        raise ValueError("World size must divide the fixed global batch")
    if world > 1 and dist.get_rank() != rank:
        raise ValueError("Use single-node ranks")
    root = args.output
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        lease = lock(root / "trainer.lock")
        index = root / "study.json"
        if index.exists() and js(index) != dict(study=digest, world=world):
            raise ValueError("Output belongs to another study")
        if (root / "result.json").exists():
            raise FileExistsError("Already completed")
        put(index, dict(study=digest, world=world))
    if world > 1:
        dist.barrier()
    data = WindowStore(args.dataset, study["sources"], study["collection"])
    torch.manual_seed(c["seed"])
    p = build_policy(args.head, study["initial"], cfg)
    start = restore(root, digest, p, world, rank)
    if start == c["steps"]:
        if rank == 0:
            path = root / f"u{start:05d}" / "head.pt"
            info = js(path.with_suffix(".json"))
            if info["sha256"] != sha(path) or info["study"] != digest:
                raise ValueError("Invalid last head")
            put(root / "result.json", info)
        return
    for k in range(start + 1, c["steps"] + 1):
        if any((root / name).exists() for name in ("STOP", "PAUSE", "ABORT")):
            raise InterruptedError(f"Stopped at the previous saved checkpoint, before {k}")
        batch = study["batches"][k - 1]
        if len(batch) != c["batch"] or len(set(t for t, _ in batch)) != len(batch):
            raise ValueError("Corrupt global batch")
        items = batch[rank::world]
        p.m.zero_grad(set_to_none=True)
        sums = torch.zeros(2, device=p.master.device)
        for t, f in items:
            raw, group, geom = data.read(t, f)
            loss, risk = objective(p, raw, group, geom, phase, cfg)
            (loss / len(items)).backward()
            sums += torch.stack([loss.detach(), risk]) / len(items)
            del raw, loss, risk
        g = gradient(p)
        if world > 1:
            dist.all_reduce(g)
            g.mul_(1 / world)
            dist.all_reduce(sums)
            sums.div_(world)
        lr = rate(phase, k, cfg)
        norm = step(p, g, lr, cfg["clip_grad"])
        values = sums.tolist()
        if not all(map(math.isfinite, values + [norm])) or norm <= 0:
            raise FloatingPointError(f"Invalid training step {k}")
        if rank == 0:
            rec = dict(k=k, lr=lr, loss=values[0], safety=values[1], grad=norm, batch=batch)
            with (root / "updates.jsonl").open("a") as log:
                print(json.dumps(rec, allow_nan=False), file=log)
            if k <= 4 or k % 10 == 0:
                print("UPDATE", k, values, norm, lr, flush=True)
        if k == 4 and world > 1:
            signature(p, world)
        if k % c["save_every"] == 0 or k == c["steps"]:
            checkpoint(root, study, digest, p, k, rank, world)
    if rank == 0:
        lease.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("study", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--head", type=Path, required=True)
    args = ap.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    try:
        run(args, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
