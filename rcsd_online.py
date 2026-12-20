"""Fresh-policy R-CSD for NavSafe, single shared-memory host with eight GPUs."""

import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist

from common import CFG, js, lock, put
from edge_model import build, fingerprint
from rcsd_actor import boot, check, episode, terminate
from rcsd_dist import agreement, checkpoint, restore, setup, train_step
from rcsd_fit import difficulty, passes, prepare

BLOCKS_PER_SWEEP = (CFG["scenes"] + CFG["extra"]) // CFG["block"]
N = CFG["sweeps"] * BLOCKS_PER_SWEEP


def roster():
    bundles = Path(os.environ["NAVSAFE_DATA_ROOT"]) / "full_test"
    tokens = sorted(f.parent.name for f in bundles.glob("*/manifest.json"))
    if len(tokens) != CFG["scenes"]:
        raise ValueError(
            f"Expected {CFG['scenes']} complete scenes under {bundles}, found {len(tokens)}"
        )
    return tokens


def schedule(tokens, version, stats):
    # 17 full blocks, then a block containing the final eight and eight revisits.
    epoch, k = divmod(version, BLOCKS_PER_SWEEP)
    r = random.Random(CFG["seed"] + epoch)
    pool = tokens.copy()
    r.shuffle(pool)
    size = CFG["block"]
    batch = pool[k * size : (k + 1) * size]
    chooser = random.Random(CFG["seed"] + 10000 + version)
    available = [t for t in tokens if t not in batch and t in stats]
    while len(batch) < size:
        weights = [
            difficulty(stats[t]["m"] / stats[t]["n"], stats[t]["f"] / stats[t]["n"])
            for t in available
        ]
        t = chooser.choices(available, weights)[0]
        available.remove(t)
        batch.append(t)
    assert len(set(batch)) == size
    return batch


def rate(v):
    if v < CFG["warmup"]:
        return CFG["peak_lr"] * (v + 1) / CFG["warmup"]
    x = (v - CFG["warmup"]) / (N - 1 - CFG["warmup"])
    return CFG["peak_lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * x)))


def monitor(root, stop):
    samples = deque()
    while not stop.is_set():
        try:
            a = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                timeout=8,
            )
            values = list(map(int, a.split()))
            assert len(values) >= CFG["world"]
            now = time.time()
            samples.append((now, values))
            while samples[0][0] < now - 925:
                samples.popleft()
            out = {"time": now, "util": values}
            for sec in (300, 900):
                window = [v for ts, v in samples if ts >= now - sec]
                if now - samples[0][0] >= sec and len(window) >= 0.9 * sec / 15:
                    out[str(sec)] = [round(sum(v) / len(v), 1) for v in zip(*window)]
            with (root / "gpu.jsonl").open("a") as f:
                print(json.dumps(out), file=f)
        except Exception as e:
            print("MONITOR_ERROR", repr(e), flush=True)
        stop.wait(15)


def online(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def collect(root, work, block, state, tokens, pol, rank, port, render, model_lock):
    torch.cuda.set_device(rank)
    v = state["version"]
    for i, t in enumerate(tokens):
        done = work / f"{i}.json"
        if done.exists():
            continue
        try:
            handle = lock(work / f"{i}.lock")
        except BlockingIOError:
            continue
        with handle:
            if done.exists():
                continue
            seed = CFG["seed"] + v * 1000 + i
            tag = dict(run=root.name, version=v, model=state["model"], slot=i, token=t)
            for trial in range(3):
                check(root)
                if render.poll() is not None:
                    raise RuntimeError("renderer exited")
                folder = block / f"{i:02d}_{t}_{time.time_ns()}"
                cache = work / str(i)
                if cache.exists():
                    shutil.rmtree(cache)
                print("COLLECT", v, i, rank, t, trial, flush=True)
                try:
                    m = episode(pol.actor, folder, cache, rank, port, t, seed, root, model_lock)
                    with model_lock:
                        data = prepare(cache, pol.m.action_space, tag, seed + 500)
                    for p in cache.glob("[0-9]*.pt"):
                        p.unlink()
                    row = dict(
                        tag=tag,
                        rank=rank,
                        folder=folder.name,
                        seed=seed,
                        score=m["metrics"]["driving_score"],
                        **data,
                    )
                    put(folder / "targets.json", row)
                    put(done, row)
                    print("TARGETS", v, i, rank, t, data["counts"], flush=True)
                    break
                except InterruptedError:
                    raise
                except Exception:
                    traceback.print_exc()
                    if trial == 2:
                        raise
                    torch.cuda.empty_cache()
                    time.sleep(5)


def train_block(root, state, work, block, tokens, pol, rank):
    v = state["version"]
    counts = Counter()
    items = []
    for i, t in enumerate(tokens):
        row = js(work / f"{i}.json")
        tag = dict(run=root.name, version=v, model=state["model"], slot=i, token=t)
        assert row["tag"] == tag
        counts.update(row["counts"])
        stats = state["stats"].setdefault(t, dict(n=0, m=0.0, f=0.0))
        stats["n"] += 1
        for key in ("m", "f"):
            stats[key] += row[key]
        items.extend((work / str(i) / name, tag) for name in row["files"])
    assert (
        counts["mixed"] == len(items)
        and counts["eligible"] == len(items) + counts["all_good"] + counts["no_positive"]
    )
    if not items:
        raise RuntimeError("No supervised decisions in block")
    lr = rate(v)
    start = time.time()
    if not rank:
        put(
            block / "batch.json",
            dict(tokens=tokens, counts=counts, lr=lr, version=v, model=state["model"]),
        )
    seen = 0
    means = [0.0] * CFG["passes"]
    for epoch, batch in passes(items, CFG["seed"] + v, CFG["batch"], CFG["passes"]):
        check(root)
        step = state["updates"] + 1
        loss, norm = train_step(pol, batch, lr, CFG["seed"] + step * 100)
        seen += len(batch)
        means[epoch] += loss * len(batch) / len(items)
        state["updates"] = step
        if not rank:
            rec = dict(
                time=time.time(),
                version=v,
                epoch=epoch,
                step=step,
                groups=len(batch),
                loss=loss,
                grad=norm,
                lr=lr,
            )
            with (block / "steps.jsonl").open("a") as f:
                print(json.dumps(rec, allow_nan=False), file=f)
            if seen == len(batch) or step % 25 == 0:
                print("UPDATE", rec, flush=True)
    assert seen == len(items) * CFG["passes"]
    fp = agreement(pol)
    assert fp != state["model"]
    state.update(version=v + 1, model=fp)
    if not rank:
        put(
            block / "trained.json",
            dict(
                seconds=time.time() - start,
                loss_by_pass=means,
                seen=seen,
                model=fp,
                updates=state["updates"],
            ),
        )
        checkpoint(root, pol, state)
        print("PUBLISHED", v + 1, state["updates"], len(state["stats"]), counts, means, flush=True)


def run(root, rank):
    gpu = rank
    assert dist.get_world_size() == CFG["world"]
    ports = [CFG["port"] + rank + lane * CFG["world"] for lane in range(CFG["lanes"])]
    assert not any(map(online, ports))
    tokens = roster()
    local = Path("/dev/shm") / ("rcsd_" + root.name)
    stop = threading.Event()
    if rank == 0:
        _guard = lock(root / "owner.lock")
        config = dict(config=CFG, tokens=tokens, blocks=N)
        if (root / "config.json").exists():
            assert js(root / "config.json") == config
        else:
            put(root / "config.json", config)
        local.mkdir(exist_ok=True)
        assert not local.is_symlink() and local.resolve() == local
        owner = local / "owner.json"
        if not owner.exists():
            assert not list(local.iterdir())
            put(owner, dict(root=str(root)))
        assert js(owner)["root"] == str(root)
        threading.Thread(target=monitor, args=(root, stop), daemon=True).start()
    dist.barrier()
    renderers = {}
    model_lock = threading.Lock()
    try:
        for port in ports:
            renderers[port] = boot(root, gpu, port)
        pol = build()
        if (root / "current.json").exists():
            state = restore(root, pol)
        else:
            state = dict(
                version=0, updates=0, run=root.name, stats={}, model=fingerprint(pol.actor.ref)
            )
        assert agreement(pol) == state["model"]
        for _ in range(420):
            check(root)
            if all(map(online, ports)):
                break
            assert all(p.poll() is None for p in renderers.values())
            time.sleep(1)
        else:
            raise TimeoutError(port)
        for v in range(state["version"], N):
            check(root)
            pol.publish(pol.snapshot())
            assert fingerprint(pol.actor.m) == state["model"]
            batch = schedule(tokens, v, state["stats"])
            block = root / "blocks" / f"{v:03d}"
            work = local / f"b{v}"
            if not rank:
                if work.exists():
                    shutil.rmtree(work)
                work.mkdir()
                block.mkdir(exist_ok=True, parents=True)
                put(
                    block / "schedule.json",
                    dict(version=v, tokens=batch, source=state["model"], time=time.time()),
                )
            dist.barrier()
            # Two independent environments share an immutable model, never its mutable KV hook.
            with ThreadPoolExecutor(max_workers=len(ports)) as pool:
                futures = [
                    pool.submit(
                        collect, root, work, block, state, batch, pol, rank, port, proc, model_lock
                    )
                    for port, proc in renderers.items()
                ]
                for future in futures:
                    future.result()
            dist.barrier()
            train_block(root, state, work, block, batch, pol, rank)
            if (v + 1) % BLOCKS_PER_SWEEP == 0:
                assert all(state["stats"][t]["n"] >= (v + 1) // BLOCKS_PER_SWEEP for t in tokens)
            dist.barrier()
            if not rank:
                shutil.rmtree(work)
            dist.barrier()
        if not rank:
            assert sum(r["n"] for r in state["stats"].values()) == N * CFG["block"]
            put(root / "TRAINED.json", js(root / "current.json")["meta"])
    finally:
        stop.set()
        for proc in renderers.values():
            terminate(proc)


def interrupt(signum, frame):
    raise InterruptedError(signum)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Run directory. Existing compatible runs resume automatically."
    )
    root = parser.parse_args().output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    check(root)
    signal.signal(signal.SIGTERM, interrupt)
    rank = setup()
    try:
        run(root, rank)
    finally:
        dist.destroy_process_group()
