"""Shared run configuration and atomic local artifacts."""

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

P = Path(__file__).resolve().parent


def js(p):
    return json.loads(p.read_text())


def put(p, obj):
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def save(p, obj):
    import torch

    tmp = p.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(p)


def lock(p):
    f = p.open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def load_config(path):
    c = js(Path(path))
    for key in (
        "block",
        "group",
        "batch",
        "passes",
        "scenes",
        "lanes",
        "world",
        "sweeps",
        "euler_steps",
        "repair_steps",
        "warmup",
    ):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key)
    if c["group"] != 8:
        raise ValueError("This implementation uses groups of eight candidates.")
    size = c["scenes"] + c["extra"]
    if c["scenes"] < c["block"] or c["extra"] < 0 or size % c["block"]:
        raise ValueError("Need at least one full block and an integral number of blocks per sweep.")
    if c["warmup"] >= size * c["sweeps"] // c["block"] - 1:
        raise ValueError("warmup leaves no decay schedule")
    if c["port"] < 1024 or c["port"] + c["lanes"] * c["world"] > 65536:
        raise ValueError("port range")
    return c


CFG = load_config(os.environ.get("RCSD_CONFIG", P / "configs/default.json"))
