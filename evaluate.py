"""Run one native Edge prediction per replan, optionally loading an exported R-CSD head."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import torch

from common import CFG, js, put, sha
from edge_io import load
from rcsd_actor import boot, check, episode, terminate
from rcsd_online import online, roster


def install_head(model, path):
    meta = js(path.with_suffix(".json"))
    if sha(path) != meta["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.expert.load_state_dict(weights, strict=True)
    for k, v in model.expert.state_dict().items():
        if v.dtype != weights[k].dtype or not torch.equal(v.cpu(), weights[k]):
            raise ValueError(f"Mismatched action head tensor: {k}")
    return meta["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New evaluation directory")
    parser.add_argument(
        "--head", type=Path, help="Exported edge_XXXX.pt and adjacent .json manifest"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=52200)
    args = parser.parse_args()
    root = args.output.resolve()
    tokens = roster()
    if online(args.port):
        raise RuntimeError("Renderer port already in use")
    check(root)
    root.mkdir(parents=True)
    torch.cuda.set_device(args.gpu)
    os.environ["NAVSAFE_EVAL_SEED"] = "0"
    model = load(os.environ["WE_MODEL"])
    digest = install_head(model, args.head) if args.head else None
    put(root / "policy.json", dict(head_sha256=digest, seed=0, tokens=tokens))
    renderer = boot(root, args.gpu, args.port)
    rows = []
    try:
        for _ in range(420):
            check(root)
            if renderer.poll() is not None:
                raise RuntimeError("NuRec exited")
            if online(args.port):
                break
            time.sleep(1)
        else:
            raise TimeoutError(args.port)
        for token in tokens:
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                m = episode(
                    model,
                    root / "episodes" / token,
                    Path(tmp) / "work",
                    args.gpu,
                    args.port,
                    token,
                    0,
                    root,
                    native=True,
                )
            rows.append(m["metrics"])
        assert len(rows) == CFG["scenes"]
        report = dict(
            n=len(rows),
            ds=sum(r["driving_score"] for r in rows) / len(rows),
            successes=sum(r["success"] for r in rows),
            head_sha256=digest,
        )
        put(root / "results.json", report)
        print(report)
    finally:
        terminate(renderer)


if __name__ == "__main__":
    main()
