"""Capture three native Edge heads on fixed, persisted NavSafe histories for drift.py.

Rows must use plugin/edge_adapter.py's prepare_input payload, with persistent
RGB paths and additional scene, group, ctx fields. ctx follows the 41-value
layout in research/REPRODUCE.md. The fixed-state tracker is an approximation,
not a rollout. Only the native prediction inputs go to the model.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    rows, groups, seen = [], {}, set()
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            c, t, g = r["scene"], r["frame"], r["group"]
            if not isinstance(c, str) or not c.strip() or c != c.strip():
                raise ValueError("invalid scene")
            if type(t) is not int or t < 8 or (t - 8) % 5 or (c, t) in seen:
                raise ValueError(f"invalid or duplicate decision at {c}/{t}")
            seen.add((c, t))
            if g not in ("source", "keep", "control") or groups.setdefault(c, g) != g:
                raise ValueError(f"invalid or inconsistent group for {c}")
            for key, shape in (("hist", (20, 3)), ("ctx", (41,))):
                x = np.asarray(r[key])
                if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
                    raise ValueError(f"invalid {key} at {c}/{t}")
            m = np.asarray(r["ctx"][31:36])
            if not m[0] or not np.isin(m, [0, 1]).all() or (m[1:] > m[:-1]).any():
                raise ValueError("valid ticks must be a nonempty prefix")
            if not isinstance(r["nav"], str) or not r["nav"].strip():
                raise ValueError("missing navigation")
            rgb = path.parent / r["rgb"]
            x = np.load(rgb, allow_pickle=False, mmap_mode="r")
            if x.ndim != 4 or not x.size or x.shape[-1] != 3 or x.dtype != np.uint8:
                raise ValueError("expected uint8 [images,height,width,3] RGB")
            for key in ("ids", "ts"):
                v = np.asarray(r[key])
                if v.shape != (len(x),) or v.dtype.kind not in "iu":
                    raise ValueError(f"{key} is not aligned to images")
            file_hash = sha(rgb)
            digest.update(
                json.dumps(dict(r, rgb=file_hash), sort_keys=True, allow_nan=False).encode() + b"\n"
            )
            rows.append(dict(r, rgb=str(rgb), rgb_sha256=file_hash))
    if not rows:
        raise ValueError("empty probe set")
    return rows, digest.hexdigest()


def native(gpu):
    import torch

    from edge_io import hp, load, pack
    from evaluate import install_head
    from research.reference.supervision import lqr

    torch.cuda.set_device(gpu)
    model = load(os.environ["WE_MODEL"])

    @torch.inference_mode()
    def predict(row, seed):
        x = pack(row)
        torch.manual_seed(row["frame"])  # native evaluation seed 0 + frame
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs = hp.to_device(hp.prepare_model_inputs(x, model.config, model.tokenizer), "cuda")
            xyz, _, _, extra = model.sample_trajectories_from_data(
                inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                num_traj_sets=1,
                max_generation_length=256,
                diffusion_kwargs={
                    "inference_step": 10,
                    "generator": torch.Generator(device="cuda").manual_seed(seed),
                },
                return_extra=True,
            )
        xy = xyz[0, 0, 0, :, :2].double()
        if xy.shape != (64, 2) or not torch.isfinite(xy).all():
            raise ValueError("invalid native plan")
        ctx = xy.new_tensor(row["ctx"])[None, :]
        cmd, pace = lqr(xy[None, :, :], ctx)
        vector = torch.cat((pace, cmd[:, :, 0], cmd[:, :, 1]), dim=1)[0]
        tokens = extra["generated_ids"].detach().cpu().contiguous().numpy()
        return vector.cpu().numpy(), hashlib.sha256(tokens.tobytes()).hexdigest()

    return lambda path: install_head(model, path), predict


def capture(args, backend=native):
    if args.out.exists():
        raise FileExistsError(args.out)
    seeds = args.noise_seeds
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("need at least two distinct uint32 seeds")
    if (
        len(set(args.arms)) != 3
        or any(not s or s != s.strip() for s in args.arms)
        or args.order_seed < 0
    ):
        raise ValueError("invalid arms or order seed")
    rows, probe_digest = read_rows(args.rows)
    commands = np.empty((3, len(rows), len(seeds), 11), np.float64)
    install, predict = backend(args.gpu)
    heads, text_hashes = [], {}
    for a, path in enumerate(args.heads):
        heads.append(install(path))
        for i, row in enumerate(rows):
            if sha(row["rgb"]) != row["rgb_sha256"]:
                raise ValueError("probe RGB changed during capture")
            for j, seed in enumerate(seeds):
                v, tokens = predict(row, seed)
                if np.shape(v) != (11,) or not np.isfinite(v).all():
                    raise ValueError("invalid tracker output")
                if text_hashes.setdefault(i, tokens) != tokens:
                    raise ValueError(
                        f"text tokens changed at row {i}, arm {args.arms[a]}, seed {seed}"
                    )
                commands[a, i, j] = v
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as f:
        np.savez(
            f,
            commands=commands,
            mask=[r["ctx"][31:36] for r in rows],
            scene=[r["scene"] for r in rows],
            group=[r["group"] for r in rows],
            frame=[r["frame"] for r in rows],
            arm=args.arms,
            order_seed=args.order_seed,
            noise_seed=seeds,
            head_sha256=heads,
            probe_sha256=probe_digest,
            text_sha256=[text_hashes[i] for i in range(len(rows))],
        )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, required=True, help="fixed parent observations in JSONL")
    p.add_argument(
        "--heads", type=Path, nargs=3, required=True, help="exported parent left right .pt"
    )
    p.add_argument("--arms", nargs=3, required=True, help="names in matching head order")
    p.add_argument("--order-seed", type=int, required=True)
    p.add_argument("--noise-seeds", type=int, nargs="+", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="new NPZ")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse()
    capture(args)
    print("Wrote", args.out)
