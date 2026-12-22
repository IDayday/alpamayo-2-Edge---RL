"""Encode a verified camera replay with the frozen collection head."""

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from common import js, put, save, sha
from edge_io import pack, rot
from edge_model import hp, unpack

from .loss import context
from .model import build_policy
from .schedule import DEFAULTS, EXPERT, REPLAY, settings


def inverse(space, hist, gt, iterations=100):
    """Fit normalized acceleration/curvature to the *executed* expert positions."""
    h = len(gt)
    if not 40 <= h <= 64 or gt.shape != (h, 2):
        raise ValueError("Need 4.0 to 6.4 seconds of positions at 10 Hz")

    state = space.estimate_t0_states(*hist)
    # Initialize from finite differences, then solve through Edge's decoded waypoints.
    d = torch.diff(gt, dim=0, prepend=torch.zeros_like(gt[:1]))
    spd = d.norm(dim=-1) * 10
    angle = torch.atan2(d[:, 1], d[:, 0])
    a = torch.diff(spd, prepend=state["v"].flatten()) * 10
    da = torch.diff(angle, prepend=state["theta"].flatten())
    curv = torch.where(spd > 0.6, torch.atan2(da.sin(), da.cos()) * 10 / spd.clamp_min(0.6), 0.0)
    initial = torch.stack([a.clamp(-6, 5), curv.clamp(-0.24, 0.24)], -1)
    mu = torch.stack([space.accel_mean, space.curvature_mean])
    std = torch.stack([space.accel_std, space.curvature_std])
    low = (torch.tensor([-9.8, -0.33]) - mu) / std
    high = (torch.tensor([9.8, 0.33]) - mu) / std
    init = ((initial - mu) / std).unsqueeze(0)
    params = init.clone().requires_grad_()
    opt = torch.optim.LBFGS(
        [params], lr=1.0, max_iter=iterations, history_size=20, line_search_fn="strong_wolfe"
    )

    def current():
        vals = params.clamp(low, high)
        act = torch.cat([vals, vals[:, -1:].expand(1, 64 - h, 2)], dim=1)
        out = space.action_to_traj(act, *hist, t0_states=state)[0][0, :h, :2]
        return act, (out - gt).square().sum(-1)

    def fn():
        opt.zero_grad(set_to_none=True)
        act, err = current()
        loss = (
            err.mean()
            + 0.001 * (act[:, 1:] - act[:, :-1]).square().mean()
            + 0.0002 * (act[:, :h] - init).square().mean()
        )
        loss.backward()
        return loss

    opt.step(fn)
    with torch.no_grad():
        act, d = current()
        assert torch.isfinite(act).all() and torch.isfinite(d).all()
        return act, float(d.max().sqrt())


@torch.no_grad()
def capture(flow, z, *, return_plan=False):
    f = z["frame"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = pack(z)
        torch.manual_seed(f)
        inputs = hp.to_device(
            hp.prepare_model_inputs(x, flow.model.config, flow.model.tokenizer), "cuda"
        )
        flow.d = d = {}
        try:
            xyz, rr, *_ = flow.model.sample_trajectories_from_data(
                inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                num_traj_sets=1,
                max_generation_length=256,
                diffusion_kwargs={
                    "inference_step": 10,
                    "generator": torch.Generator(device="cuda").manual_seed(f),
                },
                return_extra=True,
            )
        finally:
            flow.d = None
        noise = torch.randn(
            (1, 64, 2), device="cuda", generator=torch.Generator(device="cuda").manual_seed(f)
        )
    row = dict(
        frame=f,
        tick=z["tick"],
        pose=z["hist"][-1],
        hist=[x[k].cpu() for k in ("ego_history_xyz", "ego_history_rot")],
        n=d["n"],
        mask=d["mask"].cpu(),
        pos=d["pos"].cpu(),
        native=d["act"].reshape(1, 64, 2).float().cpu(),
        noise=noise.cpu(),
        kv=[(layer.keys.cpu(), layer.values.cpu()) for layer in d["cache"].layers],
    )
    if return_plan:
        return row, unpack(xyz[0, 0], rr[0, 0])[0].tolist()
    return row


@torch.no_grad()
def path_states(p, row):
    device = p.master.device
    d = context(row, device)
    grid = torch.linspace(0, 1, 11, device=device).view(11, 1, 1)
    x = row["noise"].to(device)
    states = []
    vel = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for j in range(10):
            v = p.actor.batch_velocity(p.m, d, x, grid[j : j + 1])
            states.append(x)
            vel.append(v)
            x = x + (grid[j + 1] - grid[j]) * v
    diff = float((x.cpu() - row["native"]).abs().max())
    if not math.isfinite(diff) or diff >= 0.002:
        raise ValueError(f"Parent Euler replay mismatch {diff}")
    return torch.cat(states).cpu(), torch.cat(vel).cpu(), diff


def local_truth(executed, f, pose):
    # The observation at decision f includes state f-1; tick f is the first target.
    if f < 1 or np.linalg.norm(executed[f - 1] - pose[:2]) > 0.0002:
        raise ValueError("Observation not aligned with executed prefix")
    return torch.as_tensor((executed[f : f + 64] - pose[:2]) @ rot(pose[2]), dtype=torch.float32)


def pack_geometry(cache, files, out):
    """Materialize the same per-tick replacements as rcsd_rules.Scene, once."""
    with np.load(cache / "map.npz", allow_pickle=False) as data:
        payload = {k: data[k] for k in ("actors", "ref", "road", "valid")}
    base = payload["actors"].astype(float)
    live = {
        int(Path(name).stem.split("_")[1]): np.load(cache / name, allow_pickle=False)
        for name in files
        if name.startswith("live_") and name.endswith(".npy")
    }
    if not live:
        raise ValueError("The training replay lacks live traffic")
    width = max([1, base.shape[1]] + [len(a) for a in live.values()])
    boxes = np.pad(base, ((0, 0), (0, width - base.shape[1]), (0, 0)), constant_values=np.nan)
    for tick, a in live.items():
        if a.ndim != 2 or a.shape[1] != 5 or tick < 0:
            raise ValueError("Invalid live actor shape or tick")
        if tick < len(boxes):
            boxes[tick] = np.nan
            boxes[tick, : len(a)] = a
    payload["actors"] = boxes
    np.savez(out, **payload)


def encode_case(p, space, root, case, digest, cfg):
    meta = js(case / "verified.json")
    t = meta["token"]
    if meta["source"] != digest or t != case.name or meta["group"] not in EXPERT | REPLAY:
        raise ValueError("Replay does not belong to this parent or scene")
    out = root / t
    proof = sha(case / "verified.json")
    if (out / "index.json").is_file():
        if js(out / "index.json")["proof"] != proof:
            raise ValueError("Refusing to mix replays for one scene")
        return
    out.mkdir(parents=True, exist_ok=True)
    cache = case / "camera"
    for name, h in meta["files"].items():
        folder = cache / name
        if not folder.resolve().is_relative_to(cache.resolve()) or sha(folder) != h:
            raise ValueError(f"Damaged replay {t}/{name}")
    pack_geometry(cache, meta["files"], out / "map.npz")
    executed = np.asarray(meta["executed_xy"], dtype=np.float64)
    rescue = meta["group"] in EXPERT
    records = []
    files = {}
    frames = []
    for f in meta["frames"]:
        z = js(cache / f"{f}.json")
        if z["frame"] != f:
            raise ValueError("Decision timestamp mismatch")
        z["rgb"] = str(cache / f"{f}.npy")
        raw = capture(p.actor, z)
        truth = local_truth(executed, f, raw["pose"])
        if len(truth) < 40:
            raise ValueError("Verified capture has insufficient target horizon")
        xs, vs, replay = path_states(p, raw)
        y, error = raw["native"], 0.0
        if rescue:
            y, error = inverse(space, raw["hist"], truth, cfg["max_iterations"])
            if error > cfg["max_position_error_m"] and len(truth) > 40:
                truth = truth[:40]
                y, error = inverse(space, raw["hist"], truth, cfg["max_iterations"])
        valid = math.isfinite(error) and error <= cfg["max_position_error_m"]
        records.append(dict(frame=f, h=len(truth), valid=valid, replay=replay, error=error))
        if valid:
            path = out / f"{f}.pt"
            save(
                path,
                dict(
                    raw,
                    xs=xs,
                    vs=vs,
                    target=y,
                    truth=truth,
                    h=len(truth),
                    token=t,
                    group=meta["group"],
                    source=digest,
                ),
            )
            files[str(f)] = sha(path)
            frames.append(f)
    if not frames or rescue and frames[0] != meta["frames"][0]:
        raise ValueError(f"No valid entry decision for {t}")
    put(
        out / "index.json",
        dict(
            token=t,
            group=meta["group"],
            source=digest,
            proof=proof,
            frames=frames,
            files=files,
            map_sha256=sha(out / "map.npz"),
            records=records,
        ),
    )
    print("ENCODED", t, len(frames), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replays", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--head", required=True, type=Path, help="Frozen parent used for collection")
    ap.add_argument("--config", type=Path, default=DEFAULTS)
    args = ap.parse_args()
    options = settings(args.config)
    root = args.dataset.resolve()
    root.mkdir(exist_ok=True, parents=True)
    paths = sorted(p.parent for p in args.replays.resolve().glob("*/verified.json"))
    if not paths:
        raise ValueError("No verified replays")
    digest = sha(args.head)
    p = build_policy(args.head, digest, options)
    space = copy.deepcopy(p.m.action_space).float().cpu()
    torch.set_num_threads(1)
    for case in paths:
        encode_case(p, space, root, case, digest, options["inverse"])


if __name__ == "__main__":
    main()
