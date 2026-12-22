"""Training-only supervision. The deployed policy is still model.expert."""

from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from common import sha
from rcsd_rules import Rules, Scene

from .schedule import EXPERT, PRIORITY


def context(raw, device):
    cache = DynamicCache()
    for i, (k, v) in enumerate(raw["kv"]):
        cache.update(k.to(device), v.to(device), i)
    if cache.get_seq_length() != raw["n"]:
        raise ValueError("Wrong VLM cache length")
    return dict(cache=cache, n=raw["n"], pos=raw["pos"].to(device), mask=raw["mask"].to(device))


def safety_loss(slack, reference, cfg):
    """Demand no less clearance than the target, capped by a finite margin."""
    margin = reference.new_tensor([cfg["actor_margin_m"], cfg["road_margin_m"]])
    deficit = F.relu(torch.minimum(reference.detach(), margin) - slack)
    return (deficit.mean(0) + cfg["peak_deficit"] * deficit.amax(0)).sum()


@lru_cache(maxsize=4)
def geometry(path, device):
    return Scene(path, device)


def clearance_pair(space, geometry_path, raw, prediction, target, h):
    scene = geometry(geometry_path, prediction.device)
    if scene.horizon(raw["tick"]) < 40:
        return None
    # Reuse the original eight-candidate scene evaluator; the first two are a pair.
    u = torch.cat([prediction, target]).repeat(4, 1, 1)
    rules = Rules(scene, space, [dict(raw, actions=u)])
    slacks = rules.evaluate(u, False)[0][:2, : min(40, h), :2]
    return slacks[0], slacks[1]


def denoising_loss(v, reference_v, native, target, h, cfg):
    """One local endpoint estimate on ten frozen parent states, in action space."""
    grid = torch.linspace(0, 1, 11, device=v.device).view(11, 1, 1)
    change = v - reference_v
    estimate = native + (change * grid.diff(dim=0)).sum(0, keepdim=True)
    steps = torch.arange(h, device=v.device)
    weights = 1.0 + 3.0 * (steps < 5) + 1.0 * (steps < 20)
    delta = target - native
    field = F.smooth_l1_loss(
        change[:, :h], delta[:, :h].expand(10, -1, -1), reduction="none", beta=cfg["beta"]
    )
    return (field.mean((0, 2)) * weights).sum() / weights.sum(), estimate


def tracking_loss(pred, desired, cfg):
    pos = F.smooth_l1_loss(pred, desired, reduction="none", beta=cfg["beta"]).mean(-1)
    return 0.4 * pos[:10].mean() + 0.4 * pos[:30].mean() + 0.2 * pos.mean()


def objective(p, raw, group, path, phase, settings):
    """Forward and differentiate only the full Edge action head.

    Rescue targets use the trajectory executed by the expert. Replay targets use
    the unmodified parent plan even when the executed trajectory deviated from it.
    """
    cfg = settings["loss"]
    h = raw["h"]
    device = p.master.device
    hist = [x.to(device) for x in raw["hist"]]
    native, y, xs, vs = (raw[k].to(device) for k in ("native", "target", "xs", "vs"))
    d = context(raw, device)
    times = torch.linspace(0, 1, 11, device=device).view(11, 1, 1)[:-1]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        v = p.actor.batch_velocity(p.m, d, xs, times)
    field, u = denoising_loss(v, vs, native, y, h, cfg)
    space = p.m.action_space

    def decode(x):
        return space.action_to_traj(x, *hist)[0][0, :h, :2]

    desired = raw["truth"].to(device) if group in EXPERT else decode(native).detach()
    track = tracking_loss(decode(u), desired, cfg)
    value = field + cfg["trajectory"] * track
    risk = value.new_zeros(())
    pair = clearance_pair(space, path, raw, u, y, h)
    if pair is not None:
        risk = safety_loss(*pair, cfg)
        value = value + cfg["clearance"] * risk
    if phase == "fast360" and group == "regressed":
        value = value * 2.0
    if phase != "fast360" and group in PRIORITY:
        value = value * settings["replay"]["loss_weight"]
    return value, risk.detach()


class WindowStore:
    """Read immutable tensor files from an index. Verify each file once per rank."""

    def __init__(self, root, sources, source_digest):
        self.root = Path(root).resolve()
        self.sources = sources
        self.parent = source_digest
        self.verified = set()

    def checked(self, path, digest):
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Window path outside dataset")
        if (path, digest) not in self.verified:
            if sha(path) != digest:
                raise ValueError(f"Damaged window or map {path.name}")
            self.verified.add((path, digest))
        return path

    def read(self, t, f):
        row = self.sources[t]
        directory = self.root / t
        geom = self.checked(directory / "map.npz", row["map_sha256"])
        path = self.checked(directory / f"{f}.pt", row["files"][str(f)])
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (raw["token"], raw["frame"], raw["source"], raw["group"]) != (
            t,
            f,
            self.parent,
            row["group"],
        ):
            raise ValueError("Mismatched parent, group, scene or decision frame")
        h = raw["h"]
        if (
            not 40 <= h <= 64
            or raw["truth"].shape != (h, 2)
            or any(raw[k].shape != (10, 64, 2) for k in ("xs", "vs"))
            or any(raw[k].shape != (1, 64, 2) for k in ("native", "target"))
        ):
            raise ValueError("Invalid Edge training example")
        return raw, row["group"], geom
