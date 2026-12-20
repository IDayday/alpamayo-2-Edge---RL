"""NavSafe adaptation of R-CSD Eq. 7-10. Future geometry never enters the VLM."""

import math

import cv2
import numpy as np
import shapely
import torch
import torch.nn.functional as F
from navsafe.core.ego_dims import EGO_LENGTH_M, EGO_WIDTH_M

from common import CFG


def signed_field(road, ref):
    # Pixel-centred 10 cm distance grid for optimization only.
    lo = ref.min(0) - 90
    hi = ref.max(0) + 90
    size = np.ceil((hi - lo) * 10).astype(int) + 1
    assert size.max() < 30000
    mask = np.zeros(tuple(size[::-1]), np.uint8)
    for poly in shapely.get_parts(shapely.intersection(road, shapely.box(*lo, *hi))):
        if poly.geom_type != "Polygon":
            continue
        rings = [
            np.rint((np.array(r.coords)[:, :2] - lo) * 10).astype(np.int32)
            for r in [poly.exterior, *poly.interiors]
        ]
        cv2.fillPoly(mask, rings, 1)
    if not mask.any():
        raise ValueError("Empty drivable raster")
    cv2.setNumThreads(1)
    sdf = (
        cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    ) * 0.1
    return lo, size, sdf


def unit(theta):
    return torch.stack((theta.cos(), theta.sin()), -1)


def perp(u):
    return torch.stack((-u[..., 1], u[..., 0]), -1)


def dot(a, b):
    return (a * b).sum(-1)


def clearance(centers, heading, boxes):
    # Separating axis test for two oriented rectangles at each future time.
    u = unit(heading).unsqueeze(-2)
    v = unit(boxes[..., 2])
    delta = boxes[..., :2] - centers.unsqueeze(-2)
    half_length, half_width = EGO_LENGTH_M / 2, EGO_WIDTH_M / 2
    a, b = boxes[..., 3] * 0.5, boxes[..., 4] * 0.5
    c = dot(u, v).abs()
    s = dot(perp(u), v).abs()
    x = dot(delta, u)
    z = torch.maximum(
        torch.maximum(
            x.abs() - half_length - a * c - b * s,
            dot(delta, perp(u)).abs() - half_width - b * c - a * s,
        ),
        torch.maximum(
            dot(delta, v).abs() - a - half_length * c - half_width * s,
            dot(delta, perp(v)).abs() - b - half_width * c - half_length * s,
        ),
    )
    # Ignore contacts whose other center lies behind the rear face of the ego.
    return z.masked_fill(x < -half_length, 1e4).amin(-1)


def project(x, path):
    a = path[:, :-1]
    v = path[:, 1:] - a
    ds = v.square().sum(-1).clamp_min(1e-10)
    delta = x[:, :, None, :] - a[:, None]
    frac = (dot(delta, v[:, None]) / ds[:, None]).clamp(0, 1)
    d2 = (delta - frac.unsqueeze(-1) * v[:, None]).square().sum(-1)
    dist, idx = d2.min(-1)
    lengths = ds.sqrt()
    arc = lengths.cumsum(-1) - lengths
    progress = (arc[:, None] + frac * lengths[:, None]).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    return (dist + 1e-9).sqrt(), progress


def connected_routes(ref, valid, ticks):
    """Use the whole contiguous recorded route without bridging invalid intervals."""
    ids = np.arange(len(ref))
    routes = []
    for i in ticks:
        assert valid[i]
        left = np.flatnonzero(~valid[:i])
        right = np.flatnonzero(~valid[i + 1 :])
        lo = left[-1] + 1 if left.size else 0
        hi = i + right[0] if right.size else len(ref) - 1
        routes.append(ref[np.clip(ids, lo, hi)])
    return np.stack(routes)


class Scene:
    def __init__(self, path, device):
        self.device = device
        with np.load(path) as g:
            self.road = shapely.from_wkb(g["road"].tobytes())
            shapely.prepare(self.road)
            ref = g["ref"].astype(float)
            self.valid = g["valid"] & np.isfinite(ref).all(1)
            self.origin = ref[self.valid][0]
            boxes = g["actors"].astype(float)
        lo, size, sdf = signed_field(self.road, ref[self.valid])
        self.lo = self.tensor(lo - self.origin)
        self.span = self.tensor((size - 1) * 0.1)
        self.field = self.tensor(sdf)[None, None]
        live = {int(f.stem.split("_")[1]): np.load(f) for f in path.parent.glob("live_*.npy")}
        width = max([boxes.shape[1], 1] + [len(a) for a in live.values()])
        boxes = np.pad(boxes, ((0, 0), (0, width - boxes.shape[1]), (0, 0)), constant_values=np.nan)
        for tick, a in live.items():
            if tick < len(boxes):
                boxes[tick] = np.nan
                boxes[tick, : len(a)] = a
        boxes[..., :2] -= self.origin
        invalid = ~np.isfinite(boxes).all(-1) | (boxes[..., 3:] <= 0).any(-1)
        boxes[invalid] = [1e4, 1e4, 0, 1, 1]
        if not boxes.shape[1]:
            boxes = np.tile([1e4, 1e4, 0, 1, 1], (len(ref), 1, 1))
        self.boxes = boxes
        self.ref = ref - self.origin

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def horizon(self, i):
        valid = self.valid[i : i + 65]
        return int(np.cumprod(valid).sum()) - 1


class Rules:
    def __init__(self, scene, space, ticks):
        self.scene = scene
        self.space = space
        tensor = scene.tensor
        self.u = torch.cat([t["actions"] for t in ticks]).to(scene.device)
        self.pose = tensor(
            np.stack([np.array(t["pose"]) - np.r_[scene.origin, 0] for t in ticks])
        ).repeat_interleave(8, 0)
        self.hist = [
            torch.cat([t["hist"][j] for t in ticks]).to(scene.device).repeat_interleave(8, 0)
            for j in (0, 1)
        ]
        self.state = space.estimate_t0_states(*self.hist)
        idx = np.array([t["tick"] for t in ticks])
        hs = np.array([min(64, scene.horizon(i)) for i in idx])
        assert min(hs) >= 40
        times = idx[:, None] + np.minimum(np.arange(65), hs[:, None])
        # The temporal window limits traffic and reference progress, not the route.
        # Avoid false corridor exits for plans ahead of the recorded car.
        path = connected_routes(scene.ref, scene.valid, idx)
        self.path = tensor(path).repeat_interleave(8, 0)
        self.h = torch.as_tensor(hs, device=scene.device).repeat_interleave(8)
        self.live = torch.arange(64, device=scene.device)[None] < self.h[:, None]
        self.refdist = tensor(
            np.linalg.norm(np.diff(scene.ref[times], axis=1), axis=-1).sum(1)
        ).repeat_interleave(8)
        self.actors = tensor(scene.boxes[times[:, 1:]])
        self.t0 = project(self.pose[:, None, :2], self.path)[1][:, 0]
        self.signs = tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * tensor(
            [EGO_LENGTH_M / 2, EGO_WIDTH_M / 2]
        )
        self.margins = tensor([0.5, 0.5, 0.5, 0]).expand(len(self.u), 4).clone()
        self.margins[:, 3] = 0.2 * self.refdist
        self.ramp = tensor(np.minimum(np.arange(1, 65) / 10, 1))

    def decode(self, action):
        s = self.space
        xyz, rot = s.action_to_traj(action, *self.hist, t0_states=self.state)
        yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0]) + self.pose[:, 2, None]
        front = unit(self.pose[:, 2, None])
        center = self.pose[:, None, :2] + front * xyz[..., 0:1] + perp(front) * xyz[..., 1:2]
        v = (
            self.state["v"][:, None]
            + (action[..., 0] * s.accel_std.to(action) + s.accel_mean.to(action)).cumsum(1) * 0.1
        )
        return center, yaw, v

    def evaluate(self, u, exact=False):
        center, yaw, v = self.decode(u)
        front = unit(yaw)
        corners = (
            center[:, :, None]
            + front[:, :, None] * self.signs[:, 0:1]
            + perp(front)[:, :, None] * self.signs[:, 1:2]
        )
        grid = 2 * (corners - self.scene.lo) / self.scene.span - 1
        road = (
            F.grid_sample(
                self.scene.field,
                grid.reshape(1, -1, 4, 2),
                align_corners=True,
                padding_mode="border",
            )
            .reshape(len(u), 64, 4)
            .amin(-1)
        )
        if exact:
            pts = corners.detach().cpu().numpy().astype(float) + self.scene.origin
            inside = shapely.contains_xy(self.scene.road, pts[..., 0], pts[..., 1]).all(-1)
            road = torch.where(
                torch.as_tensor(inside, device=u.device), road.clamp_min(0), road.clamp_max(-0.001)
            )
        dist, arc = project(center, self.path)
        end = (self.h - 1)[:, None]
        progress = arc.gather(1, end)[:, 0] - self.t0
        ps = progress - CFG["min_progress"] * self.refdist
        moved = (center - self.pose[:, None, :2]).norm(dim=-1).masked_fill(~self.live, 0).amax(1)
        stop = (self.refdist < 3) & (moved < 3)
        ps = torch.where(stop, torch.ones_like(ps), ps)
        # Same 8-candidate context shares the full edited actor track tensor.
        actors = clearance(
            center.view(-1, 8, 64, 2), yaw.view(-1, 8, 64), self.actors[:, None]
        ).reshape(len(u), 64)
        slacks = torch.stack([actors, road, CFG["corridor_m"] - dist], -1).masked_fill(
            ~self.live[..., None], 1e4
        )
        return slacks, ps, v, center, yaw


def bernstein(u):
    t = torch.linspace(0, 1, 64, device=u.device)
    return torch.stack([math.comb(5, i) * t**i * (1 - t) ** (5 - i) for i in range(6)], -1)


def check_targets(r, steps=CFG["repair_steps"]):
    u = r.u
    s, p, v, x, yaw = r.evaluate(u, True)
    minima = s.amin(1)
    finite = torch.isfinite(u).all((1, 2))
    assert finite.all() and torch.isfinite(minima).all() and torch.isfinite(p).all()
    bad = (minima[:, 0] < 0) | (minima[:, 1:] < 0.5).any(1) | (p < 0)
    send = bad | (p < r.margins[:, 3])
    accepted = torch.zeros_like(bad)
    best = u.clone()
    if send.any() and steps:
        B = bernstein(u)
        c = torch.zeros((len(u), 6, 2), device=u.device, requires_grad=True)
        claim = r.margins.clone().requires_grad_()
        opt = torch.optim.Adam([c, claim], lr=CFG["repair_lr"])
        best_loss = torch.full_like(p, float("inf"))
        prev = best_loss.clone()
        active = send.clone()
        for j in range(steps):
            opt.zero_grad(set_to_none=True)
            delta = B @ c
            candidate = u + delta
            sl, pr, vel, pos, _ = r.evaluate(candidate)
            costs = F.relu(r.ramp[None, :, None] * claim[:, None, :3] - sl).sum((1, 2)) + F.relu(
                claim[:, 3] - pr
            )
            costs = costs + 10 * F.relu(r.margins - claim).sum(1)
            lat = dot(pos - x, perp(unit(yaw)))
            costs = (
                costs
                + 0.1 * (lat.square() * r.live).sum(1)
                + 0.3 * (delta.square().sum((1, 2)) + delta.diff(dim=1).square().sum((1, 2)))
                + 10 * (F.relu(0.1 - vel).square() * r.live).sum(1)
            )
            (costs * active).sum().backward()
            with torch.no_grad():
                ok = (sl.amin((1, 2)) >= 0) & (pr >= 0) & ((vel >= 0) | ~r.live).all(1)
                better = active & ok & (costs < best_loss)
                best[better] = candidate[better]
                best_loss[better] = costs[better]
                if (j + 1) % 10 == 0:
                    active &= ~(torch.isfinite(best_loss) & (best_loss >= 0.95 * prev))
                    prev = best_loss.clone()
                    if not active.any():
                        break
            opt.step()
            with torch.no_grad():
                claim.clamp_(min=0)
        sl, pr, vel, *_ = r.evaluate(best, True)
        accepted = (
            send
            & torch.isfinite(best_loss)
            & (sl.amin((1, 2)) >= 0)
            & (pr >= 0)
            & ((vel >= 0) | ~r.live).all(1)
        )
    return (
        bad.view(-1, 8),
        accepted.view(-1, 8),
        torch.where(accepted[:, None, None], best, u).reshape(-1, 8, 64, 2),
    )
