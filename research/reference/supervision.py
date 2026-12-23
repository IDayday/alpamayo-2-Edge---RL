"""Differentiable five-tick tracking and native action-head losses.

All functions below are training-only. Inputs follow ALGORITHM.md. Discrete
nearest segments and valid masks are held fixed during local differentiation.
The tensors describe the action head, not the rendered scene or a safety check.
"""

import math

import torch
import torch.nn.functional as F

# Edge's 6.4 s timing and NavSafe XY pacing.
A0, A1 = 0.02902694707164455, 0.6810426736454882
K0, K1 = 0.0002692167976330542, 0.026148280660833106
# Native loader converts the four action-space buffers to bfloat16.
A0, A1, K0, K1 = torch.tensor([A0, A1, K0, K1], dtype=torch.bfloat16).float().tolist()


def integrate(action, state):
    acc = action[..., 0] * A1 + A0
    k = action[..., 1] * K1 + K0
    v0 = state[..., :1]
    h0 = state[..., 1:2]
    v = torch.cat([v0, v0 + torch.cumsum(acc * 0.1, -1)], -1)
    angle = torch.cat(
        [h0, h0 + torch.cumsum(k * v[..., :-1] * 0.1, -1) + torch.cumsum(k * acc * 0.005, -1)], -1
    )

    def distance(u):
        return torch.cumsum(v[..., :-1] * u[..., :-1] * 0.05, -1) + torch.cumsum(
            v[..., 1:] * u[..., 1:] * 0.05, -1
        )

    return torch.stack((distance(angle.cos()), distance(angle.sin())), -1), v[..., 1:]


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def lqr(xy, ctx, speeds=None, origin=True):
    """B, T, (forward, left) -> B, 5, (normalized right steer, normalized throttle)."""
    B, L, _ = xy.shape
    if origin:
        xy = F.pad(xy, (0, 0, 1, 0))
        L += 1
    delta = ctx[:, 0]
    st = ctx[:, 1:21].view(B, 5, 4)
    ego, heading, v = st[:, :, :2], st[:, :, 2], st[:, :, 3]
    ds = torch.diff(xy, dim=1).norm(dim=-1)
    pace = ds.sum(-1, keepdim=True) * 0.8 / 6.4
    target = pace if speeds is None else speeds
    # Single pass near-duplicate deletion from TrajectoryTracker._clean_path.
    good = ds > 1.0e-3
    N = good.sum(1)
    ids = torch.arange(L, device=xy.device)
    order = torch.where(F.pad(good, (1, 0), value=True), ids[None, :], L).sort(dim=1).values
    pos = torch.minimum(ids[None, :], N[:, None])
    clean = xy.gather(1, order.gather(1, pos)[..., None].expand(-1, -1, 2))
    seg = clean[:, 1:] - clean[:, :-1]
    lens = seg.norm(dim=-1)
    valid = ids[None, :-1] < N[:, None]
    safe = lens.clamp_min(1.0e-9)
    tangent = seg / safe[..., None]
    # Avoid atan2(0,0) on pads. A zero-length surviving segment is ignored.
    angle = torch.atan2(tangent[:, :, 1], torch.where(lens > 1.0e-12, tangent[:, :, 0], 1.0))
    curv = F.pad(wrap(angle[:, 1:] - angle[:, :-1]) / safe[:, :-1], (0, 1))
    curv = torch.where(ids[None, :-1] + 1 < N[:, None], curv, 0.0)
    rel = ego[:, :, None] - clean[:, None, :-1]
    ratio = ((rel * seg[:, None]).sum(-1) / safe[:, None].square()).clamp(0.0, 1.0)
    dist = (rel - ratio[..., None] * seg[:, None]).square().sum(-1)
    idx = dist.masked_fill(~valid[:, None], float("inf")).argmin(-1)
    tang = tangent.gather(1, idx[..., None].expand(-1, -1, 2))
    disp = ego - clean.gather(1, idx[..., None].expand(-1, -1, 2))
    lat = disp[:, :, 1] * tang[:, :, 0] - disp[:, :, 0] * tang[:, :, 1]
    head = heading - angle.gather(1, idx)
    ticks = torch.arange(10, device=xy.device, dtype=xy.dtype) * 0.1
    steps = (idx[:, :, None] + torch.arange(10, device=xy.device)).clamp_max(L - 2)
    k = curv.gather(1, steps.flatten(1)).view(B, 5, 10)
    stop = (v <= 0.2) & (target <= 0.2)
    a = torch.where(stop, v.new_tensor(0.5), v.new_tensor(10.0 / 11.0)) * (target - v)
    acceleration = torch.where(a >= 0, a / 3.0, a / 5.0).clamp(-1, 1)
    # Degenerate paths dispatch to the separate proportional speed controller.
    positive = (target > 1.0e-6) & (v <= target + 1.0e-9)
    brake = ((target < 0.25) & ~positive) | ((target > 1.0e-6) & (v > 2.0 * target))
    fallback = torch.where(
        brake,
        -1.0,
        torch.where(target < v, 0.5 * (target - v), 5.0 * (target - v)).clamp(-1.0, 1.0),
    )
    acceleration = torch.where(N[:, None] > 0, acceleration, fallback)
    # Exact triangular LQR reduction. downstream[n] = sum_{j>n} v_j dt.
    u = (v[..., None] + a[..., None] * ticks).clamp_min(0.0) * 0.1
    total = u.sum(-1)
    downstream = total[..., None] - u.cumsum(-1)
    yaw = (u / 2.8).sum(-1)
    sy = (u * downstream / 2.8).sum(-1)
    cy = (u * downstream * k).sum(-1)
    ch = (u * k).sum(-1)
    by = (u * ticks * downstream / 2.8).sum(-1)
    bh = (u * ticks / 2.8).sum(-1)
    den = 1.0 + 10.0 * (by.square() + bh.square())
    steer = []
    for i in range(5):
        e = wrap(head[:, i] + torch.atan(0.5 * torch.tan(delta)))
        y = lat[:, i] + total[:, i] * e + sy[:, i] * delta - cy[:, i]
        h = wrap(e + yaw[:, i] * delta - ch[:, i])
        new = (delta - (by[:, i] * y + bh[:, i] * h) / den[:, i]).clamp(-0.6, 0.6)
        delta = torch.where(N > 0, new, delta)
        steer.append(torch.where(N > 0, -delta / 0.6, 0.0))
    return torch.stack((torch.stack(steer, 1), acceleration), 2), pace


def ctrl_residual(xy, ctx):
    z, pace = lqr(xy, ctx)
    cmd = ctx[:, 21:31].view(-1, 5, 2)
    mask = ctx[:, 31:36]
    speed = ctx[:, 36:41].mean(1, keepdim=True)
    e = (z - cmd) * mask[..., None]
    return torch.cat([(pace - speed) / 0.8, e[:, :, 0] / 0.085, e[:, :, 1] / 0.15], 1)


def coeff(t):
    return t.new_tensor([0.25, 0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05])


def weights(y):
    return coeff(y)[None, :] / torch.sqrt(1 + (y / 2.5) ** 2)


def response_rows(native, feature, state, ctx, repair, mass):
    """Return Jacobian, desired correction and weights for each observed decision.

    native is [batch,64,2], feature is [batch,64,hidden], state is [batch,2].
    ctx is [batch,41]. repair marks expert decisions. mass is the sampling weight.
    For the selection problem use sqrt(alpha) on BOTH the Jacobian and the target.
    For native updates use alpha/mass on the sampled rows.
    """
    u = native.detach().double().requires_grad_(True)
    s = state.detach().double()
    ctx = ctx.detach().double()
    correction = repair.bool()
    xy, v = integrate(u, s)
    residual = ctrl_residual(xy, ctx)
    nominal = residual.detach()
    desired = torch.where(correction[:, None], -nominal, 0.0)
    h = F.pad(feature.detach().double(), (0, 1), value=1.0)
    d = torch.stack(
        [torch.autograd.grad(z.sum(), u, retain_graph=True)[0] for z in residual.unbind(1)], 1
    )
    features = torch.einsum("bdta,btp->bdap", d, h).flatten(2)
    assert torch.isfinite(features).all() and torch.isfinite(residual).all()
    # A speed of zero is a singular point for a polygonal inverse steering map.
    # Suppress directions whose derivative is ill-conditioned instead of amplifying them.
    reliability = (25.0 / features.norm(dim=-1).clamp_min(25.0)).square()
    active = torch.cat([ctx.new_ones((len(ctx), 1)), ctx[:, 31:36], ctx[:, 31:36]], -1)
    wt = mass.double()
    alpha = wt[:, None] * weights(desired) * reliability * active
    return features.float(), desired.float(), alpha.float(), nominal.float(), reliability.float()


def controller_loss(u, b):
    xy, vs = integrate(u, b["s"])
    ref, oldv = integrate(b["native"], b["s"])
    residual = ctrl_residual(xy, b["ctx"])
    keep_base = ctrl_residual(ref, b["ctx"])
    dev = residual - torch.where(b["repair"][:, None], 0.0, keep_base)
    return (
        b["alpha"] * F.smooth_l1_loss(dev, torch.zeros_like(dev), beta=1.0, reduction="none")
    ).sum(-1)


def track_gradient(u, b):
    t = u.detach().requires_grad_(True)
    ell = controller_loss(t, b)
    # The controller operates independently per example. A sum gives one
    # independent gradient for each (64,2) action tensor.
    (g,) = torch.autograd.grad(ell.sum(), t)
    return ell.detach(), g, g.flatten(1).norm(dim=1)


def bound_track(u, b, cap):
    ell, g, z = track_gradient(u, b)
    scale = cap / z.clamp_min(cap)
    signal = g * scale[:, None, None]
    correction = ((u - u.detach()) * signal).sum((1, 2))
    return ell + correction, torch.stack(
        [(z > cap).float().mean(), scale.mean(), z.max(), signal.flatten(1).norm(dim=1).max()]
    )


def losses(b, u, v, cfg):
    assert cfg["mode"] == "tracking"
    limit = cfg["cap"]
    if limit > 0:
        track, clip = bound_track(u, b, limit)
    else:
        track = controller_loss(u, b)
        clip = u.new_zeros(4)
    repair = b["repair"]
    xy, vs = integrate(u, b["s"])
    ref, oldv = integrate(b["native"], b["s"])
    delta = (u - b["native"]).square().mean((1, 2))
    field = v.square().mean((1, 2, 3))
    inv = F.relu(F.relu(-vs) - F.relu(-oldv)).square().mean(-1)
    guard = 0.065 * (delta + field) + 0.15 * inv
    shape = ((xy[:, :40] - b["xy"]).norm(dim=-1) * b["valid"]).sum(-1) / b["valid"].sum(
        -1
    ).clamp_min(1)
    stable = cfg["preserve"] * (
        track + 0.55 * field + 0.45 * delta + 0.05 * (xy - ref).norm(dim=-1).mean(1)
    )
    loss = torch.where(repair, track + guard, stable) * b["weight"]
    feat = torch.stack(
        [
            loss,
            track * repair,
            track * (~repair),
            shape * repair,
            field * repair,
            field * (~repair),
            repair.float(),
            delta,
        ],
        -1,
    ).mean(0)
    return loss.mean(), torch.cat([feat.detach(), clip])


def rate(k, cfg):
    return (
        cfg["lr"]
        * min(k / cfg["warm"], 1.0)
        * (0.6 + 0.4 * math.cos(math.pi * max(0.0, 1.0 - (cfg["steps"] - k) / cfg["cool"])))
    )


def denoising_ids(n, k, device="cpu"):
    return torch.tensor(
        [((10 * j) // n + k) % 10 for j in range(n)], device=device, dtype=torch.long
    )


def packed_endpoint(parent_action, new_field, parent_field):
    """Cached-state linearized endpoint. Both fields are [batch,steps,64,2]."""
    if new_field.shape != parent_field.shape or new_field.ndim != 4 or new_field.shape[1] < 1:
        raise ValueError("Mismatched denoising fields")
    change = new_field.float() - parent_field.detach().float()
    if parent_action.shape != change[:, 0].shape:
        raise ValueError("Mismatched endpoint")
    return parent_action.detach() + change.mean(1), change
