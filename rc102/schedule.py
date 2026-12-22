"""Frozen schedules for Fast360, RC101 and the 10,000-update RC102 continuation.

The insertion order of RC101 sources is part of the recipe. RC102 sorts scene keys.
No sampler reads scores or trajectories from the current evaluation.
"""

import math
import random
from collections import Counter
from itertools import cycle
from pathlib import Path

from common import js

DEFAULTS = Path(__file__).resolve().parents[1] / "configs/rc102.json"
EXPERT = frozenset(("pdm", "tree", "outside"))
PRIORITY = frozenset(("risk", "regressed"))
REPLAY = PRIORITY | {"stable", "keep"}
PHASES = ("fast360", "warm", "full", "long")


def settings(path=DEFAULTS):
    cfg = js(Path(path))
    for p in PHASES:
        c = cfg[p]
        for name in ("steps", "batch", "experts", "warmup", "save_every"):
            if type(c[name]) is not int or c[name] < 1:
                raise ValueError(f"{p}.{name} must be a positive integer")
        if c["batch"] <= c["experts"] or not 0 < c["peak_lr"] < 1 or type(c["seed"]) is not int:
            raise ValueError(f"Invalid optimizer or batch settings for {p}")
    if (cfg["fast360"]["batch"], cfg["fast360"]["experts"]) != (4, 3):
        raise ValueError("Fast360 uses 3 rescue windows and 1 replay window")
    if not 0 < cfg["full"]["refresh_at"] < cfg["full"]["steps"]:
        raise ValueError("refresh_at must leave room for both halves")
    c = cfg["long"]
    if (
        not 0 <= c["plateau_end"] < c["steps"]
        or len(c["frame_weights"]) != 4
        or min(c["frame_weights"]) <= 0
    ):
        raise ValueError("Invalid long schedule")
    if cfg["replay"]["priority"] <= 0 or cfg["replay"]["loss_weight"] <= 0:
        raise ValueError("Replay priority and weight must be positive")
    if (cfg["inverse"]["min_steps"], cfg["inverse"]["max_steps"]) != (40, 64):
        raise ValueError("Edge expects 40 to 64 valid future ticks")
    if cfg["clip_grad"] <= 0 or cfg["weight_decay"] < 0 or cfg["loss"]["beta"] <= 0:
        raise ValueError("Invalid loss settings")
    return cfg


def rate(phase, k, cfg):
    c = cfg[phase]
    if not 1 <= k <= c["steps"]:
        raise ValueError("One-based update counter out of range")
    base = c["peak_lr"] * min(1.0, k / c["warmup"])
    if phase == "full":
        return base * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * k / c["steps"])))
    if phase == "long":
        end = c["plateau_end"]
        return base * (0.6 + 0.4 * math.cos(math.pi * max(0, k - end) / (c["steps"] - end)))
    return base


def pools(src, c):
    teachers = []
    retained = []
    for t, x in src.items():
        f = x["frames"]
        if (
            not f
            or f != sorted(set(f))
            or any(type(i) is not int or i < 8 or (i - 8) % 5 for i in f)
        ):
            raise ValueError(f"Expected ordered 2 Hz decisions for {t}")
        if x["group"] not in EXPERT | REPLAY:
            raise ValueError(f"Unknown group {x['group']}")
        (teachers if x["group"] in EXPERT else retained).append(t)
    if len(teachers) < c["experts"] or len(retained) < c["batch"] - c["experts"]:
        raise ValueError("Insufficient distinct expert or retention scenes for this batch")
    return teachers, retained


def fast(src, c):
    # Keep one decision per episode for a trajectory probe.
    train = {}
    for t, x in src.items():
        fs = x["frames"][:]
        if len(fs) >= 2:
            fs.pop(min(3, len(fs) - 1))
            train[t] = dict(x, frames=fs)
    order, retained = map(sorted, pools(train, c))
    if len(order) < 4:
        raise ValueError("Need at least four Fast360 demonstration scenes")
    rng = random.Random(c["seed"])
    rng.shuffle(order)
    rng.shuffle(retained)
    order, retained = cycle(order), cycle(retained)
    visits = Counter()
    for _ in range(c["steps"]):
        batch = []
        # Historically a fourth teacher was drawn before replacing it with replay.
        candidates = [next(order) for _ in range(4)]
        candidates[3] = next(retained)
        for t in candidates:
            j = visits[t]
            frames = train[t]["frames"]
            if train[t]["group"] in EXPERT:
                i = 0 if len(frames) < 2 or j % 3 == 0 else 1 + (j - 1 - j // 3) % (len(frames) - 1)
            else:
                i = j % len(frames)
            batch.append([t, frames[i]])
            visits[t] += 1
        yield batch


def sequence(src, n, seed, phase, cfg):
    rng = random.Random(seed)
    c = cfg[phase]
    teachers, retained = pools(src, c)
    queues = {}
    counts = Counter()

    def one(t):
        if not queues.get(t):
            fs = src[t]["frames"][:]
            rng.shuffle(fs)
            if counts[t] == 1:
                fs.remove(min(fs))
                fs.append(min(src[t]["frames"]))
            queues[t] = fs
        return [t, queues[t].pop()]

    def cost(t):
        x = src[t]
        if x["group"] in EXPERT:
            w = 1.0 if phase == "warm" else min(2.4, 1 + len(x["frames"]) / 30)
        else:
            w = cfg["replay"]["priority"] if x["group"] in PRIORITY else 1
        return counts[t] / w

    for _ in range(n):
        batch = []
        for pool, num in [(teachers, c["experts"]), (retained, c["batch"] - c["experts"])]:
            rng.shuffle(pool)
            for t in sorted(pool, key=cost)[:num]:
                counts[t] += 1
                batch.append(one(t))
        rng.shuffle(batch)
        yield batch


def refresh(src, new, base, cfg):
    """Preserve the expert order. Admit additional replay at a synchronized boundary."""
    if any(new.get(t) != x for t, x in src.items()) or any(
        new[t]["group"] in EXPERT for t in new.keys() - src.keys()
    ):
        raise ValueError("Only new retention records can join during full training")
    c = cfg["full"]
    k = c["refresh_at"]
    fresh = sequence(new, len(base) - k, c["seed"] + 1, "full", cfg)

    def teacher(t):
        return new[t]["group"] in EXPERT

    rows = []
    for a, b in zip(base[k:], fresh, strict=True):
        batch = [r for r in a if teacher(r[0])] + [r for r in b if not teacher(r[0])]
        random.Random(c["seed"] - 1 + len(rows)).shuffle(batch)
        rows.append(batch)
    counts = Counter((t, f) for b in rows for t, f in b)
    for t, x in new.items():
        if teacher(t):
            continue
        for f in x["frames"]:
            if counts[t, f]:
                continue
            candidates = [
                (counts[q, g], i, j, q, g)
                for i, b in enumerate(rows)
                if t not in {v[0] for v in b}
                for j, (q, g) in enumerate(b)
                if not teacher(q) and counts[q, g] > 1
            ]
            if not candidates:
                raise ValueError("Cannot cover all refreshed replay windows within the budget")
            _, i, j, q, g = max(candidates)
            rows[i][j] = [t, f]
            counts[q, g] -= 1
            counts[t, f] += 1
    return base[:k] + rows


def balanced(src, cfg):
    c = cfg["long"]
    teachers, retained = pools(dict(sorted(src.items())), c)
    rng = random.Random(c["seed"])
    counts = Counter()
    weights = {}
    frames = {}
    for t, x in sorted(src.items()):
        weights_by_frame = c["frame_weights"]
        frames[t] = {
            f: weights_by_frame[min(i, 3)] if x["group"] in EXPERT else 1
            for i, f in enumerate(x["frames"])
        }
        weights[t] = sum(frames[t].values()) * (
            cfg["replay"]["priority"] if x["group"] in PRIORITY else 1
        )

    def pick(pool, n):
        chosen = sorted(pool, key=lambda t: ((counts[t] + 0.5) / weights[t], rng.random()))[:n]
        for t in chosen:
            f = min(frames[t], key=lambda j: ((counts[t, j] + 0.5) / frames[t][j], rng.random()))
            counts[t] += 1
            counts[t, f] += 1
            yield [t, f]

    for _ in range(c["steps"]):
        b = list(pick(teachers, c["experts"])) + list(pick(retained, c["batch"] - c["experts"]))
        rng.shuffle(b)
        yield b


def schedule(phase, src, cfg, expanded=None):
    c = cfg[phase]
    if expanded is not None and phase != "full":
        raise ValueError("Use a refreshed manifest only with RC101 full")
    if phase == "fast360":
        batches = list(fast(src, c))
    elif phase == "long":
        batches = list(balanced(src, cfg))
    else:
        batches = list(sequence(src, c["steps"], c["seed"], phase, cfg))
        if expanded is not None:
            batches = refresh(src, expanded, batches, cfg)
            src = expanded
    for b in batches:
        if (
            len(b) != c["batch"]
            or len({t for t, _ in b}) != len(b)
            or sum(src[t]["group"] in EXPERT for t, _ in b) != c["experts"]
        ):
            raise ValueError("Invalid global update")
    return batches
