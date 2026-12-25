"""Build and lock P1–P3 jobs without accessing post-training outcomes or private assets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
ONE = "h2h3/stage1/"
OLD = "h2h3/stage15/results/"
BASE = "5dd51b6e9ae91832673b73f0828897be282c8430"
PINS = {
    ONE + "design/choices.csv": "479e87b9374e5d1677f97a1f3676e0b2eaacc60770c4c69337123c130147f2d5",
    ONE + "design/cases.csv": "52281bd73e448571e091920e1809213c84f0ed322ba0bfd7b8584efec292e504",
    ONE + "audit/teachers.csv": "23e06f62f7b3c7026a8bead1e64548f425dd564896c0f48236f3773dabfa81e0",
    ONE + "design/G00.json": "83b061dac81234520654420b9ae1f753dfa315dda2436b64c6ded4bd10fa7562",
    OLD + "D/pairs.csv": "25564a755d9d97fb0e1dc6dd782e745870e1d3427207077399c0af12c02eb76f",
    OLD + "D/teachers.csv": "a6b5c453fec0f687f43367012ff70f640281fd78aaa43bb908836e2572da18ae",
    OLD + "B/checkpoints.csv": "1e8e6a0c10a0ad6422b7e760d9c375e7ee2263b9f2f4a5ca0f1d1712a7f949d5",
    OLD + "D/catalog.csv": "f004fa4f328581a512846637b5a1832d903f000c8a46b97790fae0d5d5242338",
    "recipe.json": "ff41b50697e77fbe5310fed38014973af9248288dac214f436de67d133dce2e9",
}
SEEDS = (1222240, 1222241)
ARMS = ("A", "B", "Bp", "AB", "ABp")
FIELDS = ("key", "status", "aa", "xx", "yy", "ax", "ay")
LIMITS = dict(p2_updates=1100, p3_updates=3000, native_episodes=84, gpu_hours=8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable(*parts):
    return hashlib.sha256("/".join(map(str, ("compat-v1", *parts))).encode()).hexdigest()


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, fields=None):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def seal(folder, **meta):
    files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    meta.update(base=BASE, tool=sha(Path(__file__)), files=files, limits=LIMITS)
    with (folder / "lock.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def inputs():
    for path, digest in PINS.items():
        require(sha(RESEARCH / path) == digest, f"Source changed (use LF): {path}")
    choices = read(RESEARCH / ONE / "design/choices.csv")
    old = {(r["case"], r["candidate"]): r for r in read(RESEARCH / ONE / "audit/teachers.csv")}
    cases = {r["case"]: r for r in read(RESEARCH / ONE / "design/cases.csv")}
    teachers = read(RESEARCH / OLD / "D/teachers.csv")
    pool = {}
    for r in teachers:
        c, j = r["case"], r["idx"]
        s = old[c, j]
        require(s["sha"] == r["teacher_sha"] and s["entry"] == r["switch"], c)
        r.update(program=s["program"], drive=cases[c]["drive"])
        if r["qualified"] == "1" and float(r["ds"]) == float(r["route"]) == 100:
            pool[c, j] = r
    fixed = [(r["case"], r["G00"]) for r in choices if r["block"] == "fixed"]
    known = {(r["case"], r[k]) for r in choices for k in ("G00", "G11")}
    # One same-entry pair per drive. Prefer branches already used by L/J.
    by_drive = {}
    for p in read(RESEARCH / OLD / "D/pairs.csv"):
        c, i, j = p["case"], p["i"], p["j"]
        if (p["screen"] == "pass" and p["switch_gap"] == "0"
                and (c, i) in pool and (c, j) in pool):
            require(cases[c]["drive"] == p["drive"], c)
            by_drive.setdefault(p["drive"], []).append((c, i, j))

    def priority(item):
        c, i, j = item
        return (-sum((c, b) in known for b in (i, j)), stable("pair", *item))

    pairs = [min(by_drive[g], key=priority) for g in sorted(by_drive)]
    core = set(fixed) | {(c, x) for c, i, j in pairs for x in (i, j)}
    require(len(teachers) == 562 and len(fixed) == 31 and core <= pool.keys(), "A roster")
    require(len(pairs) == 22 and sum(map(len, by_drive.values())) == 1258, "B roster")
    for r in teachers:
        key = r["case"], r["idx"]
        r.update(core=int(key in core), historical=int(key in known))
    edges = []
    for a, ia in fixed:
        for b, i, j in pairs:
            da, db = cases[a]["drive"], cases[b]["drive"]
            if da != db:
                edges.append(dict(key=f"{a}-{ia}_{b}-{i}-{j}", a=a, ia=ia, da=da,
                                  b=b, x=i, y=j, db=db))
    keep = {}
    for v in sorted(read(RESEARCH / OLD / "D/catalog.csv"), key=lambda r: stable("keep", r["case"])):
        if (v["strict"] == "1" and v["keep_train"] == "1" and v["drive46"] == "0"
                and cases[v["case"]]["repeat_strict"] == "1"):
            keep.setdefault(v["drive"], dict(case=v["case"], drive=v["drive"]))
    require(len(keep) >= 12, "Need 12 old, repeat-success drives")
    return teachers, edges, list(keep.values())[:12]


def prepare(out):
    teachers, edges, keep = inputs()
    info = json.loads((RESEARCH / ONE / "design/G00.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    write(out / "teachers.csv", teachers)
    write(out / "edges.csv", edges)
    write(out / "keep.csv", keep)
    write(out / "root_template.csv", [dict(key=r["key"]) for r in edges], FIELDS)
    seal(out, pins=PINS, parent=info["parent_sha256"], library=info["library_sha256"])
    print("teachers", len(teachers), "core", sum(r["core"] for r in teachers),
          "edges", len(edges), "keep", len(keep))


def select(edges, observations):
    """Allocate two large contrasts and one low-conflict comparison before trial updates."""
    raw = {r["key"]: r for r in observations}
    require(len(raw) == len(observations) and set(raw) == {e["key"] for e in edges},
            "Missing, extra or duplicate P1 edges")
    eligible = []
    norms = {}
    for e in edges:
        r = raw[e["key"]]
        require(tuple(r) == FIELDS, "Wrong root.csv header")
        if r["status"] in ("missing", "zero", "invalid"):
            continue
        require(r["status"] == "ok", e["key"])
        aa, xx, yy, ax, ay = (float(r[col]) for col in FIELDS[2:])
        require(all(math.isfinite(z) for z in (aa, xx, yy, ax, ay))
                and min(aa, xx, yy) > 0, e["key"])
        for tag, sq in [((e["a"], e["ia"]), aa), ((e["b"], e["x"]), xx),
                        ((e["b"], e["y"]), yy)]:
            require(math.isclose(sq, norms.setdefault(tag, sq), rel_tol=1e-6),
                    "Inconsistent branch norm: " + str(tag))
        cx = ax / (math.sqrt(aa) * math.sqrt(xx))
        cy = ay / (math.sqrt(aa) * math.sqrt(yy))
        require(max(abs(cx), abs(cy)) <= 1.00001, "Bad Gram entries: " + e["key"])
        # Bound update-scale imbalance for the two alternative branches.
        if max(xx, yy) > 4 * min(xx, yy):
            continue
        lo, hi = sorted(((cx, e["x"]), (cy, e["y"])))
        eligible.append(dict(key=e["key"], a=e["a"], ia=e["ia"], da=e["da"],
                             b=e["b"], ib=lo[1], ibp=hi[1], db=e["db"],
                             cos_b=lo[0], cos_bp=hi[0]))
    def priority(r, quiet=False):
        x, y = r["cos_b"], r["cos_bp"]
        tie = stable("edge", r["key"])
        if quiet:
            return (x < 0, max(0, -x), y - x, tie)
        return (not (x < 0 <= y), -(max(0, -x) - max(0, -y)), x - y, tie)

    wide = sorted(eligible, key=priority)
    quiet = sorted(eligible, key=lambda r: priority(r, True))

    def allocate(index, used):
        # The highest-ranked first pair may block every complete six-drive set.
        if index == 3:
            return []
        name = ("wide1", "wide2", "quiet")[index]
        tried = set()
        for r in (quiet if name == "quiet" else wide):
            drives = frozenset((r["da"], r["db"]))
            if drives in tried or not used.isdisjoint(drives):
                continue
            tried.add(drives)
            rest = allocate(index + 1, used | drives)
            if rest is not None:
                x, y = r["cos_b"], r["cos_bp"]
                target = (x >= 0) if name == "quiet" else (x < 0 <= y)
                return [dict(group=name, sign_criterion=int(target), **r), *rest]
        return None

    chosen = allocate(0, set())
    require(chosen is not None, "Need three eligible triples on six drives, do not relax")
    return chosen


def slots(group, seed):
    """Common random numbers. A and B each get 25 slots per denoising phase."""
    for k in range(1, 101):
        n = 2 + ((k - 1) // 10 % 2)
        roles = ["A"] * n + ["B"] * (5 - n) + ["K"] * 3
        perm = sorted(range(8), key=lambda i: stable("pos", group, seed, k, i))
        for j, pos in enumerate(perm):
            token = stable("sample", group, seed, k, j)
            yield dict(group=group, seed=seed, step=k, rank=pos // 4, slot=pos % 4,
                       role=roles[j], draw_hex=token)


def queues(chosen, keep):
    p2, train, evaluate, draws = [], [], [], []
    for i, r in enumerate(chosen):
        g = r["group"]
        for arm in ("null", "B", "Bp") + (("B_repeat",) if i == 0 else ()):
            p2.append(dict(group=g, arm=arm, seed=241225, steps=100))
        for rep in (1, 2):
            for case in (r["a"], r["b"]):
                evaluate.append(dict(group=g, head="root", case=case, rep=rep, eval_seed=0))
        for seed in SEEDS:
            draws.extend(slots(g, seed))
            for arm in (ARMS if seed == SEEDS[0] else ARMS[::-1]):
                head = f"{g}_{seed}_{arm}"
                train.append(dict(group=g, head=head, arm=arm, seed=seed, steps=100,
                                  a=r["a"], ia=r["ia"], b=r["b"],
                                  ib=r["ibp"] if arm.endswith("Bp") else r["ib"],
                                  active_a=int("A" in arm), active_b=int("B" in arm)))
                for c in (r["a"], r["b"]):
                    evaluate.append(dict(group=g, head=head, case=c, rep=1, eval_seed=0))
                if arm in ("AB", "ABp"):
                    evaluate.append(dict(group=g, head=head, case=keep[i]["case"], rep=1,
                                         eval_seed=0))
    evaluate.sort(key=lambda row: 0 if row["head"] == "root" else
                  2 if row["case"] in {v["case"] for v in keep} else 1)
    require(len(evaluate) == LIMITS["native_episodes"], "Eval budget")
    require(sum(r["steps"] for r in train) == LIMITS["p3_updates"], "P3 budget")
    require(100 + sum(r["steps"] for r in p2) == LIMITS["p2_updates"], "P2 budget")
    return p2, train, evaluate, draws


def freeze(plan, gram, out):
    inputs()
    metadata = json.loads((plan / "lock.json").read_text())
    require(metadata["tool"] == sha(Path(__file__)) and metadata["pins"] == PINS, "Plan revision")
    for name in ("teachers.csv", "edges.csv", "keep.csv", "root_template.csv"):
        require(metadata["files"][name] == sha(plan / name), "Plan changed: " + name)
    digest = sha(gram)
    chosen = select(read(plan / "edges.csv"), read(gram))
    require(sha(gram) == digest, "P1 changed during lock")
    p2, train, evaluate, draws = queues(chosen, read(plan / "keep.csv"))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "triples.csv", chosen)
    write(out / "p2.csv", p2)
    write(out / "train.csv", train)
    write(out / "eval.csv", evaluate)
    write(out / "slots.csv", draws)
    seal(out, p1_root=digest, plan=sha(plan / "lock.json"))
    print("P2 branches", len(p2), "P3 heads", len(train), "eval jobs", len(evaluate))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out", type=Path)
    f = sub.add_parser("freeze")
    f.add_argument("plan", type=Path)
    f.add_argument("gram", type=Path)
    f.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.out)
    else:
        freeze(args.plan, args.gram, args.out)


if __name__ == "__main__":
    main()
