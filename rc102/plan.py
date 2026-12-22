"""Freeze per-phase inputs, parent identity and the global decision schedule."""

import argparse
import re
from collections import Counter
from pathlib import Path

from common import js, put, sha

from .schedule import DEFAULTS, EXPERT, PHASES, schedule, settings


def inventory(root, roster=None):
    subset = js(roster) if roster and roster.suffix == ".json" else None
    names = (
        list(subset)
        if subset is not None
        else (
            roster.read_text().split()
            if roster
            else sorted(p.parent.name for p in root.glob("*/index.json"))
        )
    )
    if not names or len(set(names)) != len(names):
        raise ValueError("Use a nonempty roster with each scene exactly once")
    src = {}
    for t in names:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", t):
            raise ValueError("Invalid scene key")
        directory = (root / t).resolve()
        if directory.parent != root.resolve():
            raise ValueError("Invalid scene directory")
        x = js(directory / "index.json")
        if x["token"] != t or not re.fullmatch(r"[a-f0-9]{64}", x["source"]):
            raise ValueError("Corrupt source index")
        if set(map(str, x["frames"])) != set(x["files"]):
            raise ValueError("Window index is incomplete")
        if subset is not None:
            wanted = subset[t]
            if not wanted or wanted != sorted(set(wanted)) or not set(wanted) <= set(x["frames"]):
                raise ValueError(
                    f"Reference decisions missing for {t}. Check replay and inverse quality."
                )
            x["frames"] = wanted
            x["files"] = {str(f): x["files"][str(f)] for f in wanted}
        for name in ["map.npz"] + [f"{f}.pt" for f in x["frames"]]:
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        src[t] = {k: x[k] for k in ("group", "frames", "map_sha256", "files", "proof", "source")}
    if len({x["source"] for x in src.values()}) != 1:
        raise ValueError("Different collection weights in one replay pool")
    return src


def make_plan(dataset, head, phase, cfg, roster=None, expanded=None):
    src = inventory(dataset, roster)
    final = inventory(dataset, expanded) if expanded is not None else None
    batches = schedule(phase, src, cfg, final)
    src = final or src
    parent = sha(head)
    origin = next(iter(src.values()))["source"]
    if phase in ("fast360", "warm") and origin != parent:
        raise ValueError("This phase must start from the collection head")
    record = head.with_suffix(".json")
    if record.exists():
        meta = js(record)
        if meta["sha256"] != parent:
            raise ValueError("Corrupt input head")
        if phase in ("full", "long") and meta.get("phase") in ("warm", "full", "long"):
            if meta["collection"] != origin:
                raise ValueError("Wrong collection parent")
            if meta["phase"] != {"full": "warm", "long": "full"}[phase] or not meta["final"]:
                raise ValueError("Expected the final checkpoint of the preceding phase")
    visits = Counter((t, f) for b in batches for t, f in b)
    entries = [visits[t, min(x["frames"])] for t, x in src.items() if x["group"] in EXPERT]
    stats = dict(
        scenes=len(src),
        updates=len(batches),
        distinct=len(visits),
        windows=sum(len(x["frames"]) for x in src.values()),
        visits=sum(visits.values()),
        expert_visits=sum(v for (t, _), v in visits.items() if src[t]["group"] in EXPERT),
        min_entry_visits=min(entries),
        max_entry_visits=max(entries),
    )
    return dict(
        version=1,
        phase=phase,
        initial=parent,
        collection=origin,
        settings=cfg,
        sources=src,
        batches=batches,
        summary=stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, help="New study JSON")
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--phase", choices=PHASES, default="long")
    parser.add_argument("--config", type=Path, default=DEFAULTS)
    parser.add_argument(
        "--roster", type=Path, help="Ordered scene list, or JSON mapping scenes to decision frames"
    )
    parser.add_argument(
        "--expanded", type=Path, help="All scene keys after the RC101 replay refresh"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = make_plan(
        args.dataset, args.head, args.phase, settings(args.config), args.roster, args.expanded
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    put(args.output, plan)
    print(plan["summary"], flush=True)
    print("STUDY", sha(args.output))


if __name__ == "__main__":
    main()
