"""Expand the historical training-only curriculum against a verified NavSafe roster."""

import argparse
import hashlib
from pathlib import Path

from common import js, put

from .schedule import DEFAULTS, EXPERT


def expand(catalog, reference):
    ids = sorted(catalog)
    if (
        len(set(ids)) != 280
        or len(ids) != 280
        or hashlib.sha256("".join(ids).encode()).hexdigest() != reference["catalog_sha256"]
    ):
        raise ValueError(
            "Roster differs from the archived 280. Mine new pools without --selection."
        )

    def pool(key):
        result = {}
        for i, g, fs, hint in reference[key]:
            t = ids[i]
            if t in result:
                raise ValueError("Duplicate episode in training curriculum")
            rec = dict(group=g, frames=fs)
            if g in EXPERT:
                rec.update(starts=[fs[0]], prior=hint)
                if key == "fast360":
                    rec["pdm_only"] = True
            result[t] = rec
        return result

    return pool("fast360"), pool("pool")


def write_lists(evaluation, out, reference):
    meta = js(evaluation / "policy.json")
    early, pool = expand(meta["tokens"], reference)
    ids = sorted(meta["tokens"])
    out.mkdir(parents=True, exist_ok=False)
    put(out / "fast360.json", early)
    put(out / "pool.json", pool)
    warm = {ids[k]: pool[ids[k]]["frames"][:count] for k, count in reference["warm_prefix"]}
    full = {ids[k]: pool[ids[k]]["frames"] for k in reference["initial_order"]}
    for name, selection in [("fast360", early), ("complete", pool)]:
        put(out / f"{name}_frames.json", {t: x["frames"] for t, x in selection.items()})
    put(out / "warm_frames.json", warm)
    put(out / "full_frames.json", full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_lists(args.evaluation, args.output, js(DEFAULTS.with_name("rc102_curriculum.json")))


if __name__ == "__main__":
    main()
