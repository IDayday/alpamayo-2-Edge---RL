"""Select a supplemental research roster by source. Never load a scene or a score."""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import sys

COUNT = 150
SEED = 241224


def drive(log):
    # A WorldEngine unit appends the anchor to the end of a bounded log.
    return log.rsplit("_", 2)[0]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def choose(groups):
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    # Prefer earlier shuffled drives; reserve an attainable size in the suffix.
    sizes = [len(groups[g]) for g in keys]
    attainable = [0] * (len(keys) + 1)
    attainable[-1] = 1
    for j in reversed(range(len(keys))):
        suffix = attainable[j + 1]
        attainable[j] = suffix | (suffix << sizes[j])
    need = COUNT
    for j, (key, size) in enumerate(zip(keys, sizes)):
        if size <= need and (attainable[j + 1] >> (need - size)) & 1:
            yield key
            need -= size
    if need:
        raise ValueError("No whole-source allocation reaches the requested size")


def register(trace, out, development, external):
    lists = trace / "lists"
    pool = records(lists / "navsafe_edits_300.csv")
    source_history = {
        drive(r["unit"])
        for name in ("sjc55_110_edits_170.csv", "sjc55_110_originals_600.csv")
        for r in records(lists / name)
    }
    groups = defaultdict(list)
    for r in pool:
        key = drive(r["unit"])
        if key not in development and key not in external:
            groups[key].append(r)
    allocation = list(choose(groups))
    public, private = [], []
    for i, key in enumerate(allocation, 1):
        for r in sorted(groups[key], key=lambda row: row["task_id"]):
            row = dict(case=f"t{len(public)+1:03d}", source=f"g{i:03d}",
                       original_split=r["split"], sjc_training_edit=int(r["in_sjc55_110"]),
                       sjc_training_source=int(key in source_history))
            public.append(row)
            private.append(dict(row, task_id=r["task_id"], unit=r["unit"],
                                anchor=r["anchor"], recipe=r["recipe"], adapter=r["adapter"],
                                physical_height=r["physical_height"]))
    write_csv(lists / "student_value_150.csv", private)
    (lists / "student_value_150.txt").write_text("".join(r["task_id"] + "\n" for r in private))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "panel.csv", public)
    design = dict(
        data="SJC TRACE300", source="IDayday/VLA-AD", branch="data",
        folder="sjc-trace300-20261227", role="supplemental_development", seed=SEED,
        grouping="original drive, including all edits and derived windows",
        selection="sorted eligible drives, Python Random shuffle, take whole drives in order "
                  "when an exact completion remains possible; sorted task IDs within each drive",
        excluded="all drives in D or the frozen WorldEngine external roster",
        original_edits=len(pool), eligible_edits=sum(map(len, groups.values())),
        eligible_drives=len(groups), selected_edits=len(public), selected_drives=len(allocation),
        original_splits=dict(Counter(r["original_split"] for r in public)),
        selected_sjc_training_edits=sum(r["sjc_training_edit"] for r in public),
        selected_edits_with_sjc_source_history=sum(r["sjc_training_source"] for r in public),
        selection_inputs="source identifiers alone, history flags for reporting only",
        registered_after="S3", replaces_split=False, fresh_confirmation=False, evaluations=0)
    (out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(json.dumps(design))


if __name__ == "__main__":
    # The local mapping is private. The only D field used is the source log name.
    legacy = Path(os.environ["Y"])
    development = {drive(r["log"]) for r in json.loads((legacy / "reports/root/rows.json").read_text()).values()}
    world = json.loads((legacy / "cross/design/roster.json").read_text())["world"]
    external = {drive(r["id"]) for r in world.values() if r["split"] == "test"}
    register(Path(sys.argv[1]), Path(os.environ["OUT"]) / "external/trace300", development, external)
