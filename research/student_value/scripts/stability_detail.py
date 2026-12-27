"""Descriptive follow-up on frozen S1 rows only. No ranking or decisions are changed."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import csv
import gzip
import json
import math
import statistics

SRC = Path(__file__).resolve().parents[1] / "results" / "S1" / "estimation"
DEST = SRC.parent / "stability_detail"
METHODS = ("PAD", "CUPID_P", "PAD_P", "CENTER", "FM")


def read(name):
    with (SRC / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (DEST / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    return math.fsum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def directions():
    records = {}
    for path in sorted((SRC / "raw").glob("directions.*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for row in map(json.loads, f):
                records[row["method"], row["fold"], row["half"]] = row
    split = {(int(r["fold"]), int(r["half"])): r for r in read("calibration_sets")}
    table = []
    for method in METHODS:
        for fold in range(5):
            a, b = [records.get((method, fold, h)) for h in (1, 2)]
            if not a or not b:
                continue
            table.append(dict(method=method, fold=fold, cal1=split[fold, 1]["cal"],
                              cal2=split[fold, 2]["cal"],
                              feedback_cos=cosine(a["u"], b["u"]),
                              adjusted_cos=cosine(a["x"], b["x"])))
    return table


def preferences():
    scores = defaultdict(list)
    for row in read("scores"):
        scores[row["case"]].append(row)
    result = []
    for r in read("selection"):
        c, m = r["case"], r["method"]
        menu = scores[c]
        if m not in METHODS or len(menu) < 2 or not r["half1"] or not r["half2"]:
            continue
        pairs = same = ties = 0
        for s, t in combinations(menu, 2):
            x, y = [float(s[f"{m}_half{h}"]) - float(t[f"{m}_half{h}"]) for h in (1, 2)]
            if not x or not y:
                ties += 1
                continue
            pairs += 1
            same += (x > 0) == (y > 0)
        result.append(dict(method=m, case=c, drive=r["drive"], branches=len(menu),
                           same_first=int(r["half1"] == r["half2"]),
                           uniform_first=1 / len(menu), non_tied_pairs=pairs,
                           tied_either=ties, same_order=same,
                           pair_agreement=same / pairs if pairs else None))
    return result


def describe(directions, rows):
    summary = {}
    for m in METHODS:
        d = [r for r in directions if r["method"] == m]
        t = [r for r in rows if r["method"] == m]
        a = [r["pair_agreement"] for r in t if r["pair_agreement"] is not None]
        info = dict(menus=len(t), scenarios_with_non_ties=len(a),
                    observed_first=sum(r["same_first"] for r in t),
                    expected_first_uniform=math.fsum(r["uniform_first"] for r in t),
                    mean_within_menu_agreement=statistics.mean(a) if a else None,
                    tied_candidate_pairs=sum(r["tied_either"] for r in t))
        for key in ["feedback_cos", "adjusted_cos"]:
            if d:
                v = [r[key] for r in d]
                info[key] = dict(min=min(v), median=statistics.median(v), max=max(v))
        summary[m] = info
    return summary


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    d, rows = directions(), preferences()
    write("directions", d)
    write("menus", rows)
    report = json.dumps(describe(d, rows), indent=2)
    (DEST / "summary.json").write_text(report + "\n")
    print(report)
