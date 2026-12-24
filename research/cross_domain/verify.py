"""Recompute the public snapshot from the exported tables, without model weights."""
import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-6, rel_tol=0):
        raise ValueError((x, y))


def paired(values, labels, expected):
    labels, idx = np.unique(labels, return_inverse=True)
    counts = np.bincount(idx)
    totals = np.bincount(idx, weights=values)
    draws = np.random.default_rng(20261224).integers(len(labels), size=(10000, len(labels)))
    ci = np.quantile(totals[draws].sum(1) / counts[draws].sum(1), [.025, .975])
    np.testing.assert_allclose(ci, expected["ci"], atol=1e-6, rtol=0)
    close(np.mean(values), expected["delta"])
    assert len(labels) == expected["groups"] and len(values) == expected["n"]


def check_domain(domain, label, budget, sizes):
    base = f"formal/{label}"
    settings = read("settings.json")
    cfg = settings["domains"][domain]
    rank = read("selection/rank.json")[domain]
    assert cfg["winner"] == rank["rank"][0]
    assert sum(cfg["steps_by_round"]) == budget
    pilots = rows(f"experts/{label}/all_pilots.csv")
    assert len(pilots) == len(cfg["pilots"]) == (15 if domain == "hugsim" else 18)
    for row in pilots:
        run = cfg["pilots"][row["配置"]]
        assert run["config"]["initial"] == settings["initial_edge_sha256"]
        assert run["config"]["steps"] == 1000
        assert run["config"]["recipe"] == json.loads(row["配方"])
        assert run["evaluation_sha256"] == row["评测指纹"]
        close(run["score"], row["HDS" if domain == "hugsim" else "EPDMS 下界"])
    roster = rows(f"{base}/roster.csv")
    assert Counter(r["split"] for r in roster) == sizes
    assert len({r["scene"] for r in roster}) == len(roster)
    train = {r["group"] for r in roster if r["split"] == "train"}
    assert all(r["group"] not in train for r in roster if r["split"] != "train")
    stages = rows(f"{base}/stages.csv")
    records = rows(f"{base}/scenes.csv")
    assert len(stages) == len(cfg["completed"])
    prev = settings["initial_edge_sha256"]
    for i, (stage, completed) in enumerate(zip(stages, cfg["completed"]), 1):
        c = completed["config"]
        assert c["initial"] == prev == stage["initial"]
        assert c["round"] == i and c["recipe"] == cfg["recipe"]
        assert c["steps"] == cfg["steps_by_round"][i-1] == int(stage["steps"])
        assert c["seed"] == 1222239 + i and c["choice"] == "axisEither"
        assert c["cap"] == completed["calibration"]["quantiles"]["0.95"]
        assert c["batch"] == 16 and c["world"] == 8 and c["depth"] == 5
        assert int(stage["updates"]) == sum(cfg["steps_by_round"][:i])
        assert completed["release"] == stage["weight"]
        prev = completed["release"]
        subset = [x for x in records if int(x["round"]) == i]
        ids = {r["scene"] for r in roster if r["split"] == "train"
               and (domain == "hugsim" or int(r["shard"]) == i)}
        assert len(subset) == len(ids) == int(stage["scenes"])
        assert {r["key"] for r in subset} == ids
        for tag in ("repair", "prefix", "retain"):
            assert sum(int(r[tag]) for r in subset) == c["draws"][tag] == int(stage[tag])
        assert c["draws"]["retain"] == 6 * c["steps"]
        assert c["draws"]["prefix"] + c["draws"]["repair"] == 10 * c["steps"]
    print(label, "verified steps", stages[-1]["updates"], "pilots", len(pilots))


def verify():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    check_domain("hugsim", "HUGSIM", 40000, dict(train=216, test=107, transfer=113))
    check_domain("world", "WorldEngine", 80000, dict(train=5000, test=104))
    report = read("formal/overview.json")
    assert report["models"] == read("baselines.json")
    nav = rows("NavSafe_matched_280.csv")
    assert len(nav) == len({r["token"] for r in nav}) == 280
    for tag, score, successes in [("E", 65.89, 142), ("R", 80.80, 203),
                                  ("T", 85.01, 221), ("U", 90.94, 242)]:
        assert round(np.mean([float(r[tag]) for r in nav]), 2) == score
        assert sum(int(r[tag+"_ok"]) for r in nav) == successes
    orig = {}
    for line in report["hugsim"]:
        data = rows("formal/HUGSIM/outcomes_%s.csv" % line["i"])
        if not orig:
            orig = {r["key"]: r for r in data}
        assert len(data) == len(orig) == 216
        assert {r["key"] for r in data} == set(orig)
        success = Counter((int(orig[r["key"]]["pre_success"]), int(r["post_success"])) for r in data)
        summary = line["overall"]
        assert success[0, 1] == summary["ok"]["gained"] and success[1, 0] == summary["ok"]["lost"]
        paired([float(r["post_score"])-float(orig[r["key"]]["pre_score"]) for r in data],
               [r["log"] for r in data], summary)
    full = []
    world = read("formal/WorldEngine/index.json")
    for q in rows("formal/WorldEngine/progress.csv"):
        i = q["generation"]
        name = f"formal/WorldEngine/windows_{i}.csv"
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == world["windows"][i]["csv"]
        data = rows(name)
        assert len(data) == int(q["cases"])
        close(np.mean([float(x["U"]) for x in data]), q["current"])
        close(np.mean([float(x["R"]) for x in data]), q["baseline"])
        close(np.mean([float(x["delta"]) for x in data if not int(x["excluded"])]), q["delta"])
        full.extend(data)
    assert len({r["scene"] for r in full}) == len(full)
    paired([float(r["delta"]) for r in full], [r["group"] for r in full], report["world"]["pooled"])
    print("Verified paired comparisons, historical NavSafe and all checkpoint chains.")


if __name__ == "__main__":
    verify()
