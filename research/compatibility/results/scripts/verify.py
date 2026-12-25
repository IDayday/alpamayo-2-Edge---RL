"""No model, server or GPU needed. Verify released keys, bytes and engineering invariants."""

import gzip, json, math, csv, sys
from pathlib import Path
from collections import Counter
import numpy as np
from check1 import sha, read, verify
from research.compatibility import plan


def decode(x):
    return json.loads(x, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def js(p):
    return decode(p.read_bytes())


def stream(p):
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    return [decode(x) for x in raw.splitlines()]


def runcheck(root, stage):
    path = root / f"P{stage}"
    jobs = read(path / "checkpoints.csv")
    assert len(jobs) == len({v["run"] for v in jobs}) == (11 if stage == 2 else 30)
    if stage == 2:
        expected = {"warm"} | {r["group"] + "_" + r["arm"] for r in read(root / "locked/p2.csv")}
        pre = js(path / "prelock.json")
        assert all(sha(path / n) == v for n, v in pre["files"].items())
        assert (
            len(stream(path / "planned.jsonl")) == 10
            and len(stream(path / "pre_probes.jsonl")) == 21
        )
        assert pre["time"] >= float(next(r["time"] for r in jobs if r["run"] == "warm"))
        assert all(pre["time"] < float(r["time"]) for r in jobs if r["run"] != "warm")
    else:
        expected = {r["head"] for r in read(root / "locked/train.csv")}
    assert {r["run"] for r in jobs} == expected
    keys = {r["run"]: r for r in read(root / "audit/partitions.csv")}
    artifacts = {(r["run"], r["file"]): r["sha256"] for r in read(path / "artifacts.csv")}
    probes = read(root / "audit/probes.csv")
    tri = {v["group"]: v for v in read(root / "locked/triples.csv")}
    bg = read(root / "P2/background.csv")
    inj = read(root / "P2/inject.csv")
    p3 = read(root / "P3/slots.csv")
    verified = 0
    for r in jobs:
        run = r["run"]
        d = path / "runs" / run
        for kind in ("steps", "probes"):
            import hashlib

            f = kind + ".jsonl"
            assert (
                hashlib.sha256(gzip.decompress((d / (f + ".gz")).read_bytes())).hexdigest()
                == artifacts[run, f]
            )
        assert artifacts[run, "head.pt"] == r["head"]
        if run == "warm":
            seq = bg[:800]
        elif stage == 2:
            seq = [x for x in inj if x["run"] == run] + bg[808:]
        else:
            seq = [x for x in p3 if x["run"] == run]
        seq.sort(key=lambda v: tuple(map(int, [v["k"], v["rank"], v["slot"]])))
        for rank in (0, 1):
            z = [v for v in seq if int(v["rank"]) == rank]
            assert (
                len(z) == 400
                and hashlib.sha256(
                    json.dumps(z, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                == keys[run]["rank" + str(rank)]
            )
        steps = stream(d / "steps.jsonl.gz")
        assert len(steps) == 100
        for i, t in enumerate(steps):
            assert (
                t["run"] == run
                and t["step"] == i + 1
                and t["k"] == i + 1 + (100 if int(r["from_warm"]) else 0)
            )
            assert t["rate"] == 8e-6 * min(t["k"] / 80, 1.0) and t["denom"] == 8
            assert math.isclose(t["clip"], min(1.0, 1.0 / (t["gnorm"] + 1e-6)))
            assert len(t["slots"]) == 8 and all(len(v) == 7 for v in t["slots"])
            assert [v[-1] for v in t["slots"]] == [int(x["active"]) for x in seq[i * 8 : i * 8 + 8]]
        assert sum(t["active"] for t in steps) == int(keys[run]["active"])
        raw = stream(d / "probes.jsonl.gz")
        if run == "warm":
            want = {v["row"] for v in probes}
            moments = [100]
        else:
            a = tri[r["group"]]
            b = [a["a"] + "-" + a["ia"], a["b"] + "-" + a["ib"], a["b"] + "-" + a["ibp"]]
            want = {v["row"] for v in probes if "-" not in v["branch"] or v["branch"] in b}
            if stage == 2:
                raw = js(d / "shared_zero.json") + raw
                moments = [0, 1, 10, 100]
            else:
                moments = [0, 10, 50, 100]
        assert Counter((v["row"], v["step"]) for v in raw) == Counter(
            (row, k) for row in want for k in moments
        )
        assert all(
            v["run"] == run and len(v["cmd"]) == len(v["valid"]) == 5 and len(v["alpha"]) == 11
            for v in raw
        )
        verified += 100
    print("P" + str(stage), len(jobs), "runs", verified, "updates")


def native(root):
    path = root / "P3"
    locked = read(root / "locked/eval.csv")
    raw = read(path / "episodes.csv")
    assert len(raw) == len(locked) == len({v["run_id"] for v in raw}) == 84
    h = {r["run"]: r["head"] for r in read(path / "checkpoints.csv")}
    h["root"] = js(root / "plan/lock.json")["parent"]
    inputs = read(path / "inputs.csv")
    assert len(inputs) == 252
    ticks = Counter(v["job"] for v in stream(path / "ticks.jsonl.gz"))
    queries = Counter(v["job"] for v in stream(path / "queries.jsonl.gz"))
    events = stream(path / "events.jsonl.gz")
    assert len(events) == 84
    for i, (z, r, e) in enumerate(zip(locked, raw, events), 1):
        assert all(z[k] == r[k] for k in z)
        j = r["job"]
        assert j == e["job"] == f"e{i:03d}"
        assert h[r["head"]] == r["sha"] and int(r["updates"]) == (10000 if i <= 12 else 100)
        assert r["eval_seed"] == r["fallback"] == "0"
        assert int(r["n_queries"]) == queries[j] and int(r["n_ticks"]) == ticks[j]
        q = [x for x in inputs if x["job"] == j]
        assert [a["frame"] for a in q] == ["0", "5", "8"]
        assert int(r["input_match"]) == int(all(int(x["input_match"]) for x in q))
        assert all(
            len(x[k]) == 64
            for x in q
            for k in ("ids", "timestamps", "nav", "text", "pre", "noise", "rgb", "hist")
        )
    for a, b in ((12, 72), (72, 84)):
        assert max(float(r["end"]) for r in raw[:a]) <= min(float(r["start"]) for r in raw[a:b])
    print("native", len(raw), "episodes")


def verify_all(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, k = line.split("  ", 1)
        assert sha(root / k) == h, k
    for label in ("plan", "locked"):
        assert js(root / label / "lock.json")["tool"] == sha(Path(plan.__file__))
    plan.inputs()
    verify(root)
    runcheck(root, 2)
    runcheck(root, 3)
    native(root)
    budget = js(root / "audit/cost.json")
    assert sum(v["seconds_charged"] for v in budget["jobs"]) <= 28800 and budget["starts"] == 84
    assert len(read(root / "audit/status.csv")) == 652 + 11 + 30 + 84
    print("verified manifest and budgets")


if __name__ == "__main__":
    verify_all(Path(sys.argv[1]))
