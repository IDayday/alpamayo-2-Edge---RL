"""Export only optimizer journals, measurement records and cryptographic identifiers."""

from pathlib import Path
import json, csv, hashlib, sys, gzip, os, time, io
from check1 import read, sha


def js(p):
    return json.loads(p.read_text())


def write(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def packed(d):
    return gzip.compress(d, mtime=0)


def export(o, section):
    path = o / f"P{section}"
    if section == 2:
        manifests = [dict(run="warm", group="shared", arm="warm", seed="241225")] + [
            dict(r, run=r["group"] + "_" + r["arm"]) for r in read(o / "locked/p2.csv")
        ]
    else:
        manifests = [dict(r, run=r["head"]) for r in read(o / "locked/train.csv")]
    files = []
    summ = []
    base = sha(o / "audit/schedule_lock.json")
    for r in manifests:
        run = r["run"]
        d = o / "heads" / run
        if not (d / "complete.json").exists():
            assert not (d / "steps.jsonl").exists(), run
            raise RuntimeError("Missing head " + run)
        log = js(d / "complete.json")
        v = js(d / "policy.json")
        assert log["run"] == run and log["schedule"] == base == v["study"]
        assert log["files"]["head.pt"] == v["sha256"]
        ranks = js(d / "ranks.json")
        assert len(set(ranks["master"])) == 1 and ranks["step"] == v["updates"] == (
            200 if section == 2 and run != "warm" else 100
        )
        for n, h in log["files"].items():
            assert sha(d / n) == h, (run, n)
            files.append(dict(run=run, file=n, sha256=h))
        t = path / "runs" / run
        t.mkdir(exist_ok=True, parents=True)
        for k in ["steps", "probes"]:
            raw = (d / (k + ".jsonl")).read_bytes()
            assert len(raw.splitlines()) > 0
            (t / (k + ".jsonl.gz")).write_bytes(packed(raw))
        summ.append(
            dict(
                run=run,
                group=r["group"],
                arm=r["arm"],
                seed=r["seed"],
                source=v["source"],
                master=ranks["master"][0],
                head=v["sha256"],
                schedule=v["study"],
                from_warm=int(section == 2 and run != "warm"),
                updates=100,
                version=v["updates"],
                complete=sha(d / "complete.json"),
                time=log["utc"],
                peak_bytes=ranks["peak"],
            )
        )
    write(path / "checkpoints.csv", summ)
    write(path / "artifacts.csv", files)
    if section == 2:
        z = js(path / "prelock.json")
        assert z["warm"] == summ[0]["complete"] and z["schedule"] == base
        assert all(sha(path / n) == v for n, v in z["files"].items())
        src = path / "runs/warm/probes.jsonl.gz"
        step0 = [json.loads(x) for x in gzip.decompress(src.read_bytes()).splitlines()]
        tri = {v["group"]: v for v in read(o / "locked/triples.csv")}
        for x in summ[1:]:
            e = tri[x["group"]]
            keys = {e["a"] + "-" + e["ia"], e["b"] + "-" + e["ib"], e["b"] + "-" + e["ibp"]}
            pre = [
                dict(r, run=x["run"], step=0, shared="warm:100")
                for r in step0
                if "-" not in r["branch"] or r["branch"] in keys
            ]
            dump(path / "runs" / x["run"] / "shared_zero.json", pre)
    print("training files verified", section, len(manifests))


if __name__ == "__main__":
    export(Path(os.environ["O"]), int(sys.argv[1]))
