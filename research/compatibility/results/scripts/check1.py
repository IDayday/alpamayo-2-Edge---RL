from pathlib import Path
import numpy as np, json, csv, sys, hashlib


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return list(csv.DictReader(p.open()))


def verify(src):
    a = src / "P1"
    for d in [src / "plan", src / "locked"]:
        lock = json.loads((d / "lock.json").read_text())
        assert all(sha(d / k) == v for k, v in lock["files"].items())
    assert lock["p1_root"] == sha(a / "root.csv") and lock["plan"] == sha(src / "plan/lock.json")
    rows = read(a / "root.csv")
    assert len(rows) == 652 and all(x["status"] == "ok" for x in rows)
    with np.load(a / "root.npz", allow_pickle=False) as v:
        names = v["branch"].tolist()
        assert len(names) == 73 and np.isfinite(v["total"]).all()
        table = v["total"]
        for x in rows:
            t, y = x["key"].split("_")
            b, i, j = y.split("-")
            l, u, w = map(names.index, [t, b + "-" + i, b + "-" + j])
            assert [float(x[k]) for k in ["aa", "xx", "yy", "ax", "ay"]] == [
                table[l, l],
                table[u, u],
                table[w, w],
                table[l, u],
                table[l, w],
            ]
        assert np.array_equal(table, sum(v[k] for k in json.loads((a / "layers.json").read_text())))
    assert len(read(a / "paired_entry.csv")) == 22 and len(read(a / "entry.csv")) == 61
    q = [json.loads(l) for l in (a / "measurements.jsonl").read_text().splitlines()]
    assert len({(x["branch"], x["mode"]) for x in q}) == len(q)
    assert len([x for x in q if x["mode"] == "replicate"]) == 13
    for tag in {x["mode"] for x in q}:
        with np.load(a / (tag + ".npz"), allow_pickle=False) as v:
            assert dict(zip(v["branch"], v["gradient_sha"])) == {
                x["branch"]: x["sha"] for x in q if x["mode"] == tag
            }
            assert np.isfinite(v["total"]).all()
    print("P1 verified", len(rows), len(q))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
