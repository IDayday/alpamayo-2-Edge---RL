import os, sys
from pathlib import Path

sys.path[:0] = [os.environ[k] for k in ("Y", "R")] + [os.environ["V"] + "/scripts"]
from common15 import *
import learn, torch, numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from functools import lru_cache
from research.compatibility import plan

H15 = Path(os.environ["H15"])
V = Path(os.environ["V"])
loc = Path(os.environ["LOCAL"])
embed = Path(os.environ["EMBED_CACHE"])
P1, P2, P3, AUD = [O / x for x in ("P1", "P2", "P3", "audit")]
cfg = js(Y / "training/local/design.json")
tune = {(r["owner"], r["name"]): r for r in js(L0 / "tune.json")}
core = {r["case"] + "-" + r["idx"]: r for r in csvs(O / "plan/teachers.csv") if r["core"] == "1"}
keep = [r["case"] for r in csvs(O / "plan/keep.csv")]


def target(b):
    c, j = b.split("-")
    return book["groups"][ts[c]][int(j)]


def data(b):
    return book["samples"][target(b)]


def select(b, q, pre=False):
    if "-" not in b:
        seq = book["keep"][ts[b]]
        return seq[min(len(seq) - 1, int(len(seq) * q))]
    v = data(b)
    if pre and v["before"]:
        return v["before"][int(q * len(v["before"]))]
    rows = learn.entries(v)[len(v["before"]) :]
    s = q * sum(w for x, w in rows)
    for x, w in rows:
        s -= w
        if s <= 0:
            break
    return x


def enrich(r):
    z = tune[r["owner"], r["name"]]
    assert r["role"] == z["role"]
    return dict(r, alpha=z["alpha"], base=z["base"])


def codeid(r):
    return (
        cs[r["owner"]]
        if "-" not in r["owner"]
        else cs[r["owner"].split("-")[0]]
        + "-"
        + str(book["groups"][r["owner"].split("-")[0]].index(r["owner"]))
    )


def idx(r):
    return codeid(r) + "@" + str(r["f"])


def path(n):
    p = embed / (n + ".pt")
    return p if p.is_file() else loc / "extra" / (n + ".pt")


def seal(d):
    z = js(d / "lock.json")
    assert z["tool"] == sha(Path(plan.__file__)) and all(
        sha(d / k) == h for k, h in z["files"].items()
    )
    if d.name == "locked":
        assert z["plan"] == sha(O / "plan/lock.json") and z["p1_root"] == sha(P1 / "root.csv")


def rawhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def emit(p, rows):
    t = p.with_suffix(".part")
    with t.open("w") as f:
        for x in rows:
            f.write(json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n")
    t.replace(p)


def hashes(fs):
    return {f.name: sha(f) for f in fs}


def clock():
    return time.time()


def monitor(*d):
    guard(*d)
    if os.getenv("GPU_END"):
        assert time.time() < float(os.environ["GPU_END"]) - 8


def verify_inputs():
    seal(O / "plan")
    a = js(AUD / "assets.json")
    assert a["plan"] == sha(O / "plan/lock.json") and a["feature_list"] == sha(O / "features.json")
    assert all(sha(Y / k) == v for k, v in cfg["code"].items())
    return a


def refheads():
    return js(H15 / "B/heads.json")
