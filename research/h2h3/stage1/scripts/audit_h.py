from common_h import *
from research.h2h3.design import digest
import learn
from concurrent.futures import ThreadPoolExecutor

out = O / "audit"
out.mkdir(exist_ok=True)
matches = {a: [] for a in arms}
files = [*Y.parent.glob("rc*/training/*/design.json"), *L0.glob("choices/*.json")]
for p in files:
    v = js(p)
    for a, z in arms.items():
        if v.get("assignment") == z:
            matches[a].append(str(p.relative_to(Y.parent)))
dump(out / "isolation.json", dict(scanned=len(files), matches=matches))
assert not (matches["G01"] or matches["G10"])
manifest = js(L0 / "built.json")
for x, y in [("library", "library.json"), ("tune", "tune.json"), ("proxy", "proxy.pt")]:
    assert sha(L0 / y) == manifest[x]
for a, z in arms.items():
    assert (
        plans[a]["parent_sha256"] == M["sha256"] == book["head"]
        and plans[a]["library_sha256"] == manifest["library"]
    )
    assert digest(reverse(z)) == plans[a]["assignment_digest"]
    assert all(int(r[a]) == reverse(z)[r["case"]] for r in csvs(D0 / "choices.csv"))
p0 = Path(M["snapshot"]).parents[2]
assert sha(p0 / "study.json") == M["study"]
for f in ["study.json", "config.json"]:
    dump(out / ("parent_" + f), js(p0 / f))
orig = {r["run"]: r for r in csvs(R0 / "research/results/runs.csv")}
raw = csvs(R0 / "research/results/navsafe.csv")
report = {}
for name in ["root", "rootR", "local", "joint", "local2", "joint2", "local3", "joint3"]:
    d = Y / "training" / name
    parent = name.startswith("root")
    m = M if parent else js(d / "result.json")
    ok = Path(m["snapshot"]).exists()
    if ok and name != "rootR":
        assert sha(Path(m["snapshot"])) == m["sha256"]
    assert m["sha256"] == orig[name]["weights_sha256"]
    p = Y / "reports" / name / "rows.json"
    assert sha(p) == orig[name]["records_sha256"]
    rows = js(p)
    assert len(rows) == 280
    vals = [r for r in raw if r["run"] == name]
    assert len(vals) == 280
    for r in vals:
        v = rows[ts[r["case"]]]
        assert (
            v["seed"] == 0
            and v["sha"] == m["sha256"]
            and abs(v["ds"] - float(r["ds"])) < 1e-6
            and v["success"] == int(r["success"])
            and v["reason"] == r["termination"]
            and v["contacts"] == int(r["contacts"])
        ), (r, v)
    report[name] = dict(orig[name], verified_snapshot=ok)
    if not parent:
        a = "G00" if "local" in name else "G11"
        cfg = js(d / "design.json")
        assert (
            sha(d / "design.json") == m["study"]
            and m["source"] == M["sha256"]
            and m["params"] == 35396098
        )
        assert cfg["manifest"] == manifest and cfg["assignment"] == arms[a]
        assert all(sha(Y / k) == h for k, h in cfg["code"].items())
        assert all(
            cfg[k] == v
            for k, v in dict(
                world=2,
                steps=3000,
                lr=8e-6,
                ns=4,
                depth=5,
                mode="tracking",
                preserve=1.0,
                warm=80,
                cool=900,
                seed=1222240 + ({"2": 1, "3": 2}.get(name[-1], 0)),
            ).items()
        )
        for i, v in enumerate(
            learn.order(book, arms[a], js(L0 / "tune.json"), 2, 3000, cfg["seed"])
        ):
            p = d / f"partition{i}.json"
            assert sha(p) == cfg["parts"][i] and js(p) == v
        report[name].update(
            seed=cfg["seed"], recipe_sha=m["study"], parts=cfg["parts"], code=cfg["code"]
        )
    print(name, ok, flush=True)
dump(out / "heads.json", report)


def teacher(k):
    t, f, i = k.split("-")
    v = book["samples"][k]
    p = Y / "bank/root/grid" / t / f / i / t / "plan_records.json"
    assert v["teacher_sha"] == sha(p)
    return dict(
        case=cs[t],
        candidate=book["groups"][t].index(k),
        entry=f,
        program=i,
        ds=v["ds"],
        sha=v["teacher_sha"],
    )


with ThreadPoolExecutor(5) as pool:
    writecsv(out / "teachers.csv", list(pool.map(teacher, sorted(book["samples"]))))
print("teachers verified")
conf = js(Y / "training/local/design.json")
parts = {}
for a, z in arms.items():
    parts[a] = learn.order(book, z, js(L0 / "tune.json"), 2, 3000, 1222240)
    if a in ["G01", "G10"]:
        dest = O / "training" / a
        dest.mkdir(parents=True, exist_ok=True)
        ids = []
        for i, v in enumerate(parts[a]):
            path = dest / f"partition{i}.json"
            if not path.exists():
                put(path, v)
            assert v == js(path)
            ids.append(sha(path))
        cfg = dict(conf, arm=a, assignment=z, choice=a, parts=ids)
        if not (dest / "design.json").exists():
            put(dest / "design.json", cfg)
        assert cfg == js(dest / "design.json")


def seq(a):
    return [b["rows"][j] for b in parts[a] for ids in b["batches"] for j in ids]


checks = {}
for a, b in [("G00", "G01"), ("G10", "G11"), ("G00", "G11")]:
    x, y = seq(a), seq(b)
    assert len(x) == len(y) == 24000
    assert all(
        i["token"] == j["token"]
        and (a + b == "G00G11" or i["role"] == j["role"])
        and (i == j or i["role"] != "retain" and i["owner"] != j["owner"])
        for i, j in zip(x, y)
    )
    checks[a + b] = dict(
        role_changes=sum(i["role"] != j["role"] for i, j in zip(x, y)),
        changed=sum(i != j for i, j in zip(x, y)),
        kept=sum(i["role"] == "retain" for i in x),
        slots=signature([(i["token"], i["role"]) for i in x]),
    )
dump(out / "alignment.json", checks)


def checkfile(k):
    p = Y / "features" / k
    v = js(p.with_suffix(".json"))
    assert v["head"] == M["sha256"] and v["size"] == p.with_suffix(".pt").stat().st_size
    assert p.with_suffix(".short").exists()
    return [k, v["n"], v["size"], v["sha_rgb"]]


keys = sorted({i["name"] for a in arms for i in seq(a)})
with ThreadPoolExecutor(6) as pool:
    dump(out / "cache.json", list(pool.map(checkfile, keys)))
print(len(keys), checks)
