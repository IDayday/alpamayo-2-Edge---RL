from pilot import *

guard()
seal(O / "plan")
l = js(O / "plan/lock.json")
source = js(S / "frozen_predictions/provenance.json")
files = [
    Y / x
    for x in [
        "learn.py",
        "tail.py",
        "response.py",
        "tracker.py",
        "library.py",
        "commands.py",
        "choose.py",
        "episode_base.sh",
        "pool_base.py",
    ]
] + [P / "final_resident.py", P.parent / "plugin/edge_server.py"]
assert all(sha(f) == source["archive_sha256"][f.name] for f in files)
assert l["library"] == sha(L0 / "library.json") == cfg["manifest"]["library"]
assert (
    cfg["manifest"] == js(L0 / "built.json")
    and cfg["head"] == l["parent"] == book["head"] == M["sha256"]
)
assert sha(Y / "training/local/design.json") == js(Y / "training/local/result.json")["study"]
assert cfg["assignment"] == arms["G00"]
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
    ).items()
)
cache = js(H / "inputs/matrix_check.json")
assert sha(L0 / "proxy.pt") == cache["proxy_sha"] == cfg["manifest"]["proxy"]
assert (
    sha(L0 / "Q192.pt") == cache["basis_sha"]
    and sha(L0 / "tune.json") == cache["tune_sha"] == cfg["manifest"]["tune"]
)
assert sha(H / "inputs/rows.jsonl") == js(H / "inputs/input_check.json")["rows_sha256"]
assert sha(H / "audit/staged_verified.json") == source["staged_features_sha256"]
assert len(tune) == 7251
heads = {}
for r in csvs(V / "B/checkpoints.csv"):
    a = r["label"]
    if a in ("root", "G00_100", "G00_500"):
        f = refheads()[a]
        assert sha(Path(f["path"])) == r["sha"] == f["sha"]
        heads[a] = r["sha"]
assert len(heads) == 3 and heads["root"] == l["parent"]
print("versions OK")


def teacher(r):
    c = r["case"]
    k = target(c + "-" + r["idx"])
    t, f, i = k.split("-")
    assert cs[t] == c and f == r["switch"] and i == r["program"]
    assert (
        sha(Y / "bank/root/grid" / t / f / i / t / "plan_records.json")
        == r["teacher_sha"]
        == book["samples"][k]["teacher_sha"]
    )
    return k


teachers = csvs(O / "plan/teachers.csv")
with ThreadPoolExecutor(8) as pool:
    keys = list(pool.map(teacher, teachers))
neg = js(L0 / "choices/joint.json")
assert set(keys) == set(book["samples"])
from choose import Problem

p = Problem(L0)
proxy = torch.load(L0 / "proxy.pt", map_location="cpu", weights_only=True, mmap=True)
assert p.keys == proxy["keys"] and len(p.keys) == 783
tlist = js(L0 / "tune.json")
out = []
i = 0
for j, (k, n) in enumerate(zip(p.keys, proxy["lengths"])):
    t = k.split("/")[1] if k.startswith("retain/") else k
    seq = tlist[i : i + n]
    assert all(v["owner"] == t for v in seq)
    assert np.allclose(
        np.array([v["alpha"] for v in seq]) * np.array([v["prob"] for v in seq])[:, None],
        proxy["alpha"][i : i + n].numpy(),
        rtol=2e-6,
    )
    b = (
        cs[t]
        if t in cs
        else cs[t.split("-")[0]] + "-" + str(book["groups"][t.split("-")[0]].index(t))
    )
    out.append(
        dict(
            branch=b,
            index=j,
            offset=i,
            n=n,
            q_sha=rawhash(p.q[j]),
            H_sha=rawhash(p.H[j]),
            d=p.d[j],
            L=int(k in arms["G00"].values()),
            J=int(k in arms["G11"].values()),
            alpha=rawhash(proxy["alpha"][i : i + n]),
        )
    )
    i += n
assert i == len(tlist)
writecsv(P1 / "proxy.csv", out)
subs = defaultdict(list)
for r in csvs(R0 / "research/results/substitutions.csv"):
    if r["bank"] == "A":
        subs[r["case"], r["entry"], r["program"], r["tick"]].append(r)
cols = [
    "qualified",
    "success",
    "goal",
    "contact",
    "ds",
    "termination",
    "fallback",
    "expert",
    "switch",
    "matched_set",
]
matches = []
for r, k in zip(teachers, keys):
    for z in book["samples"][k]["decisions"]:
        q = subs[r["case"], r["switch"], r["program"], str(z["f"])]
        for row in q or [{}]:
            matches.append(
                dict(
                    case=r["case"],
                    idx=r["idx"],
                    entry=r["switch"],
                    program=r["program"],
                    tick=z["f"],
                    n=len(q),
                    **{a: row.get(a) for a in cols},
                )
            )
writecsv(P1 / "substitutions.csv", matches)
print("metadata OK")
known = dict(js(H / "audit/staged_verified.json"))
allrows = [r for b in core for r, _ in learn.entries(data(b))] + [
    r for t in book["keep"].values() for r in t
]
names = sorted(set(r["name"] for r in allrows))


def verify(n):
    s = Y / "features" / n
    h = js(s.with_suffix(".json"))
    j = js(Path(h["p"]))
    assert (
        h["head"] == M["sha256"]
        and h["checkpoint"] == "b5a"
        and h["frame"] == int(s.name) == j["frame"]
    )
    assert h["sha_rgb"] == j["sha256"] and s.with_suffix(".short").exists()
    rgb = Path(j["rgb"])
    if rgb.exists():
        assert sha(rgb) == h["sha_rgb"]
    src = s.with_suffix(".pt")
    dest = path(n)
    assert src.stat().st_size == h["size"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
    assert dest.stat().st_size == h["size"]
    sig = sha(dest)
    assert sig == (known[n] if n in known else sha(src))
    return n, dict(
        feature=sig,
        rgb=h["sha_rgb"],
        rgb_file=int(rgb.exists()),
        size=h["size"],
        length=h["n"],
        header=sha(s.with_suffix(".json")),
        sensor=sha(Path(h["p"])),
        history=signature(j["hist"]),
        condition=signature([j["nav"], j["ids"], j["ts"]]),
        source="verified" if n in known else "archive",
    )


print("checking", len(names))
with ThreadPoolExecutor(8) as pool:
    info = dict(pool.map(verify, names))
atomic(O / "features.json", info)
writecsv(AUD / "features.csv", [dict(row=idx(r), **info[r["name"]]) for r in allrows])
sp.run(
    ["sha256sum", "--status", "-c", str(S / "audit/base_files.sha256")],
    cwd=os.environ["WE_MODEL"],
    check=True,
)
atomic(
    AUD / "assets.json",
    dict(
        git=sp.check_output(["git", "rev-parse", "HEAD"], cwd=R0, text=True).strip(),
        heads=heads,
        code=hashes(files),
        study=sha(Y / "training/local/design.json"),
        built=cfg["manifest"],
        basis=cache["basis_sha"],
        feature_list=sha(O / "features.json"),
        plan=sha(O / "plan/lock.json"),
        recipe={
            k: cfg[k]
            for k in ("world", "steps", "lr", "ns", "depth", "mode", "preserve", "warm", "cool")
        },
        n=len(names),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version.split()[0],
        cap=0,
        noise_paths=1,
    ),
)
print("verified", len(names))
