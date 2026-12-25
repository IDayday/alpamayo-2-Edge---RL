from common15 import *
from concurrent.futures import ThreadPoolExecutor
from research.h2h3.design import digest
import learn

guard()
assert sha(S / "SHA256SUMS") == js(O / "plan/limits.json")["stage1_sha256sums"]
for d in [H / "readonly_copy", H / "frozen_predictions"]:
    assert sha(d / "SHA256SUMS") == (H / "FREEZE_LOCK").read_text().strip()
    sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=d, check=True)
sp.run(
    ["sha256sum", "--status", "-c", str(S / "audit/base_files.sha256")],
    cwd=os.environ["WE_MODEL"],
    check=True,
)
assert sha(Path(M["snapshot"])) == M["sha256"]
assert sha(H / "inputs/rows.jsonl") == js(H / "inputs/input_check.json")["rows_sha256"]
p = js(S / "frozen_predictions/provenance.json")
for file in [
    *map(
        lambda x: Y / x,
        [
            "learn.py",
            "tail.py",
            "response.py",
            "tracker.py",
            "library.py",
            "commands.py",
            "choose.py",
            "episode_base.sh",
            "pool_base.py",
        ],
    ),
    P / "final_resident.py",
    P.parent / "plugin/edge_server.py",
]:
    assert sha(file) == p["archive_sha256"][file.name], file
assert sha(L0 / "library.json") == js(S / "frozen_predictions/freeze.json")["library_sha256"]
assert sha(L0 / "proxy.pt") == js(S / "frozen_predictions/matrix_check.json")["proxy_sha"]
out = O / "prefix"
out.mkdir(exist_ok=True)
checks = {}
for a in arms:
    src = origin(a)
    v = policy(a)
    d = out / a
    d.mkdir(exist_ok=True)
    cfg = js(src / "design.json")
    assert (
        cfg["seed"] == 1222240
        and cfg["steps"] == 3000
        and cfg["assignment"] == arms[a]
        and cfg["head"] == v["source"] == M["sha256"]
    )
    assert (
        sha(src / "design.json") == v["study"]
        and sha(Path(v["snapshot"])) == v["sha256"]
        and v["updates"] == 3000
        and "extension" not in v
    )
    assert all(
        v["sha256"] == r["head_sha256"]
        and r["assignment_digest"] == digest(reverse(cfg["assignment"]))
        for r in csvs(O / "plan/a_jobs.csv")
        if r["plan"] == a
    )
    for i, z in enumerate(learn.order(book, arms[a], js(L0 / "tune.json"), 2, 3000, 1222240)):
        name = f"partition{i}.json"
        assert sha(src / name) == cfg["parts"][i] and js(src / name) == z
        shutil.copyfile(src / name, d / name)
    shutil.copyfile(src / "design.json", d / "design.json")
    ck = {}
    for f in src.glob("u*/policy.json"):
        r = js(f)
        assert r["source"] == M["sha256"] and sha(Path(r["snapshot"])) == r["sha256"]
        ck[r["updates"]] = r["sha256"]
    checks[a] = dict(
        parts=cfg["parts"],
        assignment=digest(reverse(cfg["assignment"])),
        study=v["study"],
        original=ck,
        missing=[k for k in (10, 50, 100, 300, 500) if k not in ck],
    )
    print(a, sorted(ck), flush=True)


def verify(row):
    n, h = row
    target = Path(os.environ["EMBED_CACHE"]) / (n + ".pt")
    assert target.exists() and sha(target) == h, n


with ThreadPoolExecutor(8) as pool:
    list(pool.map(verify, js(H / "audit/staged_verified.json")))
assert sha(H / "audit/staged_verified.json") == p["staged_features_sha256"]
dump(O / "verified.json", checks)
print("VERIFIED", time.time())
