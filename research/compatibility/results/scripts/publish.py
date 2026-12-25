"""Allow-list only. No server paths, host identifiers, credentials, tensors of model parameters or RGB."""

from train_export import *
import shutil, subprocess

o = Path(os.environ["O"])
w = Path(os.environ["W"])


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    assert sha(src) == sha(dst)


def collect():
    for folder in ["plan", "locked", "P1", "P2", "P3", "audit"]:
        for p in (o / folder).rglob("*"):
            if p.is_file() and p.suffix in (".json", ".csv", ".npz", ".jsonl", ".sha", ".gz"):
                copy(p, w / p.relative_to(o))
    for k in ("native.lock", "smoke.json", "roots_checked.json", "rate_check.json"):
        if (o / "A" / k).exists():
            copy(o / "A" / k, w / "audit" / k)


def release_code():
    files = []
    scripts = w / "scripts"
    scripts.mkdir(exist_ok=True)
    for p in sorted((o / "code").glob("*.py")):
        f = scripts / p.name
        shutil.copyfile(p, f)
        files.append(dict(script=p.name, run_sha=sha(p)))
    subprocess.run(
        [str(Path(os.environ["H"]) / "lint/bin/ruff"), "format", "--no-cache", str(scripts)],
        check=True,
    )
    for r in files:
        r["release_sha"] = sha(scripts / r["script"])
    write(w / "audit/code.csv", files)


def ledger():
    jobs = []
    for p in sorted((o / "ledger").glob("*.json")):
        z = js(p)
        cmd = z.pop("command")
        assert z["end"]
        z["command"] = [
            x.replace(os.environ["P"], "$P")
            .replace(os.environ["CODE"], "$CODE")
            .replace(os.environ["O"], "$O")
            for x in cmd
        ]
        jobs.append(z)
        copy(p.with_suffix(".csv"), w / "audit/meter" / p.with_suffix(".csv").name)
    jobs.sort(key=lambda x: x["start"])
    assert all(
        a["end"] <= b["start"]
        for a, b in zip(jobs, jobs[1:])
        if b["job"] not in ("pool1", "pool2", "pool3")
    )
    device_map = {
        "core": "A0",
        "extra": "A0",
        "p2": "A0 A1",
        "p3": "A0 A1",
        "native": "A0 A1 A2 A3 A4 A5",
        "pool1": "B0 B1 B2 B3 B4 B5 B6 B7",
        "pool2": "C0 C1",
        "pool3": "A6 A7",
    }
    busy = {}
    for v in jobs:
        v["allocation"] = device_map[v["job"]].split()
        assert len(v["allocation"]) == v["devices"]
        for a in v["allocation"]:
            assert busy.get(a, 0) <= v["start"]
            busy[a] = v["end"]
    if (o / "ledger/pool2_extra.csv").exists():
        copy(o / "ledger/pool2_extra.csv", w / "audit/meter/pool2_extra.csv")
    elapsed = sum(r["seconds_charged"] for r in jobs)
    counts = {
        p: sum(
            len(d.read_text().splitlines())
            for d in (o / "heads").glob("*/steps.jsonl")
            if ("_122224" in d.parent.name) == (p == "P3")
        )
        for p in ("P2", "P3")
    }
    starts = len(list((o / "A/tickets").iterdir()))
    assert elapsed <= 28800 and starts <= 84 and counts["P2"] <= 1100 and counts["P3"] <= 3000
    dump(
        w / "audit/cost.json",
        dict(gpu_hours=elapsed / 3600, jobs=jobs, updates=dict(P1=0, **counts), starts=starts),
    )
    status = []
    for x in read(w / "P1/root.csv"):
        status.append(dict(section="P1", task=x["key"], status=x["status"]))
    for k in (2, 3):
        for x in read(w / f"P{k}/checkpoints.csv"):
            status.append(dict(section="P" + str(k), task=x["run"], status="ok"))
    for x in read(w / "P3/episodes.csv"):
        status.append(dict(section="native", task=x["job"], status="ok"))
    write(w / "audit/status.csv", status)
    print("GPU hours", elapsed / 3600, counts, starts)


def seal():
    rows = [
        sha(p) + "  " + str(p.relative_to(w))
        for p in sorted(w.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (w / "SHA256SUMS").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    for k in sys.argv[1:]:
        dict(collect=collect, code=release_code, ledger=ledger, seal=seal)[k]()
