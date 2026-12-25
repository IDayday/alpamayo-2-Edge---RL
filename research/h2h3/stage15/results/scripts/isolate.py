from history15 import *
from collections import defaultdict

home = O / "C" / "isolated"


def roster():
    cases0 = js(O / "plan/limits.json")["events"]
    rows = defaultdict(list)
    for tag, src in [
        ("react", H / "inputs/rows.jsonl"),
        ("extra_react", home.parent / "extra.jsonl"),
    ]:
        for line in src.open():
            r = json.loads(line)
            c = r["scene"]
            f = r["frame"]
            if cases[c]["group"] != "keep":
                continue
            u = (
                "pilot_react"
                if tag == "react" and r["pilot"] and r["split"] in ("audit32", "audit_rest")
                else tag
            )
            rows[u, c].append(f)
    return sorted(
        rows.items(), key=lambda x: -js(home.parent / x[0][0] / x[0][1] / "ok.json")["seconds"]
    )


def one(item):
    (tag, c), fs = item
    d = home / tag / c
    d.mkdir(parents=True, exist_ok=True)
    if (d / "ok.json").exists() or (d / "error").exists():
        return
    try:
        l = lockfile(d / "lease")
    except BlockingIOError:
        return
    with l:
        if (d / "ok.json").exists() or (d / "error").exists():
            return
        guard(home, home.parent)
        if not (d / "target.json").exists():
            dump(d / "target.json", fs)
        assert js(d / "target.json") == fs
        with (d / "replay.log").open("a") as stream:
            p = sp.run(
                [
                    "bash",
                    str(O / "code/react.sh"),
                    c,
                    ts[c],
                    "isolated/" + tag,
                    str(path(c, "root")),
                ],
                stdout=stream,
                stderr=sp.STDOUT,
            )
        if p.returncode or not (d / "ok.json").exists():
            (d / "error").write_text(str(p.returncode))
            print("FAULT", tag, c, flush=True)
        else:
            print("ok", tag, c, len(fs), js(d / "ok.json")["seconds"], flush=True)


if __name__ == "__main__":
    todo0 = roster()
    if sys.argv[2] == "smoke":
        one((("extra_react", "c028"), next(v for k, v in todo0 if k == ("extra_react", "c028"))))
        sys.exit()
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for _ in range(int(sys.argv[2])):
            guard(home, home.parent)
            present = {p.name for p in (home.parent / "roll").glob("*.npz")}
            completed = {
                (p.parent.parent.name, p.parent.name) for p in home.glob("*react/*/ok.json")
            }
            if len(completed) == len(todo0):
                break
            ready = [
                (key, fs)
                for key, fs in todo0
                if key not in completed and all(f"{key[1]}_{f}.npz" in present for f in fs)
            ]
            list(pool.map(one, ready))
            if any(home.glob("*react/*/error")):
                break
            time.sleep(45)
