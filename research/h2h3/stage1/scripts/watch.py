"""One-shot status wait for the current cohort. No launches and no outcome reads."""

from common_h import *
import collections


def snap():
    now = time.time()
    counts = {}
    warning = []
    running = 0
    for d in sorted((O / "eval").glob("*/*")):
        if not (d / "tokens.json").exists():
            continue
        k = d.parent.name[0] + d.name
        finished = len(list((d / "done").iterdir()))
        todo = len(js(d / "tokens.json")) - finished
        errors = len(list((d / "errors").iterdir()))
        workers = []
        for p in d.glob("rank*/lanes/*/progress.json"):
            v = js(p)
            if v["state"] not in ["rollout", "starting"]:
                continue
            age = round(now - v["utc"])
            if age >= 1400:
                warning.append(k + " " + str(p.relative_to(d)) + " age " + str(age))
            workers.append(age)
        running += len(workers)
        if todo and (errors or not workers):
            warning.append(f"{k} pending={todo} errors={errors} active={len(workers)}")
        counts[k] = [finished, len(workers), max(workers or [0])]
    rec = dict(utc=round(now), counts=counts, errors=warning, active=running)
    with (O / "logs/observations.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


if __name__ == "__main__":
    end = time.monotonic() + float(sys.argv[1])
    while True:
        q = snap()
        if q["errors"] or not q["active"] or time.monotonic() >= end or (O / "STOP").exists():
            break
        time.sleep(max(0, min(60, end - time.monotonic())))
    print(q)
