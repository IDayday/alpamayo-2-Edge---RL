from jobs import *
from collections import Counter

print(time.strftime("%H:%M:%S"))
for name in ("train", "dense/rows", "fm4/all"):
    print(name, Counter(js(p)["state"] for p in (O / name).glob("*/status.json")))
for st in ("P13a", "P13b", "P13c", "P14a", "P14b"):
    print(
        st,
        Counter(
            js(p)["state"] for p in (O / "native").glob("*/status.json") if js(p)["stage"] == st
        ),
    )
for p in (O / "logs").glob("*.rc"):
    if p.read_text().strip() != "0":
        drained = p.stem.startswith("native_") and any(
            str(js(f)["base"]) == p.stem.split("_")[1]
            for f in (O / "services").glob("*/drain.json")
        )
        print("drained" if drained else "error", p.name)
for port in (261, 262, 263, 264, 265, 266, 267, 268, 269):
    counts = []
    for p in (O / "services").glob(str(port) + "??/current.json"):
        d = Path(js(p)["out"])
        if (d.parent / "result.json").exists():
            continue
        t = d / "ticks.jsonl"
        counts.append(sum(1 for _ in t.open()) if t.exists() else -1)
    if counts:
        print(port, len(counts), min(counts), max(counts))
