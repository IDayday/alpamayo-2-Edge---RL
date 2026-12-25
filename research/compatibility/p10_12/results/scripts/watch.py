from jobs import *
from collections import Counter

print(time.strftime("%H:%M:%S"))
for stage in ["P10", "train", "dense/p11", "fm4/p10", "fm4/p11a", "fm4/p11b", "fm4/p11c"]:
    print(stage, Counter(js(p)["state"] for p in (O / stage).glob("*/status.json")))
for stage in ["p10_", "p11"]:
    print(stage, Counter(js(p)["state"] for p in (O / "native").glob(stage + "*/status.json")))
for p in (O / "logs").glob("*.rc"):
    if p.read_text().strip() != "0":
        print("error", p.name)
for i in (251, 252, 253, 254):
    counts = []
    for p in (O / "services").glob(str(i) + "??/current.json"):
        d = Path(js(p)["out"])
        if (d.parent / "result.json").exists():
            continue
        t = d / "ticks.jsonl"
        counts.append(sum(1 for _ in t.open()) if t.exists() else -1)
    if counts:
        print(i, len(counts), min(counts), max(counts))
