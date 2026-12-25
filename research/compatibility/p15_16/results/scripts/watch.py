from jobs import *
from collections import Counter

print(time.strftime("%H:%M:%S"))
for name in ("train", "dense/rows", "fm4/P15", "fm4/P16b"):
    print(name, Counter(js(p)["state"] for p in (O / name).glob("*/status.json")))
for st in ("P15a", "P15b", "P15c", "P16a", "P16b"):
    print(
        st,
        Counter(
            js(p)["state"] for p in (O / "native").glob("*/status.json") if js(p)["stage"] == st
        ),
    )
meter_tags={line.split()[1] for line in (O/"commands").read_text().splitlines() if line.split()[3]=="meter"}
for p in (O / "logs").glob("*.rc"):
    if p.stem not in meter_tags and p.read_text().strip() != "0":
        print("error", p.name)
if (O / "P16a/frozen.json").exists():
    print("P16a frozen", js(O / "P16a/frozen.json")["completed_at"])

for prefix in sorted({int(p.parent.name)//100 for p in (O/"services").glob("*/current.json")}):
    counts=[]
    for p in (O/'services').glob(str(prefix)+'??/current.json'):
        out=Path(js(p)['out'])
        if (out.parent/'result.json').exists():continue
        ticks=out/'ticks.jsonl'
        counts.append(sum(1 for _ in ticks.open()) if ticks.exists() else -1)
    if counts:print(prefix,len(counts),min(counts),max(counts))
