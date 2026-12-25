from jobs import *
from collections import defaultdict


def build():
    tasks = rows("episodes")
    blocks = defaultdict(list)
    for i, r in enumerate(tasks, 1):
        blocks[r["block"]].append(i)
    bundles = defaultdict(list)
    for block, ids in blocks.items():
        r = tasks[ids[0] - 1]
        key = block
        if r["stage"] == "P13a" and r["case"] == "c065":
            key = "paired_" + r["train_seed"] + "_" + r["rep"]
        if (
            r["stage"] == "P13b"
            and r["group"] == "AB"
            and r["case"] == "c065"
            and r["train_seed"] == "1222241"
        ) or r["stage"] == "P13c":
            key = "switch_" + r["rep"]
        bundles[key].append(block)
    lanes = []
    for worker, port, count, cards in [
        ("worker-6", 26100, 24, list(range(8))),
        ("35e0", 26200, 16, list(range(8))),
        ("worker-7", 26300, 8, list(range(8))),
    ]:
        for n in range(count):
            lanes.append(
                dict(worker=worker, port=port, n=n, card=cards[n % len(cards)], blocks=[], load=0)
            )
    for key, bb in sorted(bundles.items(), key=lambda x: -sum(len(blocks[b]) for b in x[1])):
        lane = min(lanes, key=lambda x: x["load"])
        lane["blocks"] += bb
        lane["load"] += sum(len(blocks[b]) for b in bb)
    (O / "dispatch").mkdir(exist_ok=True)
    for port in (26100, 26200, 26300):
        ll = [v for v in lanes if v["port"] == port]
        write(O / "dispatch" / f"{port}.json", {str(v["n"]): v["blocks"] for v in ll})
        ids = [i for v in ll for b in v["blocks"] for i in blocks[b]]
        savecsv(
            O / "plan" / f"dispatch_{port}.csv", [dict(v, blocks=" ".join(v["blocks"])) for v in ll]
        )
        print(ll[0]["worker"], port, len(ll), *ids)


if __name__ == "__main__":
    build()
