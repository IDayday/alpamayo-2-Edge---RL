"""Drain only at a completed block boundary, then schedule untouched whole blocks."""

from jobs import *


def extend():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 26400
    transfer = (
        O
        / "plan"
        / ("worker1_transfer.csv" if target == 26400 else f"worker1_transfer_{target}.csv")
    )
    if transfer.exists():
        print("already_dispatched")
        return
    ep = rows("episodes")
    by = {r["job"]: r for r in ep}
    capacity = 6
    if target >= 26600:
        reserved = [0, 0, 0]
        for old in range(26600, target, 100):
            path = O / "dispatch" / f"{old}.json"
            if not path.exists() or (O / "logs" / f"native_{old}.rc").exists():
                continue
            for lane, bb in js(path).items():
                if any(
                    not (O / "native" / j["job"] / "result.json").exists()
                    for j in ep
                    if j["block"] in bb
                ):
                    reserved[int(lane) % 3] += 1
        capacity = max(
            [0]
            + [
                n
                for n in range(1, 7)
                if all(reserved[g] + sum(i % 3 == g for i in range(n)) <= 3 for g in range(3))
            ]
        )
        if capacity == 0:
            print("no_ready_block")
            return
    moves = []
    for p in (O / "dispatch").glob("26*.json"):
        for lane, bb in js(p).items():
            port = int(p.stem) + int(lane)
            work = O / "services" / str(port)
            if (work / "STOP").exists() or (work / "drain.json").exists():
                continue
            cur = work / "current.json"
            if not cur.exists():
                continue
            r = by[js(cur)["job"]]
            if int(r["position"]) != max(
                int(j["position"]) for j in ep if j["block"] == r["block"]
            ):
                continue
            future = bb[bb.index(r["block"]) + 1 :]
            future = [
                b
                for b in future
                if not any(
                    (O / "native" / j["job"] / "status.json").exists()
                    for j in ep
                    if j["block"] == b
                )
            ]
            if not future:
                continue
            (work / "STOP").write_text(
                "Drain after the running final position of this block for authorized worker-1 transfer.\n"
            )
            # If a new block entered during dispatch, keep that block on its original lane.
            now = by[js(cur)["job"]]
            future = [
                b
                for b in future
                if b != now["block"]
                and not any(
                    (O / "native" / j["job"] / "status.json").exists()
                    for j in ep
                    if j["block"] == b
                )
            ]
            if now["block"] != r["block"]:
                (work / "STOP").unlink()
                continue
            write(
                work / "drain.json",
                dict(
                    port=port,
                    base=int(p.stem),
                    block=r["block"],
                    future=future,
                    time=time.time(),
                    reason="authorized worker-1 expansion",
                ),
            )
            moves.append(dict(port=port, base=int(p.stem), block=r["block"], future=future))
    if not moves:
        print("no_ready_block")
        return
    tag = f"native_{target}"
    blocks = [b for m in moves for b in m["future"]]
    count = min(4 if target != 26400 else 24, len(blocks))
    ll = {str(i): blocks[i::count] for i in range(count)}
    write(O / f"dispatch/{target}.json", ll)
    savecsv(
        transfer,
        [
            dict(
                port=m["port"],
                base=m["base"],
                completed_block=m["block"],
                future=" ".join(m["future"]),
            )
            for m in moves
        ],
    )
    indices = [i for i, r in enumerate(ep, 1) if r["block"] in blocks]
    print(count, " ".join(map(str, indices)))


if __name__ == "__main__":
    extend()
