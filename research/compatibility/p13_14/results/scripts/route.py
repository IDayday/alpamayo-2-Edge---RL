"""Route untouched whole blocks while each original lane finishes its current block."""

from jobs import *


def main():
    target = 26900
    dest = O / "plan/worker1_routes.csv"
    if dest.exists():
        return
    ep = rows("episodes")
    by = {r["job"]: r for r in ep}
    moved = []
    for p in (O / "dispatch").glob("26*.json"):
        for lane, bb in js(p).items():
            port = int(p.stem) + int(lane)
            work = O / "services" / str(port)
            if (work / "drain.json").exists() or (work / "STOP").exists():
                continue
            current = work / "current.json"
            if not current.exists():
                continue
            r = by[js(current)["job"]]
            future = [
                b
                for b in bb[bb.index(r["block"]) + 1 :]
                if all(
                    not (O / "native" / j["job"] / "status.json").exists()
                    for j in ep
                    if j["block"] == b
                )
            ]
            if not future:
                continue
            # Reserve this lane's future blocks. No flag is placed on the active block.
            write(
                work / "drain.json",
                dict(
                    port=port,
                    base=int(p.stem),
                    block=r["block"],
                    future=future,
                    time=time.time(),
                    reason="future block routing to free worker-1 GPUs",
                ),
            )
            for block in future:
                jobs = [j for j in ep if j["block"] == block]
                for j in jobs:
                    d = O / "native" / j["job"]
                    d.mkdir(exist_ok=True)
                    if (d / "STOP").exists():
                        raise InterruptedError("preexisting task STOP")
                    (d / "STOP").write_text(f"P13_P14_REDIRECT:{target}:worker-1\n")
                moved.append(
                    dict(block=block, origin_port=port, origin_base=int(p.stem), target_base=target)
                )
    blocks = [r["block"] for r in moved]
    if not blocks:
        return
    count = min(6, len(blocks))
    write(O / "dispatch" / f"{target}.json", {str(i): blocks[i::count] for i in range(count)})
    savecsv(dest, moved)
    indices = [i for i, j in enumerate(ep, 1) if j["block"] in blocks]
    print(count, " ".join(map(str, indices)))


if __name__ == "__main__":
    main()
