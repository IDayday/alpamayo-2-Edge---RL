from jobs import *


def admit():
    result = []
    chosen = {}
    for j in rows("p8_proposals"):
        if j["source"] not in ("n032", "n034", "n036", "n038"):
            continue
        branch = j["branch"]
        r = js(O / "P8" / branch / "result.json")
        gates = dict(
            native_scored=bool(r["scored"]),
            official_success=bool(r.get("success")),
            reached=bool(r.get("goal")),
            zero_contacts=r.get("contacts") == 0,
            no_fallback=not r["fallback"],
            ds_ok=r.get("DS", 0) >= 80,
            comfort_ok=r.get("comfort", 0) >= 0.8,
            expert_20=r["expert_ticks"] >= 20,
        )
        ok = all(gates.values()) and r["status"] == "done"
        result.append(
            dict(
                r, **gates, eligible=int(ok), reason=" ".join(k for k, v in gates.items() if not v)
            )
        )
        key = (r["source"], r["actor"])
        if ok and (key not in chosen or int(r["blocks"]) > int(chosen[key]["blocks"])):
            chosen[key] = r
    accepted = [x["branch"] for x in chosen.values()]
    jobs = []
    for r in result:
        b = r["branch"]
        r["admitted"] = int(b in accepted)
        if not r["admitted"]:
            continue
        end = js(Y / "bank/root/grid" / cases()["c065"] / "148/source.json")["end"]
        cut = int(r["cut"])
        interest = {
            148,
            153,
            158,
            163,
            168,
            178,
            193,
            208,
            228,
            253,
            cut - 5,
            cut,
            cut + 5,
            148 + 5 * ((end - 148 - 15) // 5),
        }
        frames = sorted(f for f in interest if f >= 148 and f + 15 <= r["frames"])
        jobs.append(
            dict(
                job="cam_" + b,
                head="root",
                stage="P8",
                mode="camera",
                case="c065",
                source=r["source"],
                branch=b,
                frames=frames,
            )
        )
    savecsv(O / "P8/proposals.csv", result)
    write(O / "camera.json", jobs)


if __name__ == "__main__":
    admit()
