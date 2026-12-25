from schedule import *


def alljobs():
    ret = {}
    bg = csvs(P2 / "background.csv")
    inj = csvs(P2 / "inject.csv")
    ret["warm"] = bg[:800]
    for job in csvs(O / "locked/p2.csv"):
        run = jobid(job)
        ret[run] = [a for a in inj if a["run"] == run] + bg[808:]
    for r in csvs(P3 / "slots.csv"):
        ret.setdefault(r["run"], []).append(r)
    for k in ret:
        ret[k].sort(key=lambda a: tuple(map(int, [a["k"], a["rank"], a["slot"]])))
    return ret


def partition():
    seal(O / "plan")
    seal(O / "locked")
    tri, retain, repair = context()
    jobs = alljobs()
    rows = rowkeys()
    feat = {**info(), **js(O / "background.json")}
    parts = []
    for name, seq in jobs.items():
        assert len(seq) == 800
        sec = 3 if "_122224" in name else 2
        for j, r in enumerate(seq):
            assert int(r["rank"]) * 4 + int(r["slot"]) == j % 8
            k = int(r["k"])
            assert k == 1 + j // 8 + 100 * (sec == 2 and name != "warm") and k % 10 == int(
                r["phase"]
            )
            item = rows[r["row"]]
            assert item["name"] in feat and item["role"] == r["sample"]
            if r["role"] == "K":
                assert item["owner"] in retain
            elif r["role"] == "R":
                assert (
                    item["owner"] in arms["G00"].values() and item["owner"].split("-")[0] in repair
                )
            else:
                assert codeid(item) in selected()
        parts.append(
            dict(
                run=name,
                section=sec,
                rank0=signature([x for x in seq if x["rank"] == "0"]),
                rank1=signature([x for x in seq if x["rank"] == "1"]),
                active=sum(int(x["active"]) for x in seq),
                slots=len(seq),
                denom=8,
            )
        )
    assert len(jobs) == 41
    for r in csvs(O / "locked/p2.csv"):
        q = jobs[jobid(r)]
        assert q[8:] == jobs["wide1_null"][8:] and [
            x["row"] for x in q[:8] if x["role"] == "K"
        ] == [x["row"] for x in jobs["wide1_null"][:8] if x["role"] == "K"]
        assert sum(x["role"] == "B" for x in q[:8]) == 5
        assert all(int(x["active"]) == int(x["role"] != "B" or r["arm"] != "null") for x in q)
    assert [dict(x, run="") for x in jobs["wide1_B"]] == [
        dict(x, run="") for x in jobs["wide1_B_repeat"]
    ]
    slots = csvs(O / "locked/slots.csv")
    for group, t in tri.items():
        for seed in plan.SEEDS:
            sid = f"{group}_{seed}_"
            s = sorted(
                [z for z in slots if z["group"] == group and int(z["seed"]) == seed],
                key=lambda a: tuple(map(int, [a["step"], a["rank"], a["slot"]])),
            )
            assert len(s) == 800
            for arm in plan.ARMS:
                q = jobs[sid + arm]
                assert len(q) == 800
                for z, x in zip(s, q):
                    role = x["role"]
                    assert role == z["role"] and z["draw_hex"] == x["quantile"]
                    assert int(x["active"]) == int(role in arm or role == "K")
                    if role != "K":
                        assert (
                            x["row"].split("@")[0]
                            == triple(t)[0 if role == "A" else 2 if arm.endswith("Bp") else 1]
                        )
                    for other in plan.ARMS:
                        if role != "B" or arm.endswith("Bp") == other.endswith("Bp"):
                            j = (int(x["k"]) - 1) * 8 + int(x["rank"]) * 4 + int(x["slot"])
                            assert jobs[sid + other][j]["row"] == x["row"]
                for role in "ABK":
                    assert [
                        sum(x["role"] == role and int(x["phase"]) == j for x in q)
                        for j in range(10)
                    ] == [30 if role == "K" else 25] * 10
    writecsv(AUD / "partitions.csv", parts)
    print("partitions verified")


def locktrain():
    paths = [
        P2 / "background.csv",
        P2 / "inject.csv",
        P3 / "slots.csv",
        P3 / "prefix.csv",
        AUD / "probes.csv",
        AUD / "features.csv",
        AUD / "background_features.csv",
        AUD / "partitions.csv",
        AUD / "assets.json",
        O / "locked/lock.json",
        O / "background.json",
        *sorted((O / "code").glob("*.py")),
    ]
    a = {str(p.relative_to(O)): sha(p) for p in paths}
    with (AUD / "schedule_lock.json").open("x") as f:
        json.dump(
            dict(
                files=a,
                time=time.time(),
                recipe=js(AUD / "assets.json")["recipe"],
                clip=1,
                denominator=8,
                cap=0,
                optimizer="AdamW fused, no decay",
                warm_seed=241225,
            ),
            f,
            indent=2,
        )


def validate():
    verify_inputs()
    seal(O / "locked")
    for p, v in js(AUD / "schedule_lock.json")["files"].items():
        assert sha(O / p) == v, p


if __name__ == "__main__":
    partition()
if __name__ == "__main__" and "lock" in sys.argv:
    locktrain()
