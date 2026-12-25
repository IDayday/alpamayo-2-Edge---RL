from episodes import *
from collections import defaultdict
import gzip


def writezip(p, v):
    with gzip.GzipFile(filename="", fileobj=p.open("wb"), mode="wb", mtime=0) as f:
        f.write(v)


def export(dest):
    guard()
    original = js(A / "native.lock")
    assert original["jobs"] == sha(L / "lock.json")
    assert {v["job"] for v in tasks} == {p.name for p in (A / "tickets").iterdir()}
    assert len(list((A / "runs").glob("*/*"))) == len(tasks)
    order = []
    registry = {}
    traces = []
    events = []
    inputs0 = []
    refs = {}
    raw_ticks = []
    for x in tasks:
        job = x["job"]
        t = js(A / "tickets" / job)
        rid = t["run_id"]
        d = A / "runs" / job / rid
        assert t == dict(x, run_id=rid, ticket=t["ticket"])
        assert rid not in registry
        registry[rid] = job
        e = js(d / "execution.json")
        assert e["job"] == job and e["run_id"] == rid and e["rc"] == 0
        r = check(x, d, rid, A / "services" / str(e["port"]))
        assert r == js(A / "done" / job) and r["sha"] == original["heads"][x["head"]]
        moments = inputs(d)
        c = x["case"]
        previous, ref = refs.setdefault(c, (job, moments))
        r.update(
            start=e["started"],
            end=e["end"],
            ticket=t["ticket"],
            reference_job=previous,
            input_match=int(moments == ref),
            execution_sha=sha(d / "execution.json"),
            pre_sha=sha(d / "pre.jsonl"),
        )
        for before, cur in zip(ref, moments):
            inputs0.append(
                dict(
                    job=job,
                    case=c,
                    run_id=rid,
                    **cur,
                    reference=previous,
                    input_match=int(before == cur),
                    diff=" ".join(k for k in cur if before[k] != cur[k]),
                )
            )
        for v in lines(d / "queries.jsonl"):
            traces.append(
                dict(
                    job=job,
                    frame=v["frame"],
                    noise_seed=v["seed"],
                    plan=v["plan"],
                    noise=v["noise"],
                    rgb=v["rgb"],
                    **{k: signature(v[k]) for k in ["text", "nav", "hist", "ids", "timestamps"]},
                )
            )
        root = d / "results/scenarios" / ts[c]
        z = js(root / "plan_records.json")
        metrics = js(root / "navsafe_metrics.json")
        events.append(
            dict(
                job=job,
                frames=metrics["frames"],
                reason=metrics["termination"]["reason"],
                contacts=metrics["termination"]["collision_count"],
                attributed=metrics["termination"]["policy_attributed"],
                frame=metrics["termination"]["frame"],
                detail_sha=signature(metrics["termination"]["detail"]),
                metrics=metrics["metrics"],
                breakdown=metrics["driving_score_breakdown"],
            )
        )
        for i, v in enumerate(lines(d / "ticks.jsonl")):
            raw_ticks.append(
                dict(
                    job=job,
                    frame=i,
                    ego_sha=signature(z["executed"][i]),
                    traffic_sha=signature(v["entities"]),
                    control_sha=signature(v["control"]),
                )
            )
        order.append(r)
    assert len(order) == 84 and len(registry) == 84 and len(inputs0) == 252
    assert min(v["start"] for v in order[12:]) >= max(v["end"] for v in order[:12])
    assert min(v["start"] for v in order[72:]) >= max(v["end"] for v in order[:72])
    writecsv(dest / "episodes.csv", order)
    writecsv(dest / "inputs.csv", inputs0)
    for k, items in [("queries", traces), ("ticks", raw_ticks), ("events", events)]:
        writezip(
            dest / (k + ".jsonl.gz"),
            "".join(
                json.dumps(v, separators=(",", ":"), allow_nan=False) + "\n" for v in items
            ).encode(),
        )
    print("validated", len(order), len(inputs0))


if __name__ == "__main__":
    export(O / "P3")
