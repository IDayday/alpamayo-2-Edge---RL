"""Verify independent execution logs, produce public case records and anonymized first differences."""

from replays import *
from itertools import combinations


def first(x, y, k, start):
    return next((f for f in sorted(x.keys() & y.keys()) if f >= start and x[f][k] != y[f][k]), None)


def chronology(out):
    q = {v["frame"]: v for v in readlines(out / "queries.jsonl")}
    t = {v["f"]: v for v in readlines(out / "ticks.jsonl")}
    for f, v in t.items():
        v["entities"] = signature(sorted(v["entities"]))
    return q, t


def compare(x, y, meta):
    out = {**meta}
    for s in [0, 8, 13]:
        for (u, v), keys in zip(
            zip(x, y),
            [
                ["rgb", "ids", "timestamps", "hist", "nav", "text", "noise", "plan"],
                ["control", "ego", "entities"],
            ],
        ):
            for k in keys:
                out[f"first_{k}_{s}"] = first(u, v, k, s)
                if s == 0:
                    for anchor in [0, 5, 8]:
                        out[f"d{anchor}_{k}"] = int(u[anchor][k] != v[anchor][k])
    out.update(shorter=min(map(len, [x[1], y[1]])), longer=max(map(len, [x[1], y[1]])))
    return out


def main(dest):
    dest.mkdir(exist_ok=True)
    ordered = []
    index = {}
    results = []
    traces = []
    assert not list((A / "errors").iterdir()) and len(list((A / "done").iterdir())) == 112
    for j, r in enumerate(jobs):
        row = js(A / "done" / r["job"])
        rid = row["run_id"]
        out = A / "runs" / r["job"] / rid
        m = js(out / "execution.json")
        assert m["job"] == r["job"] and m["rc"] == 0 and m["run_id"] == rid
        assert row == check(out, r, rid, A / "services" / str(m["port"]))
        q, t = chronology(out)
        ordered.append(
            dict(
                job=r["job"],
                run_id=rid,
                expected_index=j,
                utc=datetime.datetime.fromtimestamp(
                    m["started"], datetime.timezone.utc
                ).isoformat(),
                elapsed=m["end"] - m["started"],
                head=row["head_sha256"],
                queries=len(q),
                ticks=len(t),
                query_sha=sha(out / "queries.jsonl"),
                state_sha=sha(out / "ticks.jsonl"),
                execution_sha=sha(out / "execution.json"),
            )
        )
        a, c, b = r["plan"], r["case"], int(r["rep"])
        index[c, a, b] = q, t
        for f, v in q.items():
            traces.append(
                dict(
                    job=r["job"],
                    frame=f,
                    **{k: v[k] for k in ("rgb", "noise", "plan")},
                    **{k: signature(v[k]) for k in ("ids", "timestamps", "hist", "nav", "text")},
                    **{k: signature(t[f][k]) for k in ("ego", "entities", "control")},
                )
            )
        results.append(row)
    diffs = []
    for c in sorted({k[0] for k in index}):
        for a in arms:
            diffs.append(
                compare(
                    index[c, a, 1], index[c, a, 2], dict(case=c, left=a, right=a, rep1=1, rep2=2)
                )
            )
        for b in [1, 2]:
            for a, h in combinations(arms, 2):
                diffs.append(
                    compare(
                        index[c, a, b],
                        index[c, h, b],
                        dict(case=c, left=a, right=h, rep1=b, rep2=b),
                    )
                )
    assert len({m["run_id"] for m in ordered}) == 112
    writecsv(dest / "a_results.csv", results)
    writecsv(dest / "execution.csv", sorted(ordered, key=lambda x: x["utc"]))
    writecsv(dest / "differences.csv", diffs)
    writecsv(dest / "keyframes.csv", traces)


if __name__ == "__main__":
    main(O / "A/export")
