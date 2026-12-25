from selector import *
from collections import defaultdict
import math

authorize()
folder = O / "P9"
pan = rows("p9_panel")
hist = D.parent / "results"
edges = {r["key"]: r for r in read(hist / "plan/edges.csv")}
products = {r["key"]: r for r in read(hist / "P1/root.csv")}
want = {r[k] for r in pan for k in "axy"}
four = {
    r["branch"]: r["rows"]
    for r in lines(hist / "P1/measurements.jsonl")
    if r["mode"] == "root" and r["branch"] in want
}
suffix = defaultdict(list)
for base in (OLD456 / "dense/0", O / "dense/p9/0"):
    for k in range(10):
        for r in lines(base / f"{k}.jsonl"):
            if r["branch"] in (*OLD_B, "c205-0", "c187-0"):
                suffix[r["branch"]].append(r)
records = []


def scalars(scope, b, seq):
    result = []
    for i, z in enumerate(seq):
        valid = np.array(z["valid"])
        target = np.asarray(z["target"]).reshape(5, 2)
        steer, lon = np.average(target - z["cmd"], axis=0, weights=valid)
        speed = np.average(z["target_speed"], weights=valid) - z["speed"][0]
        expert = np.average(target[:, 1], weights=valid)
        weight = z["prob"] if scope == "suffix" else 1.0
        result.append((expert, steer, lon, speed, weight))
        records.append(
            dict(
                scope=scope,
                branch=b,
                index=i,
                row=z["row"],
                phase=z["phase"],
                source="P1" if scope == "p1_four" else "P4" if b in OLD_B else "P9",
                expert=expert,
                steer=steer,
                longitudinal=lon,
                speed_residual=speed,
                weight=weight,
                **{
                    k: json.dumps(z[k]) for k in ("valid", "target", "cmd", "target_speed", "speed")
                },
            )
        )
    a = np.array(result)
    e, s, l, v = np.average(a[:, :4], axis=0, weights=a[:, 4])
    vec = np.array([s / 0.085 * math.sqrt(0.5), l / 0.15 * 0.5, v / 0.8 * 0.5])
    return e, l, v, vec


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / denom if denom else None


rules = []
stats, G = matrices("P9")
for scope, raw in [("p1_four", four), ("suffix", suffix)]:
    data = {b: scalars(scope, b, s) for b, s in raw.items()}
    for p in pan:
        if scope == "suffix" and p["train"] != "1":
            continue
        key = p["key"]
        edge = edges[key]
        a, x, y = [p[k] for k in "axy"]

        def emit(rule, scores, origin, extra={}):
            left, right = scores
            ok = None not in scores
            tie = ok and abs(left - right) <= tol
            pick = (
                ""
                if not ok
                else ("c065-14" if x == "c065-12" else "tie")
                if tie
                else x
                if left > right
                else y
            )
            rules.append(
                dict(
                    key=key,
                    a=a,
                    x=x,
                    y=y,
                    scope="proxy" if rule == "joint_J" else scope,
                    rule=rule,
                    score_x=left,
                    score_y=right,
                    choice=pick,
                    tie=int(tie),
                    status="ok" if ok else "unavailable",
                    source=origin,
                    **extra,
                )
            )

        for rule, fn in [
            ("expert_near", lambda u, v: -abs(u[0] - v[0])),
            ("longitudinal", lambda u, v: u[1] * v[1]),
            ("speed", lambda u, v: u[2] * v[2]),
            ("vector", lambda u, v: cosine(u[3], v[3])),
        ]:
            emit(
                rule,
                [fn(data[a], data[b]) for b in (x, y)],
                "P1" if scope == "p1_four" else "P4+P9",
            )
        if scope == "p1_four":
            z = {k: float(products[key][k]) for k in ("aa", "xx", "yy", "ax", "ay")}
            emit(
                "gradient",
                [
                    z["a" + k] / math.sqrt(z["aa"] * z[k + k]) if z["aa"] * z[k + k] > 0 else None
                    for k in ("x", "y")
                ],
                "P1",
                z,
            )
            if p["train"] == "1":
                A = stats(a)

                def score(b):
                    B = stats(b)
                    w = joint(A, B)
                    return -loss(A, w)[0] - loss(B, w)[0]

                emit("joint_J", [score(x), score(y)], "A_Q192")
savecsv(folder / "rule_inputs.csv", records)
savecsv(folder / "rules.csv", rules)
