"""Derive C1-C5 signed margin scores without using outcome labels."""

from common15 import *
from collections import defaultdict
import numpy as np

C = O / "C"
head = ["root", *arms]
focus = js(O / "plan/limits.json")["events"] + js(O / "plan/limits.json")["source"]


def run(dest):
    dest.mkdir(exist_ok=False)
    paths = sorted((C / "roll").glob("*.npz"))
    assert len(paths) == 3600
    windows = []
    inputs = []
    for p in paths:
        with np.load(p) as cache:
            q = dict(cache)
            c = str(q["scene"])
            f = int(q["frame"])
            n = int(q["n"])
            assert q["err"] < 1e-4
            rr = [
                a
                for a in (C / "isolated").glob(f"*react/{c}/{f}.npy")
                if (a.parent / "ok.json").exists()
            ]
            assert len(rr) == 1, (c, f)
            rx = np.load(rr[0])
            assert rx.shape == q["actor"].shape == (20, n)
            inputs.append(
                dict(
                    case=c,
                    frame=f,
                    roll_sha=sha(p),
                    fm_sha=str(q["hash"]),
                    react_sha=sha(rr[0]),
                    first_ctrl_err=float(q["err"]),
                    traffic_pose_error=js(rr[0].parent / "ok.json")["max_err"],
                )
            )
            for j, a in enumerate(head):
                row = dict(
                    case=c,
                    frame=f,
                    arm=a,
                    anchor=int(q["near"]),
                    ticks=n,
                    rms2=float(q["rms"][j - 1]) if j else 0.0,
                    linear=float(q["linear"][j].min()),
                    kind=q["kind"][q["linear"][j].argmin()],
                )
                span = slice(j * 4, (j + 1) * 4)
                for k in (5, 10, 20):
                    for key, x in [("fixed", q["actor"]), ("reactive", rx)]:
                        arr = np.minimum(q["lane"][span, :k], x[span, :k]).min(1)
                        row[key + str(k)] = float(arr.mean())
                windows.append(row)
    writecsv(dest / "window_scores.csv", windows)
    writecsv(dest / "input_trace.csv", inputs)
    orig = defaultdict(dict)
    names = set()
    for v in csvs(S / "frozen_predictions/forecast.csv"):
        c = v["case"]
        names.add(c)
        for key in "AB":
            orig[c][v[key]] = (float(v[key + "_margin"]), float(v[key + "_rms"]))
        orig[c]["root"] = (float(v["parent_margin"]), 0.0)
    full = {v["case"]: int(v["n"]) for v in csvs(C / "full.csv")}
    output = []
    timeline = []
    events = []
    table = defaultdict(list)
    for row in windows:
        table[row["case"], row["arm"]].append(row)
    for p in sorted((C / "events").glob("*.json")):
        details, stream = js(p)
        events.append(details)
        if details["case"] in focus:
            timeline += stream
    assert len(events) == 1202
    for c in sorted(names):
        for a in head:
            rows = table[c, a]
            anchors = [r for r in rows if r["anchor"]]
            assert len(anchors) == 4 and len(rows) == full.get(c, 4)
            history = json.loads((C / f"events/{c}-{a}-0.json").read_text())
            m, serie = history
            rms = np.sqrt(np.mean([r["rms2"] for r in anchors]))
            lane = [r["lane"] for r in serie]
            persistent = np.lib.stride_tricks.sliding_window_view(lane, 5).max(axis=1)

            def add(stage, score, f=None, n=None):
                output.append(
                    dict(
                        case=c,
                        drive=cases[c]["drive"],
                        full=int(c in full),
                        arm=a,
                        layer=stage,
                        margin=score,
                        frame=f,
                        windows=n,
                        frozen_rms=orig[c][a][1],
                        anchor_rms=rms,
                        fragility=-orig[c]["root"][0],
                    )
                )

            add("C1", orig[c][a][0], n=4)
            for span, sub in [("anchors", anchors), ("full", rows)]:
                if span == "full" and c not in full:
                    continue
                for item in (
                    "linear",
                    "fixed5",
                    "fixed10",
                    "fixed20",
                    "reactive5",
                    "reactive10",
                    "reactive20",
                ):
                    chosen = min(sub, key=lambda t: (t[item], t["frame"]))
                    name = (
                        ("C2" if span == "anchors" else "C3")
                        if item == "linear"
                        else "C4_" + span + "_" + item
                    )
                    add(name, chosen[item], chosen["frame"], len(sub))
            add(
                "C5",
                m["margin"],
                m["lane_frame"] if m["min_lane"] <= m["min_actor"] else m["actor_frame"],
            )
            add("C5_duration", min(m["min_actor"], persistent.min()))
    writecsv(dest / "margins.csv", output)
    writecsv(dest / "events.csv", events)
    writecsv(dest / "event_trace.csv", timeline)
    from pack_b import seal

    seal(dest)


if __name__ == "__main__":
    run(C / "isolated" / "sealed")
