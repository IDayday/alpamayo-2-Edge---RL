"""Fixed design helpers for G1-G3. Read-only preview, no simulation or dispatch."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
ORDERS = ("1222251", "1222252")
V_OFFSET = 20261228
OTHER = {"P": "S", "L": "S", "R": "S", "D": "P", "S": "P"}
ROUTES = {"repeat_b": ("D", "C", "B", "N"), "repeat": ("D", "C", "N"),
          "single": ("C", "N"), "stop": ()}


def rows(name):
    with (RESEARCH / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def first_menu(f):
    if f < 8 or (f - 8) % 5:
        raise ValueError("not a control frame")
    alt = f - 15 if f >= 23 else f + 15
    # Priority, not completion order. Gates in PROTOCOL govern conditional dispatch.
    return ((f, 5), (alt, 5), (f, 15), (alt, 15))


def anchors():
    bank = "student_value/results/S1/bank/"
    panel = {r["case"]: r for r in rows(bank + "panel.csv")}
    n = {r["case"]: int(r["candidate"])
         for r in rows("student_value/results/S2/frozen/assignments.csv")
         if r["arm"] == "N" and r["parent"] == "A"}
    branches = {(r["case"], int(r["candidate"])): r
                for r in rows(bank + "branches.csv")}
    programs = {}
    for r in rows("compatibility/results/P1/substitutions.csv"):
        key = r["case"], int(r["idx"])
        meta = int(r["entry"]), r["program"]
        if programs.setdefault(key, meta) != meta:
            raise ValueError("ambiguous historical program")
    if set(n) != {c for c, r in panel.items() if int(r["bank"])}:
        raise ValueError("teaching panel mismatch")
    out = []
    for c, idx in sorted(n.items()):
        r = branches[c, idx]
        f, prog = programs[c, idx]
        if (int(r["N"]) != 1 or int(r["start"]) != f or
                r["drive"] != panel[c]["drive"] or int(panel[c]["K"])):
            raise ValueError("owner, role or entry mismatch")
        x = prog[0]  # expected only, resolve actual first actor on server before lock
        out.append(dict(case=c, drive=r["drive"], candidate=idx, program=prog,
                        x=x, y=OTHER[x], grid=first_menu(f)))
    summary = dict(total=len(panel), sources=len({x["drive"] for x in panel.values()}),
                   K=sum(int(r["K"]) for r in panel.values()), M=len(out),
                   M_sources=len({r["drive"] for r in out}), branches=len(branches),
                   first_actor=dict(Counter(r["x"] for r in out)),
                   earlier=sum(r["grid"][1][0] < r["grid"][0][0] for r in out))
    return out, summary


def second_times(release, end):
    """end is exclusive. Two offsets, keep room for one student cycle either side."""
    if release < 13 or (release - 8) % 5:
        raise ValueError("not a handback frame")
    def align(t):
        return 8 + 5 * ((t - 8) // 5)
    times = [max(release + 5, align(end - gap)) for gap in (20, 35)]
    return tuple(dict.fromkeys(t for t in times if t + 20 <= end))


def covered(panel):
    # Each argument maps a unique case to its drive; a row count is not a sample size.
    return len(panel) >= 6 and len(set(panel.values())) >= 4


def replicated(panel, confirmed):
    confirmed = set(confirmed)
    if not confirmed.issubset(panel):
        raise ValueError("out-of-panel validation")
    return (covered(panel) and 3 * len(confirmed) >= 2 * len(panel)
            and len({panel[c] for c in confirmed}) >= 3)


def b_covered(repeat, matched):
    matched = set(matched)
    if not matched.issubset(repeat):
        raise ValueError("unregistered comparison case")
    subset = {c: repeat[c] for c in matched}
    return covered(subset) and 3 * len(matched) >= 2 * len(repeat)


def route(repeat_ok, single_ok, b_ok):
    # Only after both fixed validation decisions are final. b_ok = b_covered(R, R_B).
    if repeat_ok:
        return "repeat_b" if b_ok else "repeat"
    return "single" if single_ok else "stop"


def train_budget(name):
    arms = ROUTES[name]
    heads = 2 * len(set(arms) - {"N"})
    return dict(arms=arms, new_heads=heads, updates=heads * 3000,
                episodes=280 * 2 * len(arms))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--anchors", action="store_true", help="server-local JSONL to stdout")
    args = cli.parse_args()
    panel, summary = anchors()
    if args.anchors:
        for item in panel:
            print(json.dumps(item))
    else:
        print(json.dumps(dict(status="design_only", preview=summary,
                              routes={key: train_budget(key) for key in ROUTES}), indent=2))
