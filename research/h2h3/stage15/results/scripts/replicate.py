"""Run only CPU checks on the released files. The output directory must be new."""

from pathlib import Path
import csv, hashlib, sys, gzip, json
import numpy as np
from research.h2h3.stage15 import replay
from report_b import run as br, read
from report_c import run as cr


def verify(src):
    for line in (src / "SHA256SUMS").read_text().splitlines():
        sha, key = line.split("  ", 1)
        assert hashlib.sha256((src / key).read_bytes()).hexdigest() == sha, key


def compare(a, b):
    u = read(a)
    v = read(b)
    assert len(u) == len(v) > 0
    for i, (x, y) in enumerate(zip(u, v)):
        assert x.keys() == y.keys()
        for key, val in x.items():
            if val != y[key]:
                assert np.isclose(
                    float(val), float(y[key]), atol=1e-10, rtol=1e-8, equal_nan=True
                ), (a, key, i)


def check_d(src):
    pairs = read(src / "D/pairs.csv")
    catalog = read(src / "D/catalog.csv")
    demo = read(src / "D/teachers.csv")
    assert len(catalog) == 280 and len(demo) == 562
    from collections import Counter

    count = Counter()
    for p in pairs:
        good = (
            float(p["ds_gap"]) <= 2
            and float(p["route_gap"]) <= 2
            and (int(p["switch_gap"]) >= 10 or float(p["rms"]) >= 0.5)
        )
        assert good == (p["screen"] == "pass")
        count[p["case"]] += good
    for x in catalog:
        k = (
            int(hashlib.sha256(("stage15-split-241223/" + x["drive"]).encode()).hexdigest()[:8], 16)
            % 10
        )
        assert x["split"] == ["candidate", "calibration", "confirmation"][int(k >= 5) + int(k >= 7)]
        assert int(x["pairs"]) == count[x["case"]]


def check_c(src):
    from collections import defaultdict

    path = src / "C"
    tab = defaultdict(list)
    import gzip, json

    for name, key in json.loads((path / "SEALED.json").read_text())["sha256"].items():
        raw = (
            (path / name).read_bytes()
            if (path / name).exists()
            else gzip.decompress((path / (name + ".gz")).read_bytes())
        )
        assert hashlib.sha256(raw).hexdigest() == key
    from report_b import response

    orig = {}
    for x in read(response.STAGE1 / "frozen_predictions/forecast.csv"):
        for a in ("A", "B"):
            orig[x["case"], x[a]] = float(x[a + "_margin"])
        orig[x["case"], "root"] = float(x["parent_margin"])
    with gzip.open(path / "window_scores.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            tab[r["case"], r["arm"]].append(r)
    events = {(r["case"], r["plan"]): r for r in read(path / "events.csv") if r["rep"] == "0"}
    assert len(events) == 1090 and sum(map(len, tab.values())) == 18000
    for r in read(path / "margins.csv"):
        key = r["case"], r["arm"]
        values = tab[key]
        name = r["layer"]
        if name == "C5":
            score = float(events[key]["margin"])
        elif name == "C1":
            score = orig[key]
        elif name == "C5_duration":
            continue
        else:
            if name == "C2" or "_anchors_" in name:
                values = [x for x in values if x["anchor"] == "1"]
            field = "linear" if name in ["C2", "C3"] else name.split("_")[-1]
            score = min(float(x[field]) for x in values)
        assert np.isclose(score, float(r["margin"]))


def main(src, out):
    verify(src)
    out.mkdir(parents=True, exist_ok=False)
    replay.analyze(src / "A/a_results.csv", out / "A")
    for key in ("by_head.csv", "contrasts.csv"):
        compare(out / "A" / key, src / "A" / key)
    for panel in ["audit32", "expanded"]:
        for k in [4, 16]:
            name = f"{panel}_K{k}"
            br(src / "B" / name, out / name)
            compare(out / name / "summary.csv", src / "B/scores" / name / "summary.csv")
            compare(out / name / "cases.csv", src / "B/scores" / name / "cases.csv")
            for b in ("bg0", "bg1"):
                for file in ("balance.csv", "groups.csv", "scenes.csv"):
                    compare(out / name / b / file, src / "B/scores" / name / b / file)
    from timeline import run as timing
    from strata import run as strata

    strata(src / "A", out / "A")
    for key in ("within_pair.csv", "within_head.csv"):
        compare(out / "A" / key, src / "A" / key)
    check_c(src)
    cr(src / "C", out / "C")
    for key in ["paired.csv", "summary.csv"]:
        compare(out / "C" / key, src / "C" / key)
    timing(src / "C", out / "C")
    compare(out / "C/timing.csv", src / "C/timing.csv")
    check_d(src)
    print("A/B/C/D public checks passed")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1], Path(sys.argv[1]))
