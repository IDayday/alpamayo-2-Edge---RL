"""Redraw anonymous figures using only result tables. Run as python figures.py RESULTS."""

import csv, gzip, sys, html
from pathlib import Path


def rows(p):
    return list(csv.DictReader(p.open()))


class Chart:
    def __init__(self, w, h, title):
        self.c = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Arial,sans-serif"><title>{title}</title><rect width="100%" height="100%" fill="#fafbfe"/>'
        ]
        self.text(24, 34, title, 20)

    def text(self, x, y, t, size=13, color="#152841", anchor="start"):
        self.c.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{html.escape(str(t))}</text>'
        )

    def line(self, x, y, X, Y, col="#ced7e0", w=1):
        self.c.append(
            f'<path d="M{x},{y} L{X},{Y}" fill="none" stroke="{col}" stroke-width="{w}"/>'
        )

    def dot(self, x, y, r, col):
        self.c.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>')

    def save(self, p):
        p.write_text("\n".join(self.c + ["</svg>"]) + "\n")


colors = ["#1765ad", "#de6639", "#008677", "#80479f"]


def draw(d):
    chart = Chart(930, 430, "Replacement response on 184 parent histories (two frames per case)")
    data = rows(d / "B/scores/expanded_K4/summary.csv")
    chart.text(
        24,
        58,
        "Mean direction cosine with 3,000 steps. Lines show 95% drive-bootstrap intervals at fixed K = 4.",
    )
    for j, key in enumerate(["L", "J", "J-L"]):
        x = 150 + 268 * j
        chart.text(x + 90, 87, key, 16, colors[j], "middle")
        for tick in [-0.2, 0, 0.2, 0.4, 0.6, 0.8]:
            z = x + (tick + 0.2) * 201
            chart.line(z, 102, z, 391, "#8a9eb2" if tick == 0 else "#e3e8ed")
            chart.text(z, 411, str(tick), 11, anchor="middle")
        for i, k in enumerate(["192", "384", "10", "50", "100", "300", "500"]):
            r = next(r for r in data if r["target"] == key and r["predictor"] == k)
            y = 123 + 40 * i
            if j == 0:
                chart.text(24, y + 4, k + (" dims" if i < 2 else " steps"))

            def loc(field):
                return x + (float(r[field]) + 0.2) * 201

            chart.line(loc("cos_lo"), y, loc("cos_hi"), y, colors[j], 2)
            chart.dot(loc("cos"), y, 5, colors[j])
            chart.text(x + 220, y + 4, "%.2f" % float(r["cos"]), 12, colors[j], "middle")
    chart.save(d / "response.svg")
    chart = Chart(962, 718, "Executed geometry in the nine selected cases")
    chart.text(
        24,
        60,
        "Minimum of lane and actor clearance (m), clipped to ±1 m. Time is relative to the first evaluation of each arm.",
    )
    chart.text(
        24,
        80,
        "Each trace ends at termination. Red marks a strict failure. This figure uses post-training information.",
    )
    for j, k in enumerate(["G00", "G01", "G10", "G11"]):
        chart.line(35 + 125 * j, 104, 60 + 125 * j, 104, colors[j], 3)
        chart.text(68 + 125 * j, 108, k)
    with gzip.open(d / "C/event_trace.csv.gz", "rt") as f:
        traces = list(csv.DictReader(f))
    for i, c in enumerate(["c028", "c039", "c084", "c101", "c146", "c157", "c194", "c236", "c239"]):
        x = 42 + (i % 3) * 310
        y = 205 + (i // 3) * 190
        chart.text(x, y - 57, c, 16)
        data = [r for r in traces if r["case"] == c and r["rep"] == "0" and r["plan"] != "root"]
        chart.line(x, y, x + 258, y, "#798698")
        for tick in range(0, 41, 10):
            x0 = x + tick * 6.4
            chart.line(x0, y - 48, x0, y + 48, "#e0e4eb")
            chart.text(x0, y + 66, f"{tick}s", 11, anchor="middle")
        for j, k in enumerate(["G00", "G01", "G10", "G11"]):
            pts = [
                (
                    x + int(r["frame"]) * 0.64,
                    y - 46 * max(-1, min(1, float(r["lane"]), float(r["actor"]))),
                )
                for r in data
                if r["plan"] == k
            ]
            fail = (
                next(
                    r["initial"]
                    for r in rows(d / "A/by_head.csv")
                    if r["case"] == c and r["plan"] == k
                )
                == "0"
            )
            seg = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
            chart.c.append(
                f'<polyline points="{seg}" fill="none" stroke="{colors[j]}" stroke-width="1.8" opacity="0.85"/>'
            )
            if fail:
                chart.dot(*pts[-1], 3.6, "#b51723")
    chart.save(d / "events.svg")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
