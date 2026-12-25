"""Render diagnostic tables and a paired loss chart from the exported data, no GPU."""

from pathlib import Path
import csv, json
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def describe_drift(out):
    rows = read(out / "noise_splits.csv")
    lines = [
        "# 固定历史上的行为变化",
        "",
        "数值依次为均值 / 中位数 / P90。前两项偏移越小表示越接近父策略。第三项使用独立噪声对估计，保留负值。每场先取两个决策的平均，每场等权。",
    ]
    metrics = ["paired_mse", "energy_v", "energy_u"]

    def stats(r):
        return " / ".join(f"{float(r[k]):.5f}" for k in ("mean", "median", "p90"))

    keys = ["G00", "G01", "G10", "G11"]
    noise = []
    for phase, subset, title in [
        ("pilot", "control", "校准 32 场"),
        ("audit", "keep", "独立复核 32 场"),
        ("pilot", "source", "源场景 5 场"),
    ]:
        lines.append("## " + title)
        lookup = {
            (r["arm"], r["metric"], r["draws"]): r
            for r in rows
            if r["phase"] == phase and r["subset"] == subset
        }
        table(
            lines,
            ["组别", *metrics],
            [[a] + [stats(lookup[a, m, "full"]) for m in metrics] for a in keys],
        )
        for a in keys:
            noise.append(
                [title, a]
                + [
                    " / ".join(f"{float(lookup[a, m, s]['mean']):.5f}" for s in ("first", "last"))
                    for m in metrics
                ]
            )
    lines.extend(
        [
            "## 配对偏移量比较",
            "",
            "每一行比较两个学生相对同一父策略的偏移。均值与 P90 的相对差都须不超过阈值，两项指标都须通过。",
        ]
    )
    table(
        lines,
        ["阶段", "配对", "指标", "均值差", "P90 差", "5% / 10% / 20%"],
        [
            [
                r["phase"],
                r["left"] + "–" + r["right"],
                r["metric"],
                f"{float(r['relative_gap']):.4%}",
                f"{float(r['p90_relative_gap']):.4%}",
                " / ".join("过" if r["pass" + k] == "1" else "未过" for k in ["5", "10", "20"]),
            ]
            for r in read(out / "drift_tolerance.csv")
        ],
    )
    lines.extend(
        [
            "## 噪声分半",
            "",
            "每格给出前两个和后两个噪声的均值。K=2 的两份估计波动大，只作敏感性诊断。奇偶分法见 noise_splits.csv。",
        ]
    )
    table(lines, ["样本", "组别", *metrics], noise)
    lines.extend(
        [
            "## 已测旧场景的描述统计",
            "",
            "70 个去重的旧场景含有定向补测，不能外推到全部 218 场。c019 为独立诊断对象，保留它的原始结果。",
        ]
    )
    allrows = read(out / "observed_keep.csv")
    table(
        lines,
        ["范围", "数量", "组别", *metrics],
        [
            [subset, next(r["n"] for r in allrows if r["subset"] == subset), a]
            + [
                stats(
                    next(
                        r
                        for r in allrows
                        if r["subset"] == subset and r["arm"] == a and r["metric"] == m
                    )
                )
                for m in metrics
            ]
            for subset in ["all_observed", "without_c019", "without_four"]
            for a in keys
        ],
    )
    (out / "DRIFT.md").write_text("\n".join(lines))


def closed(out):
    effects = read(out / "forecast_truth.csv")
    areas = read(out / "action_vs_outcome.csv")
    # Post-training diagnostic only. Do not mix repeat measures with the primary.
    rows = []
    for phase in ("pilot", "audit", "diag"):
        for bg in ("0", "1"):
            sel = [r for r in areas if r["phase"] == phase and r["background"] == bg]
            for x in ("predicted_at_two", "projected_head_at_two", "measured_action_at_two"):
                truth = np.array([int(r["observed"]) for r in sel])
                dx = np.sign([float(r[x]) for r in sel])
                act = truth != 0
                rows.append(
                    dict(
                        phase=phase,
                        background=bg,
                        signal=x,
                        n=len(sel),
                        events=int(act.sum()),
                        correct=float(np.sum((1 + dx[act] * truth[act]) / 2)),
                        A_only=int((truth < 0).sum()),
                        B_only=int((truth > 0).sum()),
                    )
                )
    with (out / "mechanism_events.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    cases = sorted({r["case"] for r in effects if int(r["A_lost"]) or int(r["B_lost"])})
    colors = ["#dceeea", "#ad3825"]
    arms = ["G00", "G01", "G10", "G11"]
    count = len(cases)
    h = 167 + count * 25
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="660" height="{h}" viewBox="0 0 660 {h}" font-family="system-ui, sans-serif" font-size="14" fill="#142d41">',
        '<rect width="100%" height="100%" fill="white"/>',
        "<title>Strict retention on prior successes with at least one loss</title>",
    ]

    def label(x, y, s, size=14):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}">{s}</text>')

    label(330, 25, "Strict retention · parent passed all rows", 19)
    label(330, 48, f"{count} of 218 scenes lost by at least one arm · red = loss, green = kept")
    label(196, 77, "L background")
    label(442, 77, "J background")
    for x, n in zip([60, 145, 247, 391, 493, 600], ["Scene", *arms, "Drive"]):
        label(x, 100, n)
    items = {(r["case"], r["background"]): r for r in effects}
    for i, c in enumerate(cases):
        y = 111 + i * 25
        label(60, y + 16, c)
        label(600, y + 16, items[c, "0"]["drive"])
        for j, x in enumerate([145, 247, 391, 493]):
            lost = int(items[c, str(j // 2)]["AB"[j % 2] + "_lost"])
            svg.append(
                f'<rect x="{x - 49}" y="{y}" width="98" height="22" rx="2" fill="{colors[lost]}"/>'
            )
            if lost:
                svg.append(f'<text x="{x}" y="{y + 16}" fill="white" text-anchor="middle">×</text>')
    label(330, h - 18, "Each pair differs only in the five source assignments · seed 1222240", 13)
    (out / "losses.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")
