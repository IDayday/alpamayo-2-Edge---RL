"""Derive a fixed diagnostic cohort and budgets from the published stage 1 results."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path

from ..design import NAMES, SOURCE, read, write

ROOT = Path(__file__).resolve().parents[1] / "stage1"
BASE = "d6338115518a7df8668cb8ce813d704cba1383bb"
MANIFEST = "1c4998f084620e56fdfecea66822e462be1c20ba9f56f0c84f87a9dd99dba9dd"
ORDER = 1222240
EVENTS = ("c028", "c039", "c084", "c101", "c146", "c157", "c194", "c236", "c239")
PAIRS = (("G00", "G01"), ("G10", "G11"))
CHECKPOINTS = (10, 50, 100, 300, 500)
RESULTS = (
    "run_id",
    "success",
    "termination",
    "contacts",
    "ds",
    "fallback",
    "episode_sha",
    "trajectory_sha",
)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = ROOT / "SHA256SUMS"
    if file_sha(manifest) != MANIFEST:
        raise ValueError(
            "Stage 1 manifest changed. Check the pinned Git revision and line endings."
        )
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"Stage 1 archive mismatch: {name}")


def dump(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def inputs():
    verify()
    panel = {r["case"]: r for r in read(ROOT / "scores/paired.csv")}
    heads = {r["plan"]: r for r in read(ROOT / "training/training.csv")}
    events = {
        c
        for c, r in panel.items()
        if r["group"] == "keep" and any(r[a + "_strict"] != r[b + "_strict"] for a, b in PAIRS)
    }
    if events != set(EVENTS) or {c for c, r in panel.items() if r["group"] == "source"} != set(
        SOURCE
    ):
        raise ValueError("Unexpected source or discordant roster")
    jobs = []
    # Separate queues per replica. Reverse the four policy slots in replica 2.
    for rep in (1, 2):
        for i, c in enumerate(sorted(events | set(SOURCE))):
            seq = NAMES[i % 4 :] + NAMES[: i % 4]
            for slot, arm in enumerate(seq if rep == 1 else seq[::-1]):
                h = heads[arm]
                jobs.append(
                    dict(
                        job=f"r{rep}-{c}-{arm}",
                        rep=str(rep),
                        case=c,
                        drive=panel[c]["drive"],
                        subset="source" if c in SOURCE else "event",
                        plan=arm,
                        slot=str(slot),
                        train_seed=str(ORDER),
                        eval_seed="0",
                        head_sha256=h["head_sha256"],
                        assignment_digest=h["assignment_digest"],
                    )
                )
    return jobs, panel


def prepare(out):
    jobs, _ = inputs()
    probes = [
        r
        for r in read(ROOT / "frozen_predictions/anchors.csv")
        if r["group"] != "source" and r["pilot"] == "True"
    ]
    if len(probes) != 436 or sum(r["split"] == "audit32" for r in probes) != 64:
        raise ValueError("Unexpected Stage 1 anchor layout")
    # Preserve the two-frame split for B. Export all four original anchors for C.
    windows = [r for r in read(ROOT / "frozen_predictions/windows.csv") if r["case"] in EVENTS]
    forecast = [r for r in read(ROOT / "scores/forecast_truth.csv") if r["case"] in EVENTS]
    out.mkdir(parents=True, exist_ok=False)
    write(out / "a_jobs.csv", jobs)
    with (out / "a_template.csv").open("x", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerow([*jobs[0], *RESULTS])
    write(out / "b_probes.csv", probes)
    write(out / "c_windows.csv", windows)
    write(out / "c_contrasts.csv", forecast)
    dump(
        out / "limits.json",
        dict(
            stage1_commit=BASE,
            stage1_sha256sums=MANIFEST,
            historical_order=ORDER,
            stage1_eval_seed=0,
            source=SOURCE,
            events=EVENTS,
            new_scored_rollouts=len(jobs),
            extra_orders=0,
            extra_full_fits=0,
            original_schedule_steps=3000,
            prefix_checkpoints=CHECKPOINTS,
            max_prefix_steps_total=len(NAMES) * max(CHECKPOINTS),
            audit32_noise_seeds=list(range(62001, 62005)),
            extended_noise_seeds=list(range(62001, 62017)),
            expanded_drift_split=["audit32", "audit_rest"],
            exploratory=True,
        ),
    )
    dump(out / "inputs_sha256.json", {p.name: file_sha(p) for p in sorted(out.iterdir())})
    print(
        f"{len(jobs)} paired replay jobs, {len(probes)} old anchor rows. No GPU jobs launched. See {out}"
    )
