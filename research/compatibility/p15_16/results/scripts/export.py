import math

"""Archive only raw values, technical records and frozen pretraining outputs."""

from jobs import *
from archive import Jsonl
from contextlib import ExitStack
import gzip, shutil, re, subprocess, shlex, math

dest = CODE.parent
statuses = []
actor_ids = {}


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            k: (
                actor_ids.setdefault(str(v), "actor" + str(len(actor_ids) + 1).zfill(5))
                if k in ("id", "agent_id") and v not in (None, "")
                else clean(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def sanitize(text):
    for key in sorted(
        ("OLD1314", "OLD1012", "OLD789", "OLD456", "OLD", "CODE", "O", "Y", "H15", "H", "R", "P"),
        key=lambda k: -len(os.environ[k]),
    ):
        text = text.replace(os.environ[key], "$" + key)
    for c, t in cases().items():
        text = text.replace(t, c)
    text = re.sub(r'/(?:mnt|root|tmp|home|app)/[^\s"\x27\]\)]+', "<runtime>", text)
    return re.sub(
        r"\b[0-9a-f]{16}\b",
        lambda m: (
            m.group()
            if m.group().isdigit()
            else actor_ids.setdefault(m.group(), "actor" + str(len(actor_ids) + 1).zfill(5))
        ),
        text,
    )


def closed(stage):
    results = []
    dispatch = []
    with ExitStack() as stack:
        streams = {
            k: stack.enter_context(Jsonl(dest / stage, k))
            for k in ("queries", "ticks", "events", "virtual", "errors")
        }
        for j in rows("episodes"):
            if j["stage"] != stage:
                continue
            d = O / "native" / j["job"]
            r = js(d / "result.json")
            results.append(r)
            statuses.append(
                dict(
                    js(d / "status.json"),
                    case=j["case"],
                    seed=j["train_seed"],
                    rep=j["rep"],
                    block=j["block"],
                )
            )
            for attempt, out in enumerate(sorted(p for p in d.iterdir() if p.is_dir()), 1):
                if (out / "dispatch.json").exists():
                    z = js(out / "dispatch.json")
                    z["worker"] = next(
                        (
                            h
                            for h in ("worker-1", "worker-6", "worker-7", "35e0")
                            if h in z["worker"]
                        ),
                        "authorized",
                    )
                    dispatch.append(dict(z, attempt=attempt))
                for key, file in streams.items():
                    path = out / (key + ".jsonl")
                    if path.exists():
                        for row in lines(path):
                            file.write(clean(dict(job=j["job"], attempt=attempt, **row)))
                metrics = out / "results/navsafe_metrics.json"
                if metrics.exists():
                    m = js(metrics)
                    streams["events"].write(
                        clean(
                            dict(
                                job=j["job"],
                                attempt=attempt,
                                event="termination",
                                status=m["status"],
                                frames=m.get("frames"),
                                metrics=m.get("metrics"),
                                breakdown=m.get("driving_score_breakdown"),
                                termination={
                                    k: v
                                    for k, v in m.get("termination", {}).items()
                                    if k != "detail"
                                },
                            )
                        )
                    )
                if r.get("rc", 0) or r["status"] in ("error", "fallback"):
                    for key in ("eval.log", "wrapper.log"):
                        path = out / key
                        if path.exists():
                            text = sanitize(path.read_text(errors="replace"))
                            for i in range(0, len(text), 65536):
                                streams["errors"].write(
                                    dict(
                                        job=j["job"],
                                        attempt=attempt,
                                        log=key,
                                        part=i // 65536,
                                        text=text[i : i + 65536],
                                    )
                                )
    savecsv(dest / stage / "episodes.csv", results)
    savecsv(dest / stage / "dispatch.csv", dispatch)


def observations(stage):
    refs = []
    with (
        Jsonl(dest / stage, "steps") as log,
        gzip.open(dest / stage / "slots.csv.gz", "wt", newline="") as file,
    ):
        writer = None
        for j in rows("train"):
            if j["stage"] != stage:
                continue
            d = O / "train" / j["head"]
            for row in read(d / "slots.csv"):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            for row in js(d / "log.json"):
                log.write(row)
            for k in (50, 100):
                refs.append(
                    dict(head=j["head"], step=k, init="RC102", padding_ref=j["padding_ref"])
                )
            statuses.append(dict(js(d / "status.json"), seed=j["seed"], group=j["group"]))
    if refs:
        savecsv(dest / stage / "checkpoints.csv", refs)
    reused = []
    with Jsonl(dest / stage, "dense") as log:
        for i, j in enumerate(rows("dense")):
            if j["stage"] != stage:
                continue
            d = O / "dense/rows" / str(i)
            statuses.append(dict(js(d / "status.json"), task=i))
            if (d / "reuse.csv").exists():
                reused += read(d / "reuse.csv")
            for k in range(10):
                for row in lines(d / f"{k}.jsonl"):
                    log.write(dict(task=i, **row))
    if reused:
        savecsv(dest / stage / "dense_reuse.csv", reused)
    names = {j["head"] for j in rows("fm4") if j["stage"] == stage}
    with Jsonl(dest / stage, "fm4") as log:
        for record in rows("keep"):
            phase = "P16b" if stage == "P16b" else "P15"
            for row in js(O / "fm4" / phase / record["row"] / "samples.json"):
                if row["head"] in names:
                    log.write(dict(row, stage=stage))


def cleanup():
    records = []
    for host in ("35e0", "worker-6", "worker-7", "worker-1"):
        cmd = (
            "source "
            + shlex.quote(str(O / "env"))
            + "; bash "
            + shlex.quote(str(CODE / "worker.sh"))
            + " - stop_monitors"
        )
        try:
            proc = subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", host, cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
            records.append(dict(worker=host, rc=proc.returncode))
        except subprocess.TimeoutExpired:
            records.append(dict(worker=host, status="timeout"))
    write(dest / "plan/monitor_cleanup.json", records)


def main():
    subprocess.run([sys.executable, str(CODE / "events.py")], check=True)
    tags = [
        line.split()[1]
        for line in (O / "commands").read_text().splitlines()
        if line.split()[3] != "meter"
    ]
    subprocess.run([sys.executable, str(CODE / "wait_tasks.py"), *tags], check=True)
    shutil.copytree(O / "plan", dest / "plan", dirs_exist_ok=True)
    for stage in ("P15a", "P15b", "P15c", "P16a", "P16b"):
        (dest / stage).mkdir(exist_ok=True)
        closed(stage)
        if stage != "P16a":
            observations(stage)
    for file in ("frozen.json", "solver_rows.csv", "episodes.csv"):
        shutil.copyfile(O / "P16a" / file, dest / "P16a" / file)
    with Jsonl(dest / "P16a", "anchors") as log:
        for row in js(O / "P16a/anchors.json"):
            log.write(row)
    for phase in ("P15", "P16b"):
        for row in rows("keep"):
            statuses.append(js(O / "fm4" / phase / row["row"] / "status.json"))
    statuses.append(
        dict(
            stage="P16a",
            job="freeze",
            state="frozen",
            mode="pretraining",
            progress=32,
            end=js(O / "P16a/frozen.json")["completed_at"],
            devices=0,
        )
    )
    meter_tags = {
        line.split()[1]
        for line in (O / "commands").read_text().splitlines()
        if line.split()[3] == "meter"
    }
    for path in (O / "logs").glob("*.rc"):
        if path.read_text().strip() != "0":
            statuses.append(
                dict(
                    job=path.stem,
                    state="stopped_by_policy" if path.stem in meter_tags else "error",
                    reason="600-second monitoring policy"
                    if path.stem in meter_tags
                    else "see runtime logs",
                    end=path.stat().st_mtime,
                )
            )
    write(dest / "plan/monitor_policy.json", js(O / "monitor_policy.json"))
    savecsv(dest / "status.csv", statuses)
    commands = []
    for row in (O / "commands").read_text().splitlines():
        worker, tag, devices, mode, *args = row.split()
        if mode == "meter":
            continue
        commands.append(
            dict(
                worker=worker,
                tag=tag,
                devices=devices,
                mode=mode,
                args=" ".join(args),
                rc=int((O / "logs" / (tag + ".rc")).read_text()),
            )
        )
    savecsv(CODE / "commands.csv", commands)
    with Jsonl(dest, "runtime_logs") as log:
        for cmd in commands:
            text = sanitize((O / "logs" / cmd["tag"]).read_text(errors="replace"))
            for i in range(0, len(text), 65536):
                log.write(
                    dict(tag=cmd["tag"], rc=cmd["rc"], part=i // 65536, text=text[i : i + 65536])
                )
    with gzip.open(dest / "gpu.csv.gz", "wt") as file:
        print("time,device,memory_MiB,utilization,mean_5m,mean_15m,allocation", file=file)
        for p in sorted((O / "logs").glob("gpu-*.csv")):
            for row in p.read_text().splitlines():
                print(row, p.stem[4:], sep=",", file=file)
    savecsv(
        dest / "plan/reuse.csv",
        [
            dict(kind="checkpoint", head=j["head"], origin="p13_14/results", source=j["source"])
            for j in rows("heads")
            if j["source"] == "P14"
        ]
        + [
            dict(kind="fixed_inputs", origin="Stage1 H, P14 FM4, P9 root"),
            dict(kind="virtual_budgets", origin="p10_12/results/P12a/budgets.csv"),
        ],
    )
    cfg = js(R / "research/compatibility/p13_14/results/scripts/config.json")
    cfg["training"].update(
        budget_steps=2800,
        padding="padding_ref actual old rank, P16 common extensions only",
        exposures="P15a 125 source, P15b 375, P15c/P16b 500, K 300",
    )
    cfg["virtual"] = dict(
        coefficient=1.0,
        steps=10,
        hook="action_out_proj input within each native sampling call",
        intervention="normalized endpoint before trajectory decode",
        training_gate="P16a/frozen.json",
    )
    cfg["archive"] = dict(jsonl_uncompressed_limit=2 * 1024**2, independent_gzip=True)
    write(CODE / "config.json", cfg)
    cleanup()


if __name__ == "__main__":
    with claim(O / "export"):
        main()
