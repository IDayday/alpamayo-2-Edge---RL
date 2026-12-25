"""Archive the run journals and anonymous inputs without model or sensor caches."""

from jobs import *
import gzip, shutil, re
from contextlib import ExitStack

dest = CODE.parent
status = []


def emit(f, z):
    print(json.dumps(z, separators=(",", ":"), allow_nan=False), file=f)


def arc(stage, name):
    return gzip.open(dest / stage / (name + ".jsonl.gz"), "wt", compresslevel=5)


def native_metrics(fp, path, job, attempt):
    if not path.exists():
        return
    m = js(path)
    emit(
        fp,
        dict(
            job=job,
            attempt=attempt,
            event="termination",
            status=m["status"],
            frames=m.get("frames"),
            metrics=m.get("metrics"),
            breakdown=m.get("driving_score_breakdown"),
            termination={k: v for k, v in m.get("termination", {}).items() if k != "detail"},
        ),
    )


def native(stage):
    jobs = [
        j for j in rows("p10_episodes" if stage == "P10" else "p11_episodes") if j["stage"] == stage
    ]
    results = []
    dispatch = []
    with ExitStack() as stack:
        fp = {k: stack.enter_context(arc(stage, k)) for k in ("queries", "ticks", "events")}
        for j in jobs:
            d = O / "native" / j["job"]
            r = js(d / "result.json")
            results.append(r)
            status.append(
                dict(
                    js(d / "status.json"),
                    **{k: j[k] for k in ("case", "train_seed", "rep", "block", "position")},
                )
            )
            for n, out in enumerate(sorted(p for p in d.iterdir() if p.is_dir()), 1):
                dp = out / "dispatch.json"
                if dp.exists():
                    v = js(dp)
                    v["worker"] = next(
                        (a for a in ("35e0", "worker-6", "worker-7") if a in v["worker"]),
                        "authorized",
                    )
                    dispatch.append(v)
                for key, file in fp.items():
                    p = out / (key + ".jsonl")
                    if p.exists():
                        for z in lines(p):
                            emit(file, dict(job=j["job"], attempt=n, **z))
                native_metrics(fp["events"], out / "results/navsafe_metrics.json", j["job"], n)
    savecsv(dest / stage / "episodes.csv", results)
    savecsv(dest / stage / "dispatch.csv", dispatch)


def patch():
    path = dest / "P10/patch"
    path.mkdir(exist_ok=True)
    rr = []
    with ExitStack() as stack:
        fp = {
            k: stack.enter_context(gzip.open(path / (k + ".jsonl.gz"), "wt"))
            for k in ("handoff", "ticks", "events", "plans")
        }
        for j in rows("p10_patch"):
            d = O / "P10" / j["job"]
            r = js(d / "result.json")
            rr.append(r)
            status.append(js(d / "status.json"))
            emit(
                fp["handoff"],
                dict(
                    **js(d / "handoff.json"),
                    source="P456/n025",
                    prefix_mode=r["prefix_mode"],
                    actual_cut=r["actual_cut"],
                ),
            )
            emit(fp["events"], dict(job=j["job"], **js(d / "events.json")))
            for z in js(d / "ticks.json"):
                emit(fp["ticks"], dict(job=j["job"], **z))
            for p in js(next(d.glob("*/plan_records.json")))["predictions"]:
                emit(
                    fp["plans"],
                    dict(
                        job=j["job"],
                        **{
                            k: v
                            for k, v in p.items()
                            if k
                            in (
                                "frame",
                                "selected_ego",
                                "selected_speeds_mps",
                                "is_warmup",
                                "ego_position",
                                "ego_heading",
                                "emergency_brake_triggered",
                            )
                        },
                    ),
                )
            native_metrics(fp["events"], d / "metrics.json", j["job"], 1)
    savecsv(path / "episodes.csv", rr)


def training(stage):
    heads = [j for j in rows("p11_heads") if j["stage"] == stage]
    refs = []
    with (
        arc(stage, "steps") as log,
        gzip.open(dest / stage / "slots.csv.gz", "wt", newline="") as file,
    ):
        w = None
        for j in heads:
            d = O / "train" / j["head"]
            for r in read(d / "slots.csv"):
                if w is None:
                    w = csv.DictWriter(file, fieldnames=r, lineterminator="\n")
                    w.writeheader()
                w.writerow(r)
            for z in js(d / "log.json"):
                emit(log, z)
            for k in (50, 100):
                refs.append(
                    dict(
                        head=j["head"],
                        step=k,
                        init="RC102",
                        source="new",
                        control_head=j["control_head"],
                    )
                )
            status.append(dict(js(d/"status.json"),seed=j['seed'],case=j['a'].split('-')[0] if j['role']=='AB' else 'c065'))
    savecsv(dest / stage / "checkpoints.csv", refs)
    with arc(stage, "dense") as file:
        for i, j in enumerate(rows("p11_dense")):
            if j["stage"] != stage:
                continue
            d = O / "dense/p11" / str(i)
            status.append(js(d / "status.json"))
            for k in range(10):
                for z in lines(d / f"{k}.jsonl"):
                    emit(file, z)


def fm(stage):
    with arc(stage, "fm4") as fp:
        for r in rows("keep"):
            d = O / "fm4" / stage.lower() / r["row"]
            for z in js(d / "samples.json"):
                emit(fp, z)
            status.append(dict(js(d / "status.json"), stage=stage))


def main():
    shutil.copytree(O / "plan", dest / "plan", dirs_exist_ok=True)
    for stage in ["P10", "P11a", "P11b", "P11c", "P12a"]:
        (dest / stage).mkdir(exist_ok=True)
    for p in (O / "P12a").glob("*.csv"):
        shutil.copyfile(p, dest / "P12a" / p.name)
    for stage in ("P10", "P11a", "P11b", "P11c"):
        native(stage)
        fm(stage)
        if stage != "P10":
            training(stage)
    patch()
    refs = []
    for r in rows("history"):
        refs.append(dict(kind="native", **r))
    for origin, stage in [("P8", "P10"), ("P9", "P10")]:
        refs.append(
            dict(
                kind="fm4",
                origin="p789/results/" + origin + "/fm4.jsonl.gz",
                head="root" if origin == "P9" else "P8 #14 and Mix-S",
                stage=stage,
            )
        )
    refs.append(
        dict(kind="dense", origin="p456/results/P4/P5 + p789/results/P8", head="root/P3/P5/P8")
    )
    savecsv(dest / "plan/reuse.csv", refs)
    for tag in ["p12"]:
        status.append(
            dict(
                stage="P12a",
                job=tag,
                mode="offline",
                state="done",
                devices=0,
                progress=48,
                source="A_Q192/proxy_native",
                start=(O / "logs" / (tag + ".pid")).stat().st_mtime,
                end=(O / "logs" / (tag + ".rc")).stat().st_mtime,
            )
        )
    commands = []
    for line in (O / "commands").read_text().splitlines():
        worker, tag, devices, mode, *args = line.split()
        if mode == "meter":
            continue
        while not (O / "logs" / (tag + ".rc")).exists():
            time.sleep(2)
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
    savecsv(dest / "status.csv", status)
    with gzip.open(dest / "runtime_logs.jsonl.gz", "wt") as f:
        repl = {
            str(v): "$" + k
            for k, v in [
                (k, os.environ[k])
                for k in ("OLD789", "OLD456", "OLD", "CODE", "O", "Y", "H15", "H", "R", "P")
            ]
        }
        tokens = {v: k for k, v in cases().items()}
        for j in commands:
            text = (O / "logs" / j["tag"]).read_text(errors="replace")
            for a, b in sorted(repl.items(), key=lambda v: -len(v[0])):
                text = text.replace(a, b)
            for a, b in tokens.items():
                text = text.replace(a, b)
            text = re.sub(r'/(?:mnt|root|tmp|home|app)/[^\s"\x27\]\)]+', "<runtime>", text)
            emit(f, dict(tag=j["tag"], rc=j["rc"], log=text))
    with gzip.open(dest / "gpu.csv.gz", "wt") as f:
        print("time,device,memory_MiB,utilization,mean_5m,mean_15m,allocation", file=f)
        for p in sorted((O / "logs").glob("gpu-*.csv")):
            for row in p.read_text().splitlines():
                print(row, p.stem[4:], sep=",", file=f)
    cfg = js(S / "config.json")
    cfg["training"].update(
        budget_steps=1200,
        mask="P11c role B repair exact @193, active=0, no resample",
        padding="P11c control checkpoint slots, otherwise fixed rank and order",
    )
    write(CODE / "config.json", cfg)


if __name__ == "__main__":
    main()
