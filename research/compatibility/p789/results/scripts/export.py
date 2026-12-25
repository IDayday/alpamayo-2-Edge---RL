"""Export allowlisted run records by anonymous ID. Keep the server environment private."""

from jobs import *
import shutil, gzip
from contextlib import ExitStack

dest = CODE.parent


def archive(stage, name):
    return gzip.open(dest / stage / (name + ".jsonl.gz"), "wt", compresslevel=5)


def emit(file, data):
    print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=file)


def metrics(file, d, j):
    if not d.exists():
        return
    m = js(d)
    emit(
        file,
        dict(
            job=j,
            event="termination",
            status=m["status"],
            frames=m.get("frames"),
            metrics=m.get("metrics"),
            breakdown=m.get("driving_score_breakdown"),
            termination={k: v for k, v in m.get("termination", {}).items() if k != "detail"},
        ),
    )


def traces(stage):
    result = []
    controls = {}
    p7 = stage == "P7"
    with ExitStack() as stack:
        fp = {
            k: stack.enter_context(archive(stage, k if p7 else "candidate_" + k))
            for k in ("handoff", "ticks", "events", "plans")
        }
        for job in rows("p7_jobs" if p7 else "p8_proposals"):
            j = job["job" if p7 else "branch"]
            d = O / stage / j
            r = js(d / "result.json")
            result.append(r)
            if p7:
                controls[r["source"]] = dict(
                    source=r["source"],
                    head=r["head"],
                    case=r["case"],
                    full=r["source"],
                    origin="p456/results/"
                    + js(OLD456 / "native" / r["source"] / "result.json")["stage"]
                    + "/episodes.csv",
                )
            e = js(d / "events.json")
            emit(fp["events"], dict(job=j, **e))
            emit(
                fp["handoff"],
                dict(
                    **js(d / "handoff.json"),
                    actor=r["actor"],
                    cut=int(r["cut"]),
                    actual_cut=r["actual_cut"],
                    source=r["source"],
                    prefix_mode=r["prefix_mode"],
                    schedule=e["schedule"],
                ),
            )
            for z in js(d / "ticks.json"):
                emit(fp["ticks"], dict(job=j, **z))
            metrics(fp["events"], d / "metrics.json", j)
            if p7:
                for p in js(next(d.glob("*/plan_records.json")))["predictions"]:
                    emit(
                        fp["plans"],
                        dict(
                            job=j,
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
            else:
                for f, p in js(d / "rawplan.json").items():
                    emit(fp["plans"], dict(job=j, frame=int(f), **p))
    if p7:
        savecsv(dest / stage / "episodes.csv", result)
        savecsv(dest / stage / "controls.csv", controls.values())
    else:
        with archive(stage, "decisions") as log:
            for b, branch in js(O / "overlay.json").items():
                for r in branch["before"] + branch["decisions"]:
                    ctx = r["ctx"]
                    emit(
                        log,
                        dict(
                            owner=b,
                            name=f"{b}@{r['f']}",
                            frame=r["f"],
                            role=r["role"],
                            prob=r["prob"],
                            ctx=ctx,
                            valid=ctx[31:36],
                            target=ctx[21:31],
                            target_speed=ctx[36:],
                            n=r["n"],
                            base=r["base"],
                            response_target=r["target"],
                            alpha_over_mass=r["alpha"],
                            reliability=r["reliability"],
                        ),
                    )


def observations(stage):
    prefix = stage.lower()
    heads = rows(prefix + "_heads")
    refs = []
    reuse = []
    old = read(S.parent / "plan/dense.csv")
    for j in old:
        names = {r["head"] for r in heads if r["source"] != "new"}
        if j["head"] == "root" or j["head"] in names:
            reuse.append(
                dict(
                    kind="dense",
                    head=j["head"],
                    step=j["step"],
                    branches=j["branches"],
                    origin="p456/results/" + j["stage"] + "/dense.jsonl.gz",
                )
            )
    if stage == "P8":
        reuse.append(
            dict(kind="fm4", head="root", step=0, branches="keep", origin="P9/fm4.jsonl.gz")
        )
    for j in heads:
        if j["source"] == "new":
            continue
        origin = "results/P3/" if j["source"] == "P3" else "p456/results/P5/"
        reuse.append(
            dict(
                kind="training",
                head=j["head"],
                step=100,
                branches=" ".join(j[r.lower()] for r in j["role"]),
                origin=origin,
            )
        )
    savecsv(dest / stage / "reuse.csv", reuse)
    with (
        archive(stage, "steps") as steps,
        gzip.open(dest / stage / "slots.csv.gz", "wt", newline="") as sf,
    ):
        w = None
        for j in heads:
            h = j["head"]
            new = j["source"] == "new"
            for k in [50, 100] if j["source"] != "P3" else [100]:
                refs.append(
                    dict(
                        head=h,
                        step=k,
                        source=j["source"],
                        reused=int(not new),
                        padding="stage/seed/rank" if new else j["source"] + "/" + h,
                    )
                )
            if not new:
                continue
            d = O / "train" / h
            for s in read(d / "slots.csv"):
                if w is None:
                    w = csv.DictWriter(sf, fieldnames=s, lineterminator="\n")
                    w.writeheader()
                w.writerow(s)
            for z in js(d / "log.json"):
                emit(steps, z)
    savecsv(dest / stage / "checkpoints.csv", refs)
    with archive(stage, "dense") as fp:
        for i, j in enumerate(rows(prefix + "_dense")):
            for phase in j["phases"].split():
                for z in lines(O / "dense" / prefix / str(i) / (phase + ".jsonl")):
                    emit(fp, z)
    with archive(stage, "fm4") as fp:
        for r in rows("keep"):
            for z in js(O / "fm4" / prefix / r["row"] / "samples.json"):
                emit(fp, z)


def closed(stage):
    results = []
    with ExitStack() as stack:
        fp = {k: stack.enter_context(archive(stage, k)) for k in ("ticks", "queries", "events")}
        todo = rows(stage.lower() + "_episodes")
        if stage == "P8":
            todo += [
                dict(job="propose_" + r["source"], reuse_job="", mode="propose")
                for r in rows("p8_proposals")[::4]
            ]
        for j in todo:
            job = j["job"]
            orig = j["reuse_job"]
            d = (OLD456 if orig else O) / "native" / (orig or job)
            r = js(d / "result.json")
            if orig:
                r["comfort"] = js(oldpath(orig) / "results/navsafe_metrics.json")["metrics"].get(
                    "comfort"
                )
                reuse_status(stage, job, j["head"], "full", r["stage"] + "/" + orig)
                r = dict(r, origin=r["stage"], **j)
            if j["mode"] == "full":
                results.append(r)
            for attempt, out in enumerate(sorted(x for x in d.iterdir() if x.is_dir()), 1):
                for k, log in fp.items():
                    path = out / (k + ".jsonl")
                    if path.exists():
                        for z in lines(path):
                            emit(log, dict(job=job, attempt=attempt, **z))
                metrics(fp["events"], out / "results/navsafe_metrics.json", job)
    savecsv(dest / stage / "episodes.csv", results)


def reuse_status(stage, job, head, mode, origin):
    status.append(
        dict(
            stage=stage,
            job=job,
            head=head,
            source=origin,
            state="reused",
            mode=mode,
            reused=1,
            steps=0,
            devices=0,
        )
    )


def setup():
    shutil.copytree(O / "plan", dest / "plan", dirs_exist_ok=True)
    cfg = js(S / "config.json")
    for k in ["P5_old_inactive_A", "P5_new_A"]:
        cfg["training"].pop(k, None)
    cfg["training"].update(inactive_A=dict(P8="c242-7", P9="c205-0"), budget=3200)
    cfg["fm4"] = dict(seeds=list(range(62001, 62005)), steps=10, inputs="plan/keep.csv")
    cfg["selector"] = dict(rank=192, tol=1e-8, maxiter=300, retention=1.2, tail_weight=0.05)
    cfg["handoff"] = dict(S="DriveRL3800", R="right PDM", P="PDM", K=8)
    write(CODE / "config.json", cfg)
    commands = []
    seen = set()
    for line in (O / "commands").read_text().splitlines():
        host, tag, devices, mode, *args = line.split()
        if mode == "meter":
            continue
        old = O / "interrupted" / (tag + ".rc")
        interrupted = old.exists() and tag not in seen
        record = old if interrupted else O / "logs" / (tag + ".rc")
        commands.append(
            dict(
                worker=host,
                tag=tag,
                attempt=2 if tag in seen else 1,
                devices=devices,
                mode=mode,
                args=" ".join(args) if mode != "prefetch" else "renderer_pids",
                rc=int(record.read_text()),
            )
        )
        seen.add(tag)
    savecsv(CODE / "commands.csv", commands)
    with gzip.open(dest / "gpu.csv.gz", "wt") as f:
        print("time,device,memory_MiB,utilization,mean_5m,mean_15m,allocation", file=f)
        for p in sorted((O / "logs").glob("gpu-*.csv")):
            for row in p.read_text().splitlines():
                print(row, p.stem[4:], sep=",", file=f)
    for stage in ["P7", "P8", "P9"]:
        (dest / stage).mkdir(exist_ok=True)
        for p in (O / stage).glob("*.csv"):
            shutil.copyfile(p, dest / stage / p.name)


def states():
    for group in (
        "P7",
        "P8",
        "train",
        "features",
        "native",
        "dense/p8",
        "dense/p9",
        "fm4/p8",
        "fm4/p9",
    ):
        for p in sorted((O / group).glob("*/status.json")):
            r = js(p)
            status.append(dict(r, reused=0, steps=r["progress"] if group == "train" else 0))
    for stage in ("P8", "P9"):
        for j in rows(stage.lower() + "_heads"):
            if j["source"] != "new":
                reuse_status(stage, j["head"], j["head"], "train", j["source"])
    for j in read(CODE / "commands.csv"):
        if j["rc"] != "0" and j["tag"].startswith("p7_"):
            status.append(
                dict(
                    stage="P7",
                    job=j["tag"],
                    state="error",
                    error="frame 0 adapter ego_state keyword mismatch",
                    reused=0,
                    steps=0,
                    devices=0,
                )
            )
        elif j["rc"] != "0" and j["tag"] == "p9_23400":
            for d in (O / "interrupted").glob("p9_*"):
                info = js(d / "status.json")
                status.append(
                    dict(
                        info,
                        state="interrupted",
                        error="NRE shared I/O stalled before first policy query",
                        steps=0,
                        reused=0,
                    )
                )
        elif j["rc"] != "0" and j["mode"] == "prefetch":
            status.append(
                dict(
                    stage="P9",
                    job=j["tag"],
                    mode=j["mode"],
                    state="error",
                    error="CPU device placeholder rejected before startup",
                    devices=0,
                    steps=0,
                    reused=0,
                )
            )
        elif j["rc"] != "0":
            status.append(
                dict(
                    stage="P8",
                    job=j["tag"],
                    mode=j["mode"],
                    state="interrupted",
                    error="CUDA out of memory",
                    reused=0,
                    devices=len(j["devices"].split(",")),
                )
            )
    for d in (O / "interrupted").glob("p8_*"):
        z = js(d / "status.json")
        status.append(
            dict(
                z,
                state="interrupted",
                error="CUDA out of memory before checkpoint 50",
                steps=z["progress"],
                reused=0,
            )
        )
        with archive("P8", "interrupted_steps") as log:
            for r in js(d / "log.json"):
                emit(log, r)
        with gzip.open(dest / "P8/interrupted_slots.csv.gz", "wb") as f:
            f.write((d / "slots.csv").read_bytes())
    for tag, stage, kind in [("selector", "P8", "choices"), ("rules9", "P9", "rules")]:
        status.append(
            dict(
                stage=stage,
                job=tag,
                state="done",
                mode=kind,
                reused=0,
                steps=0,
                devices=0,
                start=(O / "logs" / (tag + ".pid")).stat().st_mtime,
                end=(O / "logs" / (tag + ".rc")).stat().st_mtime,
            )
        )
    savecsv(dest / "status.csv", status)


if __name__ == "__main__":
    status = []
    setup()
    traces("P7")
    traces("P8")
    for stage in ["P8", "P9"]:
        observations(stage)
        closed(stage)
    states()
