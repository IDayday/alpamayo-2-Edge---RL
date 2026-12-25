"""Publish anonymous raw observations and the fixed physical task relations."""

from jobs import *
import gzip, shutil, re
from contextlib import ExitStack

dest = CODE.parent
status = []


def arc(stage, name):
    return gzip.open(dest / stage / (name + ".jsonl.gz"), "wt", compresslevel=5)


def emit(f, z):
    print(json.dumps(z, separators=(",", ":"), allow_nan=False), file=f)


def native(stage):
    result = []
    dispatch = []
    swaps = []
    with ExitStack() as stack:
        fp = {k: stack.enter_context(arc(stage, k)) for k in ("queries", "ticks", "events")}
        for j in rows("episodes"):
            if j["stage"] != stage:
                continue
            d = O / "native" / j["job"]
            r = js(d / "result.json")
            if (
                j["mode"] == "swap"
                and r["actual_swap"] is None
                and r.get("terminal_frame", 1201) <= int(j["swap_before_query"])
            ):
                r = dict(r, status="prefix_ended")
            result.append(r)
            st = js(d / "status.json")
            status.append(
                dict(
                    st,
                    case=j["case"],
                    seed=j["train_seed"],
                    rep=j["rep"],
                    block=j["block"],
                    position=j["position"],
                    state=r["status"],
                )
            )
            for attempt, out in enumerate(sorted(p for p in d.iterdir() if p.is_dir()), 1):
                if (out / "dispatch.json").exists():
                    row = js(out / "dispatch.json")
                    row["worker"] = next(
                        (
                            x
                            for x in ("35e0", "worker-6", "worker-7", "worker-1")
                            if x in row["worker"]
                        ),
                        "authorized",
                    )
                    dispatch.append(dict(row, attempt=attempt))
                before = None
                for key, file in fp.items():
                    path = out / (key + ".jsonl")
                    if path.exists():
                        for z in lines(path):
                            emit(file, dict(job=j["job"], attempt=attempt, **z))
                            if (
                                key == "ticks"
                                and j["mode"] == "swap"
                                and z["frame"] == int(j["swap_before_query"])
                            ):
                                before = z
                path = out / "results/navsafe_metrics.json"
                if path.exists():
                    m = js(path)
                    emit(
                        fp["events"],
                        dict(
                            job=j["job"],
                            attempt=attempt,
                            event="termination",
                            status=m["status"],
                            frames=m.get("frames"),
                            metrics=m.get("metrics"),
                            breakdown=m.get("driving_score_breakdown"),
                            termination={
                                k: v for k, v in m.get("termination", {}).items() if k != "detail"
                            },
                        ),
                    )
                if j["mode"] == "swap":
                    swaps.append(
                        dict(
                            job=j["job"],
                            attempt=attempt,
                            initial_head=j["initial_head"],
                            head=j["head"],
                            requested_cut=int(j["swap_before_query"]),
                            actual_cut=r["actual_swap"],
                            status=r["status"],
                            tick=before,
                        )
                    )
    savecsv(dest / stage / "episodes.csv", result)
    savecsv(dest / stage / "dispatch.csv", dispatch)
    if stage == "P13c":
        with arc(stage, "handoff") as f:
            for row in swaps:
                emit(f, row)


def pad(job, rank):
    c = job["control_head"]
    if source(c) == "P5":
        return int(
            next(
                r
                for r in read(Path(os.environ["OLD456"]) / "train" / c / "slots.csv")
                if int(r["rank"]) == rank
            )["pad_length"]
        )
    return int(
        next(
            r
            for r in read(S.parent / "plan/reused_padding.csv")
            if r["head"] == c and int(r["rank"]) == rank
        )["pad_length"]
    )


def observations(stage):
    refs = []
    with (
        arc(stage, "steps") as log,
        gzip.open(dest / stage / "slots.csv.gz", "wt", newline="") as f,
    ):
        writer = None
        for j in rows("train"):
            if j["stage"] != stage:
                continue
            d = O / "train" / j["head"]
            for row in read(d / "slots.csv"):
                if stage == "P13b":
                    row["recorded_pad_length"] = row["pad_length"]
                    row["pad_length"] = str(pad(j, int(row["rank"])))
                    row["padding_source"] = j["control_head"]
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            for z in js(d / "log.json"):
                emit(log, z)
            for k in (50, 100):
                refs.append(
                    dict(
                        head=j["head"],
                        step=k,
                        source="new",
                        init="root",
                        control_head=j.get("control_head", ""),
                        group=j.get("group", ""),
                    )
                )
            status.append(dict(js(d / "status.json"), seed=j["seed"], group=j.get("group", "")))
    if refs:
        savecsv(dest / stage / "checkpoints.csv", refs)
    with arc(stage, "dense") as f:
        for i, j in enumerate(rows("dense")):
            if j["stage"] != stage:
                continue
            d = O / "dense/rows" / str(i)
            status.append(dict(js(d / "status.json"), task=i, branches=j["branches"]))
            for k in range(10):
                for row in lines(d / f"{k}.jsonl"):
                    emit(f, dict(task=i, **row))
    names = {j["head"] for j in rows("fm4") if j["stage"] == stage}
    with arc(stage, "fm4") as f:
        for r in rows("keep"):
            d = O / "fm4/all" / r["row"]
            for row in js(d / "samples.json"):
                if row["head"] in names:
                    emit(f, dict(row, stage=stage, source=source(row["head"])))


def monitor_cleanup():
    import subprocess, shlex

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
            result = subprocess.run(
                ["ssh", "-n", "-o", "BatchMode=yes", host, cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
            records.append(dict(worker=host, rc=result.returncode))
        except subprocess.TimeoutExpired:
            records.append(dict(worker=host, status="timeout"))
    write(O / "monitor_cleanup.json", records)


def main():
    monitor_cleanup()
    shutil.copytree(O / "plan", dest / "plan", dirs_exist_ok=True)
    for stage in ("P13a", "P13b", "P13c", "P14a", "P14b"):
        (dest / stage).mkdir(exist_ok=True)
        native(stage)
        observations(stage)
    write(dest / "plan/interpolation.json", js(O / "interpolate/record.json"))
    status.append(
        dict(
            js(O / "interpolate/record.json"),
            stage="P13a",
            job="interpolation",
            mode="interpolate",
            devices=0,
            progress=1,
        )
    )
    for r in rows("keep"):
        status.append(js(O / "fm4/all" / r["row"] / "status.json"))
    refs = [dict(kind="fm4", head="root", origin="p789/results/P9/fm4.jsonl.gz")]
    for row in rows("heads"):
        h = row["head"]
        src = row["source"]
        if src in ("P5", "P8", "P11", "P3"):
            refs.append(dict(kind="checkpoint", head=h, source=src, step=100))
            refs.append(
                dict(
                    kind="previous_observations",
                    head=h,
                    origin="p456/results"
                    if src in ("P3", "P5")
                    else "p789/results/P8"
                    if src == "P8"
                    else "p10_12/results",
                )
            )
    controls = []
    for j in rows("episodes"):
        if j["stage"] != "P13c":
            continue
        for side in ("initial_head", "head"):
            c = next(
                r
                for r in rows("episodes")
                if r["stage"] == "P13b"
                and r["case"] == j["case"]
                and r["rep"] == j["rep"]
                and r["head"] == j[side]
            )
            controls.append(
                dict(swap_job=j["job"], side=side, head=j[side], rep=j["rep"], control_job=c["job"])
            )
    savecsv(dest / "plan/switch_controls.csv", controls)
    for j in rows("heads"):
        h = j["head"]
        src = j["source"]
        origin = None
        if src == "P11":
            origin = (
                "p10_12/results/" + ("P11a" if h.startswith("p11a_") else "P11c") + "/fm4.jsonl.gz"
            )
        elif src in ("P8", "P3") and not h.endswith("_B"):
            origin = "p789/results/P8/fm4.jsonl.gz"
        elif src == "P5":
            origin = (
                "p10_12/results/P10/fm4.jsonl.gz"
                if h.endswith("ABp")
                else "p789/results/P8/fm4.jsonl.gz"
            )
        if origin:
            refs.append(dict(kind="fm4", head=h, origin=origin))
    write(dest / "plan/monitor_cleanup.json", js(O / "monitor_cleanup.json"))
    savecsv(dest / "plan/reuse.csv", refs)
    for p in (O / "interrupted").glob("*.rc"):
        status.append(
            dict(
                stage="FM4",
                job=p.stem,
                head="joint",
                state="error",
                mode="initialization",
                source="multiple",
                progress=0,
                devices=1,
                error="unrecognized aggregate head identifier before sampling",
                start=p.with_suffix(".pid").stat().st_mtime,
                end=p.stat().st_mtime,
            )
        )
    for p in (O / "services").glob("*/drain.json"):
        info = js(p)
        status.append(
            dict(
                stage="dispatch",
                job=str(info["port"]),
                mode="transfer",
                state="drained",
                progress=0,
                source="worker-1 authorization",
                start=info["time"],
                end=info["time"],
                reason=info["reason"],
            )
        )
    savecsv(dest / "status.csv", status)
    commands = []
    seen = set()
    for line in (O / "commands").read_text().splitlines():
        worker, tag, devices, mode, *args = line.split()
        if mode == "meter":
            continue
        while not (O / "logs" / (tag + ".rc")).exists():
            time.sleep(2)
        previous = O / "interrupted" / (tag + ".rc")
        record = previous if previous.exists() and tag not in seen else O / "logs" / (tag + ".rc")
        commands.append(
            dict(
                attempt=2 if tag in seen else 1,
                worker=worker,
                tag=tag,
                devices=devices,
                mode=mode,
                args=" ".join(args),
                rc=int(record.read_text()),
            )
        )
        seen.add(tag)
    savecsv(CODE / "commands.csv", commands)
    with gzip.open(dest / "runtime_logs.jsonl.gz", "wt") as f:
        repl = {
            str(os.environ[k]): "$" + k
            for k in ("OLD1012", "OLD789", "OLD456", "OLD", "CODE", "O", "Y", "H15", "H", "R", "P")
        }
        actor_ids = {}
        for j in commands:
            text = (
                (O / "interrupted" / j["tag"])
                if j["attempt"] == 1 and (O / "interrupted" / j["tag"]).exists()
                else (O / "logs" / j["tag"])
            ).read_text(errors="replace")
            for a, b in sorted(repl.items(), key=lambda v: -len(v[0])):
                text = text.replace(a, b)
            for c, t in cases().items():
                text = text.replace(t, c)
            text = re.sub(r'/(?:mnt|root|tmp|home|app)/[^\s"\x27\]\)]+', "<runtime>", text)

            def anonymous_actor(match):
                token = match.group()
                if token.isdigit():
                    return token
                return actor_ids.setdefault(token, "actor" + str(len(actor_ids) + 1).zfill(5))

            text = re.sub(r"\b[0-9a-f]{16}\b", anonymous_actor, text)
            emit(f, dict(tag=j["tag"], rc=j["rc"], log=text))
    with gzip.open(dest / "gpu.csv.gz", "wt") as f:
        print("time,device,memory_MiB,utilization,mean_5m,mean_15m,allocation", file=f)
        for p in sorted((O / "logs").glob("gpu-*.csv")):
            for row in p.read_text().splitlines():
                print(row, p.stem[4:], sep=",", file=f)
    cfg = js(S / "config.json")
    cfg["training"].update(
        budget_steps=2600,
        padding="P13b inherited per control/rank, P14 shared group and seed",
        four_source_slots=500,
        four_exposure_per_case=125,
        P13b_pad_columns="recorded_pad_length preserves the initial journal, pad_length records the control rank used by the training forward",
        retention_slots=300,
    )
    cfg["native"].pop("root148", None)
    cfg["native"]["swap"] = (
        "episodes.swap_before_query, before prediction, preserve simulator and controller history"
    )
    cfg["dispatch"] = dict(
        order="whole blocks, position ascending",
        transfers="untouched future blocks only",
        worker1="authorized additional resource",
    )
    cfg["fm4"] = dict(seeds=list(range(62001, 62005)), steps=10, inputs="plan/keep.csv")
    cfg["interpolation"] = dict(
        alpha=0.85,
        parameters="expert layers 23-27, norm, action_out_proj",
        other="root",
        combine="FP32",
    )
    write(CODE / "config.json", cfg)


if __name__ == "__main__":
    with claim(O/"export"):
        main()
