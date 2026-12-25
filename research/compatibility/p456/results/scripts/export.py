"""Write public records from the run journals. Keep policy files and simulator inputs private."""

from jobs import *
from pathlib import Path
import gzip
import shutil
from contextlib import ExitStack

dest = Path(__file__).resolve().parents[1]


def emit(f, z):
    print(json.dumps(z, separators=(",", ":"), ensure_ascii=False), file=f)


def table(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def streams(path):
    if path.exists():
        with path.open() as f:
            for row in f:
                yield json.loads(row)


def archive(stage, name):
    return gzip.open(dest / stage / (name + ".jsonl.gz"), "wt", compresslevel=5)


def setup():
    shutil.copytree(O / "plan", dest / "plan", dirs_exist_ok=True)
    for stage in ["P4", "P5", "P6"]:
        (dest / stage).mkdir(exist_ok=True)
    refs = []
    for i, j in enumerate(rows("dense")):
        head = j["head"]
        refs.append(
            dict(
                id=i,
                stage=j["stage"],
                head=head,
                step=j["step"],
                source=source(head),
                checkpoint="RC102/u10000"
                if head == "root"
                else head + "/head.pt"
                if source(head) == "P3"
                else head + "/" + j["step"] + ".pt",
            )
        )
    table(dest / "plan" / "heads.csv", refs)
    for stage in ["P5", "P6"]:
        table(
            dest / stage / "checkpoints.csv",
            [r for r in refs if r["stage"] == stage and r["source"] == "new"],
        )
        with (
            archive(stage, "steps") as steps,
            gzip.open(dest / stage / "slots.csv.gz", "wt", newline="") as sf,
        ):
            writer = None
            for job in rows("train"):
                if job["stage"] != stage:
                    continue
                d = O / "train" / job["head"]
                for s in read(d / "slots.csv"):
                    if writer is None:
                        writer = csv.DictWriter(sf, fieldnames=s, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(s)
                for z in js(d / "log.json"):
                    emit(steps, z)
    cfg = js(Y / "training/local/design.json")
    settings = {
        k: cfg[k]
        for k in ["lr", "mode", "steps", "warm", "cool", "depth", "preserve", "ns", "world"]
    }
    settings.update(
        updates=100,
        cap=0,
        clip_norm=1,
        master="float32",
        optimizer="AdamW",
        weight_decay=0,
        slot_columns=["loss", "C", "D", "V", "I", "P", "active"],
        slot_index="4*rank+slot",
        denom=8,
        hidden_layers=[23, 24, 25, 26, 27],
        train_norm=True,
        train_action_out_proj=True,
        padding="per rank and seed across all arms including the probe panel, masked by n",
        P5_old_inactive_A="c242-7",
        P5_new_A="c140-0",
    )
    config = dict(
        training=settings,
        dense=dict(batch=4, noise_count=1, phases=list(range(10)), positions=4),
        native=dict(
            first_control=8,
            warmup=[0, 5],
            sim_dt=0.1,
            replan_rate=5,
            eval_seed=0,
            noise_seed="frame",
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=1,
            max_generation_length=256,
            inference_step=10,
            traffic="semi_reactive",
            controller="lqr",
            renderer="default",
            harmonizer=True,
            route_limit_s=120,
            eval_frames=1200,
            root148="replay from zero and swap before prediction",
        ),
    )
    write(dest / "scripts" / "config.json", config)


def dense(stage):
    with archive(stage, "dense") as log:
        for i, j in enumerate(rows("dense")):
            if j["stage"] != stage:
                continue
            for phase in j["phases"].split():
                for z in streams(O / "dense" / str(i) / (phase + ".jsonl")):
                    emit(log, z)


def closed(stage):
    results = []
    with ExitStack() as stack:
        out = {k: stack.enter_context(archive(stage, k)) for k in ("events", "queries", "ticks")}
        for j in rows("episodes"):
            if j["stage"] != stage:
                continue
            job = j["job"]
            d = O / "native" / job
            result = js(d / "result.json")
            results.append(result)
            for attempt in sorted(x for x in d.iterdir() if x.is_dir()):
                for k, fp in out.items():
                    for row in streams(attempt / (k + ".jsonl")):
                        emit(fp, dict(job=job, **row))
                mpath = attempt / "results/navsafe_metrics.json"
                if mpath.exists():
                    m = js(mpath)
                    emit(
                        out["events"],
                        dict(
                            job=job,
                            event="termination",
                            frame=m["termination"]["frame"],
                            frames=m["frames"],
                            status=m["status"],
                            metrics=m["metrics"],
                            termination={
                                k: v for k, v in m["termination"].items() if k != "detail"
                            },
                            breakdown=m["driving_score_breakdown"],
                        ),
                    )
    table(dest / stage / "episodes.csv", results)


def status():
    records = [
        js(p) for k in ("train", "dense", "native") for p in sorted((O / k).glob("*/status.json"))
    ]
    table(dest / "status.csv", records)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "setup":
            setup()
        elif op == "status":
            status()
        elif op.startswith("dense"):
            dense(op[-2:])
        elif op.startswith("closed"):
            closed(op[-2:])
