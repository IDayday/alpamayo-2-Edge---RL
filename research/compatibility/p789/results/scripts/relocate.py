"""Recover an NRE stall before the first policy call. Leave started trajectories alone."""

from jobs import *
import signal


def release():
    authorize()
    for i in range(23400, 23404):
        task = js(O / "services" / str(i) / "current.json")
        out = Path(task["out"])
        if any((out / f).exists() for f in ["queries.jsonl", "events.jsonl", "ticks.jsonl"]):
            continue
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                env = (proc / "environ").read_bytes().split(b"\0")
                if ("A_DEST=" + str(out)).encode() not in env:
                    continue
                if b"navsafe.cli.eval_entry" not in (proc / "cmdline").read_bytes():
                    continue
                if any(
                    (out / f).exists() for f in ["queries.jsonl", "events.jsonl", "ticks.jsonl"]
                ):
                    continue
                os.kill(int(proc.name), signal.SIGTERM)
                print("release", i, flush=True)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue


def queue():
    todo = [j for j in rows("p9_episodes") if not j["reuse_job"]]
    for i in range(23400, 23404):
        task = js(O / "services" / str(i) / "current.json")
        d = Path(task["out"]).parent
        if not (d / "result.json").exists() or js(d / "result.json")["status"] != "error":
            continue
        with claim(d):
            dest = O / "interrupted" / task["job"]
            dest.mkdir(exist_ok=True)
            for f in ["result.json", "status.json"]:
                (d / f).rename(dest / f)
            print(next(k for k, r in enumerate(todo, 1) if r["job"] == task["job"]))


if __name__ == "__main__":
    (release if sys.argv[1] == "release" else queue)()
