"""Isolated NRE and Edge residents with one evolving policy per simulator."""

from jobs import *
import signal, subprocess as sp, tempfile, traceback
from concurrent.futures import ThreadPoolExecutor

code = Path(__file__).parent
ts = cases()
stage = sys.argv[1]
tasks = []
if stage in ("p10", "p11"):
    tasks = [
        dict(r, initial_head=r["head"], swap_before_query="")
        for r in rows(stage + "_episodes")
        if not r["reuse_job"]
    ]
elif stage == "propose":
    tasks = [
        dict(
            job="propose_" + r["source"],
            stage="P8",
            head=r["proposer"],
            case=r["case"],
            mode="propose",
            source=r["source"],
        )
        for r in rows("p8_proposals")[::4]
    ]
elif stage == "camera":
    tasks = js(O / "camera.json")


def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(12)
        except sp.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def episode(j, env, port, work):
    d = O / "native" / j["job"]
    with claim(d):
        if (d / "result.json").exists():
            return
        out = d / str(time.time_ns())
        out.mkdir()
        write(work / "current.json", dict(j, out=str(out)))
        write(
            out / "dispatch.json",
            dict(
                job=j["job"],
                worker=socket.gethostname(),
                lane=port,
                time=time.time(),
                block=j.get("block"),
                position=j.get("position"),
            ),
        )
        mark(d, j, j["mode"], "running", 0, 1)
        with (out / "wrapper.log").open("w") as log:
            proc = sp.Popen(
                ["bash", str(code / "episode.sh"), str(port), ts[j["case"]]],
                env=dict(env, A_DEST=str(out), TASK_KIND=stage),
                stdout=log,
                stderr=sp.STDOUT,
                start_new_session=True,
            )
            try:
                while proc.poll() is None:
                    guard(d)
                    time.sleep(3)
            finally:
                stop(proc)
        logpath = out / "eval.log"
        logs = logpath.read_text(errors="replace") if logpath.exists() else ""
        fallback = int(any(x in logs for x in ["NAVSAFE_MODEL_FALLBACK", "ROUTE_FALLBACK"]))
        if stage in ("propose", "camera"):
            if proc.returncode != 0 or fallback:
                raise RuntimeError("capture failed " + j["job"])
            write(d / "result.json", dict(j, status="done"))
            mark(d, j, j["mode"], "done", 1, 1)
            return
        events = out / "events.jsonl"
        cut = (
            next(
                (
                    z["frame"]
                    for z in map(json.loads, events.read_text().splitlines())
                    if z["event"] == "swap"
                ),
                None,
            )
            if events.exists()
            else None
        )
        result = dict(j, actual_swap=cut, fallback=fallback, rc=proc.returncode)
        metrics = out / "results/navsafe_metrics.json"
        if metrics.exists():
            m = js(metrics)
            state = m["status"]
            if state == "scored":
                t, v = m["termination"], m["metrics"]
                result.update(
                    success=int(v["success"]),
                    goal=int(t["reason"] == "goal_reached"),
                    termination=t["reason"],
                    contacts=t["collision_count"],
                    attributed=t["policy_attributed"],
                    terminal_frame=t["frame"],
                    comfort=v["comfort"],
                    DS=v["driving_score"],
                    route=m["driving_score_breakdown"]["route_completion_pct"],
                )
                state = "fallback" if fallback else "done"
                if j["mode"] == "root148" and cut is None:
                    state = "prefix_ended" if t["frame"] <= 148 else "unavailable"
        else:
            state = "error"
        result["status"] = state
        write(d / "result.json", result)
        mark(d, j, j["mode"], state, result.get("terminal_frame", 0), 1)
        print(port, j["job"], state, flush=True)
        if state == "error":
            raise RuntimeError(j["job"])


def lane(n):
    gpu = ids[n % len(ids)]
    port = base + n
    if stage == "p10":
        groups = sorted({(j["train_seed"], j["case"], j["rep"]) for j in selected})
        key = groups[n]
        queue = sorted(
            [j for j in selected if (j["train_seed"], j["case"], j["rep"]) == key],
            key=lambda j: (int(j["rep"]), int(j["position"])),
        )
    else:
        queue = selected[n::count]
    work = O / "services" / str(port)
    work.mkdir(parents=True, exist_ok=True)
    procs = []
    time.sleep(0.75 * (n % len(ids)) + 12 * (n // len(ids)))
    guard(work)
    with tempfile.TemporaryDirectory(prefix="p789_") as tmp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            NAVSAFE_NRE_HOME_SUFFIX="p789_" + str(port),
            NAVSAFE_NRE_MIN_FREE_MIB="19000",
            EDGE_SOCKET=tmp + "/edge",
            NAVSAFE_EVAL_SEED="0",
            A_PLUGIN=str(P.parent / "plugin"),
            PROPOSER=str(int(stage == "propose")),
            CURRENT=str(work / "current.json"),
        )

        def start(cmd, name):
            with (work / name).open("ab") as log:
                procs.append(
                    sp.Popen(
                        cmd,
                        env=env,
                        cwd=P.parent,
                        stdout=log,
                        stderr=sp.STDOUT,
                        start_new_session=True,
                    )
                )

        try:
            with socket.socket() as s:
                s.bind(("127.0.0.1", port))
            render = "renderer9.sh" if "35e0" in socket.gethostname() else "renderer.sh"
            start(["bash", render, "serve", gpu, str(port)], "renderer.log")
            start([sys.executable, "-u", str(code / "predict456.py"), env["WE_MODEL"]], "model.log")
            end = time.time() + 600
            while True:
                guard(work)
                if all((O / "native" / j["job"] / "result.json").exists() for j in queue):
                    return
                if time.time() > end or any(p.poll() != None for p in procs):
                    raise RuntimeError("service startup")
                if Path(env["EDGE_SOCKET"]).exists() and "Serving on 127.0.0.1:" in (
                    work / "renderer.log"
                ).read_text(errors="ignore"):
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            break
                    except OSError:
                        pass
                time.sleep(2)
            for j in queue:
                guard(work)
                if not (O / "native" / j["job"] / "result.json").exists():
                    while source(j["head"]) == "new" and not complete(O / "train" / j["head"]):
                        guard(work)
                        time.sleep(3)
                    print(port, "start", j["job"], flush=True)
                    episode(j, env, port, work)
        except Exception:
            print(port, "error", flush=True)
            traceback.print_exc()
            raise
        finally:
            for p in procs:
                stop(p)


if __name__ == "__main__":
    authorize()
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    base, count = map(int, sys.argv[2:4])
    selected = [tasks[int(i) - 1] for i in sys.argv[4:]]
    with ThreadPoolExecutor(count) as pool:
        list(pool.map(lane, range(count)))
