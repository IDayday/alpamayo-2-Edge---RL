"""Isolated NRE and Edge residents with one evolving policy per simulator."""

from jobs import *
import signal, subprocess as sp, tempfile, traceback
from concurrent.futures import ThreadPoolExecutor

code = Path(__file__).parent
ts = cases()
stage = sys.argv[1]
tasks = rows("episodes")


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
    aliased=alias(spec(j['head'])['run'])
    effective=None
    if aliased and j['mode']=='full':
        physical=resolve_run(spec(j['head'])['run'])
        candidates=[z for z in tasks if z['stage']==j['stage'] and z['case']==j['case'] and z['rep']==j['rep'] and z['train_seed']==j['train_seed'] and z['action_offset']==j['action_offset'] and resolve_run(spec(z['head'])['run'])==physical]
        real=[z for z in candidates if not alias(spec(z['head'])['run'])]
        donor=min(real or candidates,key=lambda z:int(z['queue_index']))
        effective=next(h['head'] for h in rows('heads') if h['run']==physical and int(h['step'])==int(j['step']))
        if donor['job']!=j['job']:
            with claim(d):
                write(d/'result.json',dict(j,status='referenced',source_job=donor['job'],source_head=effective,source_run=physical,capture_id=aliased['capture_id'],gate=aliased['gate'],reason=aliased['reason']))
                mark(d,j,j['mode'],'referenced',1,0)
            return
    if blocked(j['head']):
        with claim(d):
            reason=js(O/'train'/resolve_run(spec(j['head'])['run'])/'blocked.json')['reason']
            write(d/'result.json',dict(j,status='blocked',reason=reason))
            mark(d,j,j['mode'],'blocked',0,0)
        return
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
                action_offset=j.get("action_offset"),head=j["head"],effective_head=effective or j["head"],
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
        if effective is not None:result.update(effective_head=effective,source_run=resolve_run(spec(j['head'])['run']),reason=aliased['reason'],physical_fallback=True,capture_id=aliased['capture_id'],gate=aliased['gate'])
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
                if j["mode"] == "swap" and cut is None:
                    state = (
                        "prefix_ended"
                        if t["frame"] <= int(j["swap_before_query"])
                        else "unavailable"
                    )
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
    queue = selected
    work = O / "services" / str(port)
    work.mkdir(parents=True, exist_ok=True)
    procs = []
    time.sleep(0.75 * (n % len(ids)) + 12 * (n // len(ids)))
    guard(work)
    with tempfile.TemporaryDirectory(prefix="p789_") as tmp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            NAVSAFE_NRE_HOME_SUFFIX="p2324_" + str(port),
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
            while not all((O / "native" / j["job"] / "result.json").exists() for j in queue):
                progress = False
                for block in dict.fromkeys(j["block"] for j in queue):
                    jj = sorted(
                        [j for j in queue if j["block"] == block], key=lambda j: int(j["position"])
                    )
                    if all((O / "native" / j["job"] / "result.json").exists() for j in jj):
                        continue
                    if any(
                        (not ready(j["head"]) or not ready(j["initial_head"]))
                        for j in jj
                    ):
                        continue
                    lease = O / "blocks" / block
                    lease.mkdir(parents=True, exist_ok=True)
                    with (lease / "lease").open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        owner = dict(worker=socket.gethostname(), lane=port, device=gpu)
                        if (lease / "owner.json").exists() and js(lease / "owner.json") != owner:
                            continue
                        write(lease / "owner.json", owner)
                        for j in jj:
                            guard(work)
                            if not (O / "native" / j["job"] / "result.json").exists():
                                print(port, "start", j["job"], flush=True)
                                episode(j, env, port, work)
                                progress = True
                if not progress:
                    unfinished = [
                        b
                        for b in dict.fromkeys(j["block"] for j in queue)
                        if any(
                            not (O / "native" / j["job"] / "result.json").exists()
                            for j in queue
                            if j["block"] == b
                        )
                    ]
                    claimable = False
                    for b in unfinished:
                        path = O / "blocks" / b / "owner.json"
                        if not path.exists() or js(path) == dict(
                            worker=socket.gethostname(), lane=port, device=gpu
                        ):
                            claimable = True
                    if not claimable:
                        break
                    time.sleep(2)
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
    os.environ["BLOCK_ROUTE"] = str(base)
    selected = [tasks[int(i) - 1] for i in sys.argv[4:]]
    with ThreadPoolExecutor(count) as pool:
        list(pool.map(lane, range(count)))
