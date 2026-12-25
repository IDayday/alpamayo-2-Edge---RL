"""One fresh native process per job. Lane services only retain model weights and renderer."""

from common15 import *
import fcntl, signal, uuid, tempfile, ast
from research.h2h3.design import digest
from concurrent.futures import ThreadPoolExecutor
from navsafe.tools.output_validation import validate_episode

A = O / "A"
jobs = csvs(O / "plan/a_jobs.csv")


def info(r):
    a = r["plan"]
    p = policy(a)
    cfg = js(origin(a) / "design.json")
    assert (
        p["sha256"] == r["head_sha256"]
        and p["source"] == M["sha256"]
        and p["seed"] == 0
        and p["updates"] == 3000
        and "extension" not in p
    )
    assert p["study"] == sha(origin(a) / "design.json") and r["assignment_digest"] == digest(
        reverse(cfg["assignment"])
    )
    return p


def readlines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def check(out, r, run, service):
    t = ts[r["case"]]
    p = info(r)
    g = out / "results"
    path = g / "scenarios" / t
    assert validate_episode(path)["passed"]
    assert ("EXPERT_OK " + p["sha256"] + " 3000 237 " + run) in (service / "model.log").read_text(
        errors="replace"
    )
    log = (g / "logs" / f"{t}.log").read_text(errors="replace")
    assert not any(
        x in log
        for x in ("ROUTE_FALLBACK", "NAVSAFE_MODEL_FALLBACK", "Traceback (most recent call last)")
    )
    m = js(path / "navsafe_metrics.json")
    z = js(path / "plan_records.json")
    assert m["scenario"]["token"] == t and m["status"] == "scored"
    assert (
        z["model"] == "Edge"
        and z["handoff_frame"] == 8
        and z["sim_dt"] == 0.1
        and z["replan_rate"] == 5
    )
    q = readlines(out / "queries.jsonl")
    f = [x["frame"] for x in q]
    tics = readlines(out / "ticks.jsonl")
    assert f == [0, 5] + list(range(8, f[-1] + 1, 5)) == [x["frame"] for x in z["predictions"]]
    assert f == [
        int(x.split()[1]) for x in log.splitlines() if x.startswith(("EDGE_FRAME ", "EDGE_QUERY "))
    ]
    assert all(
        x["rid"] == run
        and x["head"] == p["sha256"]
        and len(x["timestamps"]) == 22
        and x["text"]
        and x["noise"]
        for x in q
    )
    assert all(
        len(j["selected_ego"]) == 64 and j.get("selected_speeds_mps") is None
        for j in z["predictions"]
        if j["frame"] >= 8
    )
    assert [i["f"] for i in tics] == list(range(len(z["executed"]))) and tics[8]["control"]
    term = m["termination"]
    v = m["metrics"]
    return dict(
        **r,
        run_id=run,
        success=int(v["success"]),
        termination=term["reason"],
        contacts=term["collision_count"],
        ds=v["driving_score"],
        fallback=0,
        episode_sha=sha(path / "navsafe_metrics.json"),
        trajectory_sha=sha(path / "plan_records.json"),
    )


def kill(p):
    if p is None or p.poll() != None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(20)
    except sp.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def take():
    for r in jobs:
        job = r["job"]
        if (A / "done" / job).exists() or (A / "errors" / job).exists():
            continue
        try:
            lease = lockfile(A / "locks" / job)
        except BlockingIOError:
            continue
        if not (A / "done" / job).exists() and not (A / "errors" / job).exists():
            return r, lease
        lease.close()
    return None, None


def lane(n):
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    gpu = ids[n % len(ids)]
    port = int(sys.argv[1]) + n
    d = A / "services" / str(port)
    d.mkdir()

    def state(s, **kw):
        atomic(d / "state.json", dict(state=s, utc=time.time(), gpu=gpu, **kw))

    time.sleep(n % len(ids) * 0.65 + 16 * (n // len(ids)))
    guard(A)
    p = q = None
    with tempfile.TemporaryDirectory(prefix="edge15_") as tmp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            EDGE_POLICY_META=str(origin("G00") / "result.json"),
            NAVSAFE_NRE_HOME_SUFFIX="s15_" + str(port),
            NAVSAFE_EVAL_SEED="0",
            EDGE_SOCKET=tmp + "/infer",
            EDGE_CHECKPOINT=os.environ["WE_MODEL"],
            NAVSAFE_NRE_MIN_FREE_MIB="18000",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            A_PLUGIN=str(P.parent / "plugin"),
            A_CURRENT=str(d / "current.json"),
        )

        def start(args, log):
            with (d / log).open("ab") as f:
                return sp.Popen(
                    args, cwd=P.parent, env=env, stdout=f, stderr=sp.STDOUT, start_new_session=True
                )

        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
            state("startup")
            p = start(
                ["bash", os.environ.get("RENDER", "renderer9.sh"), "serve", gpu, str(port)],
                "renderer.log",
            )
            q = start(
                [sys.executable, "-u", str(O / "code/resident15.py"), env["EDGE_CHECKPOINT"]],
                "model.log",
            )
            limit = time.time() + 900
            while True:
                assert p.poll() == q.poll() == None and time.time() < limit
                if Path(env["EDGE_SOCKET"]).exists():
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            break
                    except OSError:
                        pass
                time.sleep(2)
            lines = [
                l.split("Available scenes:", 1)[1].strip().removesuffix(".")
                for l in (d / "renderer.log").read_text(errors="replace").splitlines()
                if "Available scenes:" in l
            ]
            assert lines and {ts[r["case"]] for r in jobs} <= set(ast.literal_eval(lines[-1]))
            while True:
                guard(A)
                if (A / "HOLD").exists():
                    break
                r, lease = take()
                if not r:
                    break
                with lease:
                    v = info(r)
                    run = uuid.uuid4().hex
                    job = r["job"]
                    t = ts[r["case"]]
                    out = A / "runs" / job / run
                    out.mkdir(parents=True)
                    (out / "tokens.txt").write_text(t + "\n")
                    req = dict(
                        meta=str(origin(r["plan"]) / "result.json"),
                        run_id=run,
                        out=str(out),
                        head=v["sha256"],
                    )
                    atomic(d / "current.json", req)
                    begin = time.time()
                    state("running", job=job, rid=run)
                    with (out / "log").open("ab") as f:
                        rc = sp.run(
                            ["bash", str(A / "episode.sh"), gpu, str(port), str(out)],
                            cwd=P.parent,
                            env=dict(env, A_DEST=str(out)),
                            stdout=f,
                            stderr=sp.STDOUT,
                        ).returncode
                    rec = dict(
                        run_id=run,
                        job=job,
                        started=begin,
                        end=time.time(),
                        rc=rc,
                        port=port,
                        gpu=gpu,
                        host=socket.gethostname(),
                    )
                    dump(out / "execution.json", rec)
                    try:
                        assert rc == 0, rc
                        result = check(out, r, run, d)
                    except Exception:
                        atomic(A / "errors" / job, rec)
                        if not list((A / "done").iterdir()):
                            (A / "HOLD").touch()
                        raise
                    atomic(A / "done" / job, result)
                    print("verified", job, round(time.time() - begin), flush=True)
            state("done")
        except Exception as e:
            state("error", reason=repr(e))
            raise
        finally:
            kill(q)
            kill(p)


def main():
    guard(A)
    assert sha(O / "lock.json") == (O / "LOCK").read_text().strip()
    assert sha(O / "plan/a_jobs.csv") == js(O / "lock.json")["inputs"]["plan/a_jobs.csv"]
    for name in ("locks", "done", "errors", "runs", "services"):
        (A / name).mkdir(exist_ok=True, parents=True)
    with lockfile(A / "init.lock"):
        sh = (Y / "episode_base.sh").read_text()
        sh = re.sub('test "\\$\\(hostname\\)" = .*', 'test "$(hostname)" = "$AUTHORIZED_HOST"', sh)
        sh = next(
            iter(
                [
                    sh.replace(
                        next(l for l in sh.splitlines() if l.startswith("case ")),
                        'case "$root" in "$O"/A/runs/*/*) ;; *) exit 4;; esac',
                    )
                ]
            )
        )
        sh = sh.replace("PYTHONPATH=$PWD/plugin", "PYTHONPATH=$CODE:$PWD/plugin")
        assert '"$O"/A/runs/*/*)' in sh and "$AUTHORIZED_HOST" in sh
        if not (A / "episode.sh").exists():
            (A / "episode.sh").write_text(sh)
        assert (A / "episode.sh").read_text() == sh
    count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) * int(sys.argv[2])
    with ThreadPoolExecutor(count) as pool:
        list(pool.map(lane, range(count)))


if __name__ == "__main__":
    main()
