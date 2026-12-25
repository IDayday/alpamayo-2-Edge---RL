"""One task per manifest line. Atomic irreversible launch ticket. Stage 1.5 resident and validation."""

from pathlib import Path
import sys, os

sys.path[:0] = [os.environ["Y"], os.environ["R"], os.environ["V"] + "/scripts"]
from common15 import *
from navsafe.tools.output_validation import validate_episode
from research.compatibility import plan
from concurrent.futures import ThreadPoolExecutor
import uuid, tempfile, ast, threading

A = O / "A"
V = Path(os.environ["V"])
L = O / "locked"
manifest = js(L / "lock.json")
assert (
    sha(L / "eval.csv") == manifest["files"]["eval.csv"]
    and sha(O / "P1/root.csv") == manifest["p1_root"]
)
tasks = [dict(r, job=f"e{i:03d}") for i, r in enumerate(csvs(L / "eval.csv"), 1)]
assert len(tasks) == 84


def meta(a):
    return A / "root.json" if a == "root" else O / "heads" / a / "policy.json"


def info(r):
    a = r["head"]
    p = js(meta(a))
    assert p["arm"] == a and "extension" not in p
    if a == "root":
        assert p["sha256"] == M["sha256"] and p["version"] == M["version"]
    else:
        assert (
            p["source"] == M["sha256"]
            and p["version"] == p["updates"] == 100
            and p["study"] == sha(O / "audit/schedule_lock.json")
        )
        assert sha(meta(a)) == js(meta(a).with_name("complete.json"))["files"]["policy.json"]
    return p


def init():
    guard(A)
    for n in ["services", "runs", "errors", "done", "tickets", "locks"]:
        (A / n).mkdir(parents=True, exist_ok=True)
    if not (A / "root.json").exists():
        atomic(A / "root.json", dict(M, arm="root"))
    for head in {x["head"] for x in tasks}:
        v = info(next(r for r in tasks if r["head"] == head))
        assert sha(Path(v["snapshot"])) == v["sha256"]
    sh = (Y / "episode_base.sh").read_text()
    sh = re.sub('test "\\$\\(hostname\\)" = .*', 'test "$(hostname)" = "$AUTHORIZED_HOST"', sh)
    sh = sh.replace(
        next(l for l in sh.splitlines() if l.startswith("case ")),
        'case "$root" in "$O"/A/runs/*/*) ;; *) exit 4;; esac',
    )
    sh = sh.replace("PYTHONPATH=$PWD/plugin", "PYTHONPATH=$CODE:$PWD/plugin")
    assert "$AUTHORIZED_HOST" in sh and "NAVSAFE_RETRIES=1" in sh and "NAVSAFE_EVAL_SEED=0" in sh
    if not (A / "episode.sh").exists():
        (A / "episode.sh").write_text(sh)
    assert (A / "episode.sh").read_text() == sh
    if not (A / "native.lock").exists():
        files = [
            A / "root.json",
            A / "episode.sh",
            O / "code/episodes.py",
            O / "code/edge_adapter.py",
            V / "scripts/resident15.py",
            P / "final_resident.py",
            P.parent / "plugin/edge_adapter.py",
            P.parent / os.environ["RENDER"],
            Path(os.environ["OFF"]) / "navsafe/evaluation/evaluator.py",
        ]
        atomic(
            A / "native.lock",
            dict(
                schedule=sha(O / "audit/schedule_lock.json"),
                jobs=sha(L / "lock.json"),
                inputs=[(str(i) + "_" + p.name, sha(p)) for i, p in enumerate(files)],
                heads={x["head"]: info(x)["sha256"] for x in tasks},
            ),
        )


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def inputs(d):
    q = [json.loads(x) for x in (d / "queries.jsonl").read_text().splitlines()[:3]]
    rows = []
    pre = {x["frame"]: x["state"] for x in lines(d / "pre.jsonl")}
    assert set(pre) == {0, 5, 8}
    for f, t in zip((0, 5, 8), q):
        assert t["frame"] == f and "position" in pre[f] and t["seed"] == f
        rows.append(
            dict(
                frame=f,
                rgb=t["rgb"],
                noise=t["noise"],
                pre=signature(pre[f]),
                **{k: signature(t[k]) for k in ("text", "nav", "hist", "ids", "timestamps")},
            )
        )
    return rows


def check(r, d, rid, srv):
    t = ts[r["case"]]
    p = info(r)
    g = d / "results"
    path = g / "scenarios" / t
    assert validate_episode(path)["passed"]
    assert f"EXPERT_OK {p['sha256']} {p['version']} 237 {rid}" in (srv / "model.log").read_text(
        errors="replace"
    )
    log = (g / "logs" / f"{t}.log").read_text(errors="replace")
    assert not any(
        s in log
        for s in ["NAVSAFE_MODEL_FALLBACK", "ROUTE_FALLBACK", "Traceback (most recent call last)"]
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
    q = lines(d / "queries.jsonl")
    f = [x["frame"] for x in q]
    ticks = lines(d / "ticks.jsonl")
    assert f == [0, 5] + list(range(8, f[-1] + 1, 5)) == [x["frame"] for x in z["predictions"]]
    assert f == [
        int(x.split()[1]) for x in log.splitlines() if x.startswith(("EDGE_FRAME ", "EDGE_QUERY "))
    ]
    assert all(
        x["rid"] == rid
        and x["head"] == p["sha256"]
        and len(x["timestamps"]) == 22
        and x["noise"]
        and x["text"]
        for x in q
    )
    assert all(
        len(x["selected_ego"]) == 64 and x.get("selected_speeds_mps") is None
        for x in z["predictions"]
        if x["frame"] >= 8
    )
    assert [x["f"] for x in ticks] == list(range(len(z["executed"]))) and ticks[8]["control"]
    term = m["termination"]
    v = m["metrics"]
    return dict(
        **r,
        run_id=rid,
        sha=p["sha256"],
        updates=p["version"],
        success=int(v["success"]),
        goal=int(term["reason"] == "goal_reached"),
        termination=term["reason"],
        contacts=term["collision_count"],
        attributed=term["policy_attributed"],
        terminal_frame=term["frame"],
        ds=v["driving_score"],
        route=m["driving_score_breakdown"]["route_completion_pct"],
        fallback=0,
        metrics_sha=sha(path / "navsafe_metrics.json"),
        trajectory_sha=sha(path / "plan_records.json"),
        controls_sha=sha(d / "ticks.jsonl"),
        queries_sha=sha(d / "queries.jsonl"),
        initial=signature(inputs(d)),
        n_queries=len(q),
        n_ticks=len(ticks),
    )


def stop(p):
    if p is None or p.poll() != None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(12)
    except sp.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


mutex = threading.Lock()


def take():
    with mutex, lockfile(A / "dispatch"):
        guard(A)
        if (A / "HOLD").exists():
            return None
        if time.time() + float(os.environ.get("RESERVE_S", "760")) > float(os.environ["GPU_END"]):
            return None
        for i, r in enumerate(tasks):
            ticket = A / "tickets" / r["job"]
            if ticket.exists():
                continue
            if i >= 2 and not (A / "smoke.json").exists():
                ok = []
                for y in tasks[:2]:
                    candidates = list((A / "runs" / y["job"]).glob("*/queries.jsonl"))
                    if len(candidates) != 1:
                        return "wait"
                    d = candidates[0].parent
                    if (
                        not (d / "ticks.jsonl").is_file()
                        or len((d / "ticks.jsonl").read_text().splitlines()) < 9
                    ):
                        return "wait"
                    assert all(
                        t["head"] == M["sha256"]
                        for t in (json.loads(w) for w in candidates[0].read_text().splitlines()[:3])
                    )
                    ok.append(signature(inputs(d)))
                atomic(A / "smoke.json", dict(time=time.time(), hashes=ok))
            if i >= 12 and not (A / "roots_checked.json").exists():
                if not all((A / "done" / x["job"]).exists() for x in tasks[:12]):
                    return "wait"
                a = [js(A / "done" / x["job"]) for x in tasks[:12]]
                atomic(
                    A / "roots_checked.json",
                    dict(time=time.time(), inputs={x["job"]: x["initial"] for x in a}, verified=12),
                )
            if 12 <= i < 72 and not (A / "rate_check.json").exists():
                measured = []
                for u in tasks[:12]:
                    ticket0 = js(A / "tickets" / u["job"])
                    meta0 = js(A / "runs" / u["job"] / ticket0["run_id"] / "execution.json")
                    measured.append((meta0["end"], meta0["end"] - meta0["started"]))
                first = [w for _, w in sorted(measured)[:2]]
                atomic(
                    A / "rate_check.json",
                    dict(
                        elapsed_s=first,
                        remaining_s=float(os.environ["GPU_END"]) - time.time(),
                        estimated_s=max(first) * 2 * 4,
                    ),
                )
            if i >= 72 and not all(
                (A / "done" / x["job"]).exists() or (A / "errors" / x["job"]).exists()
                for x in tasks[:72]
            ):
                return "wait"
            rid = uuid.uuid4().hex
            with ticket.open("x") as f:
                json.dump(dict(r, run_id=rid, ticket=time.time()), f)
            return r, rid
        return None


def lane(n):
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    gpu = ids[n % len(ids)]
    port = int(sys.argv[1]) + n
    d = A / "services" / str(port)
    d.mkdir()

    def state(s, **kw):
        atomic(d / "state.json", dict(state=s, utc=time.time(), gpu=gpu, **kw))

    time.sleep(n % len(ids) * 0.7 + 16 * (n // len(ids)))
    guard(A)
    if n >= 12:
        while not (A / "roots_checked.json").exists():
            if (A / "HOLD").exists() or time.time() > float(os.environ["GPU_END"]) - 660:
                return
            time.sleep(2)
        time.sleep(14 * ((n - 12) // len(ids)) + n % len(ids) * 0.6)
    p = q = None
    with tempfile.TemporaryDirectory(prefix="pilot_") as tmp:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            EDGE_POLICY_META=str(meta("root")),
            NAVSAFE_NRE_HOME_SUFFIX="pilot_" + str(port),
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
            p = start(["bash", os.environ["RENDER"], "serve", gpu, str(port)], "renderer.log")
            q = start(
                [sys.executable, "-u", str(V / "scripts/resident15.py"), env["EDGE_CHECKPOINT"]],
                "model.log",
            )
            limit = time.time() + 600
            while True:
                assert p.poll() == q.poll() == None and time.time() < limit
                if Path(env["EDGE_SOCKET"]).exists():
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            break
                    except OSError:
                        pass
                time.sleep(2)
            ls = [
                l.split("Available scenes:", 1)[1].strip().removesuffix(".")
                for l in (d / "renderer.log").read_text(errors="replace").splitlines()
                if "Available scenes:" in l
            ]
            assert ls and {ts[r["case"]] for r in tasks} <= set(ast.literal_eval(ls[-1]))
            state("ready")
            while True:
                item = take()
                if item == "wait":
                    time.sleep(2)
                    continue
                if not item:
                    break
                r, rid = item
                job = r["job"]
                v = info(r)
                out = A / "runs" / job / rid
                out.mkdir(parents=True)
                (out / "tokens.txt").write_text(ts[r["case"]] + "\n")
                atomic(
                    d / "current.json",
                    dict(meta=str(meta(r["head"])), run_id=rid, out=str(out), head=v["sha256"]),
                )
                begin = time.time()
                state("running", job=job, rid=rid)
                with (out / "log").open("ab") as f:
                    rc = sp.run(
                        ["bash", str(A / "episode.sh"), gpu, str(port), str(out)],
                        cwd=P.parent,
                        env=dict(env, A_DEST=str(out)),
                        stdout=f,
                        stderr=sp.STDOUT,
                        timeout=max(1, float(os.environ["GPU_END"]) - time.time() - 35),
                    ).returncode
                rec = dict(job=job, run_id=rid, port=port, rc=rc, started=begin, end=time.time())
                atomic(out / "execution.json", rec)
                try:
                    assert rc == 0
                    result = check(r, out, rid, d)
                except Exception:
                    atomic(A / "errors" / job, rec)
                    if not (A / "roots_checked.json").exists():
                        (A / "HOLD").touch()
                    raise
                atomic(A / "done" / job, result)
                print("verified", job, round(time.time() - begin), flush=True)
            state("done")
        except Exception as e:
            state("error", reason=repr(e))
            raise
        finally:
            stop(q)
            stop(p)


def main():
    guard(A)
    assert sha(A / "native.lock") == os.environ["NATIVE_LOCK"]
    config = js(A / "native.lock")
    assert sha(L / "lock.json") == config["jobs"] and all(
        info(r)["sha256"] == config["heads"][r["head"]] for r in tasks
    )
    assert all(sha(O / "code" / n.split("_", 1)[1]) == d for n, d in config["inputs"][2:4])
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(lane, range(int(sys.argv[2]))))


if __name__ == "__main__":
    if sys.argv[1] == "init":
        init()
    else:
        main()
