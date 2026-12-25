"""Matched native rollouts. Shared per-scenario locks, with host-specific launch and unique logs."""

from common_h import *
import fcntl


def policy(a):
    if a == "root":
        return M
    if a in ["G00", "G11"]:
        return js(Y / "training" / ("local" if a == "G00" else "joint") / "result.json")
    assert a in ("G01", "G10")
    v = js(O / f"training/{a}/result.json")
    assert v["study"] == js(O / "frozen_predictions/provenance.json")["design_sha256"][a]
    assert v["source"] == M["sha256"] and v["updates"] == 3000 and v["arm"] == a
    return v


def launch(panel, a):
    assert os.environ["AUTHORIZED_UID"] in Path("/proc/self/cgroup").read_text()
    assert os.environ["AUTHORIZED_HOST"] == socket.gethostname()
    rank = int(os.environ["RANK_LABEL"])
    k = str(rank)
    assert panel in ("repeat", "full") and (panel == "repeat" or a in ("G01", "G10"))
    if a in ("G01", "G10"):
        assert (O / "DRIFT_LOCK").exists()
    assert sha(O / "frozen_predictions/SHA256SUMS") == (O / "FREEZE_LOCK").read_text().strip()
    meta = policy(a)
    assert (
        "extension" not in meta
        and meta["seed"] == 0
        and sha(Path(meta["snapshot"])) == meta["sha256"]
    )
    d = O / "eval" / panel / a
    guards = [O, d, d.parent]
    assert all(not (g / v).exists() for g in guards for v in ("STOP", "PAUSE", "FAILED"))
    pol = dict(meta, seed=0, guards=list(map(str, guards)), cache=False)
    ids = (
        js(O / "frozen_predictions/schedule.json")["repeat"] if panel == "repeat" else sorted(cases)
    )
    assert len(ids) == len(set(ids)) == (41 if panel == "repeat" else 280)
    names = [ts[c] for c in ids]
    random.Random(241223).shuffle(names)
    d.mkdir(exist_ok=True, parents=True)
    with (d / "init.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for key in ["locks", "done", "errors", "attempts", "episodes"]:
            (d / key).mkdir(exist_ok=True)
        for key, v in [("tokens", names), ("policy", pol)]:
            p = d / (key + ".json")
            if not p.exists():
                put(p, v)
            assert js(p) == v
    if all((d / "done" / t).exists() for t in names):
        return
    tag = "native" + str(time.time_ns())
    run = d / f"rank{rank}_{tag}"
    run.mkdir()
    src = Y / "pool_base.py"
    assert sha(src) == "f496c3a03bde7359e556626853eb2efa7627799311db7b934ecf4431c980bcc9"
    sh = (
        (Y / "episode_base.sh")
        .read_text()
        .replace(os.environ["TEMPLATE_HOST"], socket.gethostname())
    )
    sh = sh.replace(
        os.environ["TEMPLATE_GLOB"], str(d) + "/episodes/*"
    )
    assert str(d) in sh
    (run / "episode.sh").write_text(sh)
    code = src.read_text().replace(
        "BASE=Path(__file__).resolve().parent", "BASE=Path(" + repr(str(P.parent)) + ")"
    )
    code = code.replace(
        "model=BASEMODEL",
        f"assert host=={rank} and ROOT.resolve()==Path({str(d)!r})\nmodel={os.environ['WE_MODEL']!r}",
    )
    code = re.sub("BASEMODEL=.*", "BASEMODEL=None", code)
    code = code.replace("'one9.sh'", repr(str(run / "episode.sh")))
    code = code.replace("ROOT.parent.name+'_'+str(port)", "'h23_'+ROOT.name+'_'+str(port)")
    code = code.replace(
        "if (ROOT/'done'/t).exists():continue",
        "if (ROOT/'done'/t).exists() or (ROOT/'errors'/t).exists():continue",
    )
    code = code.replace(
        "or 'NAVSAFE_MODEL_FALLBACK' in log",
        "or 'ROUTE_FALLBACK' in log or 'NAVSAFE_MODEL_FALLBACK' in log",
    )
    if rank == 8:
        code = code.replace("renderer9.sh' if host==2", "renderer9.sh' if host==8")
    if rank == 9:
        assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1 and os.environ[
            "CUDA_VISIBLE_DEVICES"
        ] in ("0", "1")
        code = code.replace("['nvidia-smi','--query-gpu", "['nvidia-smi','-i','0,1','--query-gpu")
    compile(code, "pool_h", "exec")
    (run / "pool.py").write_text(code)
    print(panel, a, k, run.name, time.time(), flush=True)
    env = dict(os.environ, LOCAL_MONITOR="1", NUREC_GRPC_TIMEOUT_S="1800")
    sp.run(
        [sys.executable, "-u", str(run / "pool.py"), str(d), str(rank), tag],
        cwd=P.parent,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    launch(*sys.argv[1:])
