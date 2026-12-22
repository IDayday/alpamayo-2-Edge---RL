"""Generate K independent native FM plans for a single shared VLM context."""

import json
import os
import random
import signal
import socket
import subprocess as sp
import time
from contextlib import nullcontext
from pathlib import Path

from navsafe.tools.output_validation import validate_episode

from common import CFG, P, js, save
from edge_io import pack
from edge_model import hp, torch, unpack


def terminate(p):
    if p is None or p.poll() is not None:
        return
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=20)
    except sp.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


@torch.no_grad()
def predict(flow, z, work, rng, length):
    f = z["frame"]
    torch.manual_seed(f)
    x = pack(z)
    inputs = hp.to_device(
        hp.prepare_model_inputs(x, flow.model.config, flow.model.tokenizer), "cuda"
    )
    flow.d = d = {}
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, rr, *_ = flow.model.sample_trajectories_from_data(
                inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                num_traj_sets=1,
                max_generation_length=256,
                diffusion_kwargs={
                    "inference_step": CFG["euler_steps"],
                    "generator": torch.Generator(device="cuda").manual_seed(f),
                },
                return_extra=True,
            )
    finally:
        flow.d = None
    if f < 8:
        return unpack(xyz[0, 0], rr[0, 0])[0].tolist()
    source = CFG["noise_scale"] * torch.randn(
        (8, 64, 2),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(rng.randrange(2**60)),
    )
    actions = source.clone()
    grid = torch.linspace(0, 1, CFG["euler_steps"] + 1, device="cuda").view(-1, 1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(CFG["euler_steps"]):
            actions = actions + (grid[i + 1] - grid[i]) * flow.batch_velocity(
                flow.m, d, actions, grid[i : i + 1].expand(8, -1, -1)
            )
    hist = [x[k].cuda() for k in ("ego_history_xyz", "ego_history_rot")]
    xyz, rr = flow.m.action_space.action_to_traj(
        actions, *(v.expand(8, *v.shape[1:]) for v in hist)
    )
    plans = unpack(xyz, rr)
    assert plans.shape == (8, 64, 3) and torch.isfinite(actions).all()
    index = rng.randrange(8)
    if z["tick"] + 40 < length:
        tick = dict(
            frame=f,
            tick=z["tick"],
            index=index,
            pose=z["hist"][-1],
            source=source.cpu(),
            actions=actions.cpu(),
            hist=[v.cpu() for v in hist],
            n=d["n"],
            pos=d["pos"].cpu(),
            mask=d["mask"].cpu(),
            kv=[(layer.keys.cpu(), layer.values.cpu()) for layer in d["cache"].layers],
        )
        save(work / f"{f}.pt", tick)
    print("RCSD_DECISION", f, z["tick"], d["n"], index, flush=True)
    return plans[index].tolist()


def check(root):
    if not Path(os.environ["WE_MODEL"]).is_dir():
        raise FileNotFoundError("WE_MODEL")
    for p in (P, root):
        if any((p / n).exists() for n in ("STOP", "PAUSE", "ABORT", "FAILED", "USER_STOPPED")):
            raise InterruptedError(str(p))


def boot(root, gpu, port):
    check(root)
    env = dict(os.environ, NAVSAFE_NRE_HOME_SUFFIX=f"rcsd{port}", NAVSAFE_NRE_MIN_FREE_MIB="23000")
    with (root / f"render_{port}.log").open("a") as log:
        return sp.Popen(
            ["bash", os.environ.get("RCSD_RENDERER", "renderer.sh"), "serve", str(gpu), str(port)],
            cwd=P,
            env=env,
            stdout=log,
            stderr=sp.STDOUT,
            start_new_session=True,
        )


def episode(
    flow, folder, work, gpu, port, t, seed, root, model_lock=None, *, native=False, predictor=None
):
    import numpy as np

    check(root)
    work.mkdir(parents=True)
    folder.mkdir(parents=True)
    (folder / "tokens.txt").write_text(t + "\n")
    sock = work / "edge.sock"
    rng = random.Random(seed)
    length = None
    env = dict(os.environ, EDGE_SOCKET=str(sock), RCSD_WORK=str(work))
    env["RCSD_POLICY"] = "alpamayo2_edge_native" if native else "edge_rcsd"
    frames = []
    deadline = time.monotonic() + 2700
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s,
        (folder / "driver.log").open("w") as log,
    ):
        s.bind(str(sock))
        s.listen(1)
        s.settimeout(2)
        child = sp.Popen(
            ["bash", "run_navsafe.sh", str(gpu), str(port), str(folder)],
            cwd=P,
            env=env,
            stdout=log,
            stderr=sp.STDOUT,
            start_new_session=True,
        )
        try:
            while child.poll() is None:
                check(root)
                if time.monotonic() > deadline:
                    raise TimeoutError(t)
                try:
                    conn = s.accept()[0]
                except socket.timeout:
                    continue
                with conn, conn.makefile("rb") as lines:
                    conn.settimeout(300)
                    for line in lines:
                        check(root)
                        z = json.loads(line)
                        assert Path(z["rgb"]).resolve().parent.parent == Path("/dev/shm")
                        frames.append(z["frame"])
                        if native:
                            from edge_io import predict as infer

                            plan = infer(flow, z)["plan"]
                        else:
                            if z["frame"] == 0:
                                with np.load(work / "map.npz") as geo:
                                    length = len(geo["ref"])
                            assert length is not None
                            with model_lock or nullcontext():
                                plan = (predictor or predict)(flow, z, work, rng, length)
                        conn.sendall((json.dumps({"plan": plan}, allow_nan=False) + "\n").encode())
        finally:
            terminate(child)
            sock.unlink(missing_ok=True)
    path = folder / "results/scenarios" / t
    text = (folder / f"results/logs/{t}.log").read_text(errors="replace")
    assert (
        child.returncode == 0
        and "NAVSAFE_MODEL_FALLBACK" not in text
        and "Traceback (most recent call last)" not in text
        and validate_episode(path)["passed"]
    ), text[-1500:]
    if native:
        assert frames[:3] == [0, 5, 8] and frames[2:] == list(range(8, frames[-1] + 1, 5))
    m = js(path / "navsafe_metrics.json")
    assert m["status"] == "scored" and m["scenario"]["token"] == t
    print("RCSD_SCENE", t, m["metrics"]["driving_score"], m["termination"]["frame"], flush=True)
    return m
