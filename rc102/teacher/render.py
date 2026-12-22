"""Re-run a CPU winner (or an unmodified student success) with real cameras."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from navsafe.tools.output_validation import validate_episode

from common import P, js, put, sha
from rcsd_actor import boot, check, terminate
from rcsd_online import online

from ..schedule import EXPERT
from .mine import request, simulator_env


def verify(row, folder):
    t = row["token"]
    src = Path(row["reference"]) / "plan_records.json"
    if sha(src) != row["expected"]:
        raise ValueError("Selected reference changed")
    out = folder / "results/scenarios" / t
    log = (folder / "results/logs" / f"{t}.log").read_text(errors="replace")
    if any(
        x in log
        for x in ("Traceback (most recent call last)", "NAVSAFE_MODEL_FALLBACK", "ROUTE_FALLBACK")
    ):
        raise ValueError("Replay included a fallback")
    if not validate_episode(out)["passed"]:
        raise ValueError("Invalid NavSafe episode")
    m = js(out / "navsafe_metrics.json")
    z = js(out / "plan_records.json")
    if (
        m["status"] != "scored"
        or m["scenario"]["token"] != t
        or not m["metrics"]["success"]
        or m["termination"]["collision_count"]
        or z["model"] != "TreeSensor"
    ):
        raise ValueError("Unqualified camera replay")
    if row.get("pdm_only") and m["metrics"]["driving_score"] <= row["before"]:
        raise ValueError("PDM did not improve the parent")
    if (
        row["group"] in EXPERT
        and not row.get("pdm_only")
        and (
            (m["metrics"]["comfort"] or 0.0) < 0.8
            or m["metrics"]["driving_score"] < 80
            or m["termination"]["reason"] != "goal_reached"
        )
    ):
        raise ValueError("Expert failed the camera replay quality gate")
    if z["executed"] != js(src)["executed"]:
        raise ValueError("Executed trajectory differs from selected branch")
    cam = folder / "camera"
    poses = [json.loads(line) for line in (cam / "poses.jsonl").read_text().splitlines()]
    if len(poses) != len(z["executed"]) or any(a[0] != i for i, a in enumerate(poses)):
        raise ValueError("Incomplete pose history")
    live = sorted(p.name for p in cam.glob("live_*.npy"))
    if not live:
        raise ValueError("Missing executed traffic states")
    files = ["map.npz", "poses.jsonl", *live]
    for f in row["frames"]:
        obs = js(cam / f"{f}.json")
        images = np.load(cam / f"{f}.npy", mmap_mode="r", allow_pickle=False)
        xy = z["executed"][f - 1]["position"][:2]
        if (
            obs["frame"] != f
            or images.shape != (22, 432, 768, 3)
            or f + 40 > len(poses)
            or np.linalg.norm(np.array(poses[f][1:3]) - xy) > 0.0002
            or np.linalg.norm(np.array(obs["hist"][-1][:2]) - xy) > 0.0002
        ):
            raise ValueError("Camera history not aligned to the simulated vehicle")
        files.extend([f"{f}.json", f"{f}.npy"])
    return dict(
        token=t,
        source=row["student"],
        group=row["group"],
        frames=row["frames"],
        executed_xy=[x["position"][:2] for x in z["executed"]],
        selection=row["expected"],
        scores=sha(out / "navsafe_metrics.json"),
        files={n: sha(cam / n) for n in files},
    )


def render(row, root, gpu, port):
    t = row["token"]
    final = root / t
    if final.exists():
        old = js(final / "verified.json")
        if (old["selection"], old["source"], old["frames"], old["group"]) != (
            row["expected"],
            row["student"],
            row["frames"],
            row["group"],
        ):
            raise ValueError("Existing replay is for a different selection")
        return
    # Publish only after checks. Keep failed attempts isolated with their logs.
    d = Path(tempfile.mkdtemp(dir=root, prefix=f".attempt-{t}-"))
    (d / "camera").mkdir()
    request(d, row, row["schedule"], row["frames"])
    (d / "tokens.txt").write_text(t + "\n")
    env = simulator_env()
    env.update(
        DRIVERL_REQUEST=str(d / "request.json"),
        RCSD_WORK=str(d / "camera"),
        NUREC_GRPC_ASSET_CACHE=str(d / "asset_cache"),
        NAVSAFE_RENDERER="existing",
        NUREC_GRPC_HOST="127.0.0.1",
        NUREC_GRPC_PORT=str(port),
        NAVSAFE_GPU=str(gpu),
        NAVSAFE_OUT_ROOT=str(d / "results"),
        NAVSAFE_TOKENS=str(d / "tokens.txt"),
        NAVSAFE_EDITS="auto",
        NAVSAFE_EVAL_SEED="0",
        NAVSAFE_SHARD="0/1",
        NAVSAFE_RETRIES="1",
        NAVSAFE_FORCE="0",
        NAVSAFE_ENABLE_VIS="0",
        NAVSAFE_ASSET_MOUNT=env["NAVSAFE_DATA_ROOT"],
        NAVSAFE_REPLAN_RATE="5",
    )
    for k in ("NAVSAFE_VLA_GPU", "NAVSAFE_DRY_RUN", "NAVSAFE_BUNDLES"):
        env.pop(k, None)
    script = Path(env["NAVSAFE_ROOT"]) / "navsafe/benchmark/eval/run_full_benchmark.sh"
    with (d / "driver.log").open("w") as log:
        child = subprocess.Popen(
            ["bash", str(script), "rc102_camera", "none"],
            cwd=P,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            if child.wait(timeout=2700):
                raise RuntimeError(f"Render failed, see {d}")
        finally:
            terminate(child)
    meta = verify(row, d)
    d.rename(final)
    put(final / "verified.json", meta)
    print("VERIFIED", t, len(meta["frames"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=52700)
    args = parser.parse_args()
    root = args.replays.resolve()
    root.mkdir(parents=True, exist_ok=True)
    choices = [js(p) for p in sorted(args.bank.glob("*/selection.json"))]
    work = [r for r in choices if "skip" not in r]
    if not work:
        raise ValueError("No selected cases")
    if online(args.port):
        raise RuntimeError("Renderer port already in use")
    proc = boot(root, args.gpu, args.port)
    try:
        for _ in range(420):
            check(root)
            if proc.poll() is not None:
                raise RuntimeError("NuRec exited")
            if online(args.port):
                break
            time.sleep(1)
        else:
            raise TimeoutError(args.port)
        for row in work:
            check(root)
            render(row, root, args.gpu, args.port)
    finally:
        terminate(proc)


if __name__ == "__main__":
    main()
