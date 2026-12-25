"""CPU simulator with cached student plans and online experts. Branch before prediction."""

from jobs import *
import runpy, traceback, copy, random
from collections import OrderedDict
from datetime import datetime
import numpy as np
import torch
from navsafe.env.navsafe_env import NavSafeEnv
from navsafe.evaluation.evaluator import Evaluator
from navsafe.policy.state.pdm_closed_planner.forward_sim import _active_vehicle_polygon_cache
from navsafe.benchmark.scoring.from_run import scenario_meta_for, score_run
from navsafe.benchmark.trace import from_eval
import treepolicy
import navdrive98
from navdrive98 import DriveRL

authorize()
stage, src = sys.argv[1:3]
jobs = [r for r in rows("p7_jobs" if stage == "P7" else "p8_proposals") if r["source"] == src]
if stage == "P8":
    jobs = [dict(r, head=r["proposer"], stage=stage, job=r["branch"], switch_to_P="") for r in jobs]
if len(sys.argv) > 3:
    jobs = [j for j in jobs if j["job"] == sys.argv[3]]
t = cases()[jobs[0]["case"]]
base = Path(os.environ["NAVSAFE_DATA_ROOT"]) / "full_test" / t / "arrow"
recipes = Path(os.environ["OFF"]) / "navsafe/benchmark/recipes/benchmark"
work = O / "trunks" / stage / src
if len(sys.argv) > 3:
    work = work / sys.argv[3]
work.mkdir(parents=True, exist_ok=True)
plans = oldpath(src if stage == "P7" else "n001") / "results/plan_records.json"
req = dict(token=t, K=8, update=3800, plans=str(plans), switch=9999, schedule=[])
write(work / "request.json", req)
os.environ["DRIVERL_REQUEST"] = str(work / "request.json")
_active_vehicle_polygon_cache.set(OrderedDict())
NavSafeEnv._setup_renderer_for_scenario = lambda *args, **kw: False
Evaluator._capture_observer_images = lambda self, cams: {}
original = Evaluator.run
step = Evaluator._step
ticks = []


def capture(ev):
    f = ev.frame
    ego = ev.env.get_ego_state()
    pos = list(map(float, ego["position"][:2]))
    angle = ev.controller._steering_angle
    n = len(ev._history["actions"])
    more = step(ev)
    if ev._step_crash:
        raise RuntimeError(str(ev._step_crash))
    if len(ev._history["actions"]) > n:
        ctrl = ev._reactivity_control_context
        ticks.append(
            dict(
                frame=f,
                actor=ev.adapter.actor,
                position=pos,
                heading=float(ego["heading"]),
                speed=float(ego["speed"]),
                angle=float(angle),
                action=ev._history["actions"][-1].tolist(),
                control=ctrl,
                post_speed=float(ev.env.get_ego_state()["speed"]),
            )
        )
    return more


Evaluator._step = capture


def load(self):
    DriveRL.load_model(self)
    navdrive98.extract_route_centerline = treepolicy.route
    self.pair = {3800: (self.model, self.builder, self.search, self.single)}
    self.mode = "prefix"
    self.fallbacks = treepolicy.fallbacks
    self.events = []
    self.last_code = None
    self.actor = jobs[0]["head"] if stage == "P7" else "root"
    if stage == "P8":
        self.frames.update(
            {
                r["frame"]: dict(selected_ego=np.asarray(r["plan"], np.float32)[:, [1, 0]].tolist())
                for r in lines(oldpath("n001") / "queries.jsonl")
                if r["frame"] < 148
            }
        )
        self.frames.update({z["frame"]: z for z in js(O / "proposers" / src / "plans.json")})


treepolicy.Tree.load_model = load
prepare = treepolicy.Tree.prepare_input


def query(self, images, ego_state, scenario_data, frame_id):
    self.fid = frame_id
    ego, scene = ego_state, scenario_data
    if frame_id < self.fork:
        if stage == "P8" and frame_id >= 148:
            self.actor = jobs[0]["head"]
        return self.frames[frame_id]
    self.actor = next(c for i, c in reversed(self.schedule) if frame_id >= i)
    return prepare(self, images, ego, scene, frame_id)


treepolicy.Tree.prepare_input = query

rawplans = {}


def parse(self, model_output, ego_state):
    rawplans[self.fid] = dict(
        plan={
            k: np.asarray(v).tolist()
            for k, v in model_output.items()
            if k in ("trajectory", "trajectory_speeds_mps", "emergency_brake_triggered")
        },
        dt=float(self.get_waypoint_dt()),
        horizon=float(self.get_trajectory_time_horizon()),
        timed=bool(self.preserves_trajectory_timing()),
    )
    return model_output


if stage == "P8":
    treepolicy.Tree.parse_output = parse


def finish(ev, j, mode):
    d = O / stage / j["job"]
    with claim(d):
        if (d / "result.json").exists():
            return
        mark(d, j, "handoff", "running", ev.frame, 0)
        cut = int(j["cut"])
        schedule = [[cut, j["actor"]]]
        if j["switch_to_P"]:
            schedule.append([int(j["switch_to_P"]), "P"])
        pre = ticks[-1] if ticks else None
        at = ev.env.get_ego_state()
        hand = dict(
            job=j["job"],
            frame=ev.frame,
            position=at["position"][:2].tolist(),
            heading=float(at["heading"]),
            speed=float(at["speed"]),
            angle=float(ev.controller._steering_angle),
            previous=pre,
        )
        write(d / "handoff.json", hand)
        ev.adapter.schedule = schedule
        # Bypass the historical prefix comparison in the adapter at the fork.
        ev.adapter.fork = cut - 1
        out = d / t
        out.mkdir(exist_ok=True)
        ev.config.output_dir = out
        ended = bool(ev._done or ev.frame < cut)
        result = original(ev)
        live = (result.get("termination") or {}).get("reason") or result.get("metrics", {}).get(
            "termination_reason", ""
        )
        trace = from_eval.load_with_scenario(out, ev.env.current_scenario, warmup_frames=8, dt=0.1)
        fb = ev.adapter.fallbacks
        a = dict(
            j,
            prefix_mode=mode,
            actual_cut=None if ended else cut,
            frames=len(ticks),
            expert_ticks=max(0, len(ticks) - cut),
            fallback=int(bool(fb)),
            scored=0,
        )
        try:
            m = score_run(
                trace,
                name=t,
                warmup_frames=8,
                dt=0.1,
                source=str(out),
                t_max=120.0,
                scenario_meta=scenario_meta_for(str(base)),
                live_termination=str(live),
            )
            write(d / "metrics.json", m)
            term = m["termination"]
            v = m["metrics"]
            a.update(
                scored=int(m["status"] == "scored"),
                success=v["success"],
                comfort=v["comfort"],
                DS=v["driving_score"],
                goal=int(term["reason"] == "goal_reached"),
                contacts=term["collision_count"],
                attributed=term["policy_attributed"],
                termination=term["reason"],
                terminal_frame=term["frame"],
                route=m["driving_score_breakdown"]["route_completion_pct"],
            )
        except ValueError as e:
            (d / "score_error").write_text(str(e))
            a.update(termination=live, terminal_frame=ev.frame)
        a["status"] = (
            "prefix_ended"
            if ended
            else "fallback"
            if fb
            else "done"
            if a["scored"]
            else "unscorable"
        )
        if stage == "P8":
            write(d / "rawplan.json", rawplans)
        write(d / "ticks.json", ticks)
        write(d / "events.json", dict(schedule=schedule, decisions=ev.adapter.events, fallbacks=fb))
        write(d / "result.json", a)
        mark(d, j, "handoff", a["status"], len(ticks), 0)
        print("completed", j["job"], flush=True)


def launch(ev):
    pending = [j for j in jobs if not (O / stage / j["job"] / "result.json").exists()]
    children = []
    for j in pending:
        guard()
        while ev.frame < int(j["cut"]) and not ev._done:
            if not ev._step():
                break
        if len(jobs) == 1:
            finish(ev, j, "plan_replay")
            break
        if len(list(Path("/proc/self/task").iterdir())) != 1 or torch.cuda.is_initialized():
            # Independent replays when background simulator threads prevent safe fork.
            print("independent replay", flush=True)
            import subprocess
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(5) as pool:
                list(
                    pool.map(
                        lambda r: subprocess.run(
                            [sys.executable, "-u", __file__, stage, src, r["job"]], check=True
                        ),
                        pending,
                    )
                )
            break
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if not pid:
            try:
                finish(ev, j, "plan_replay_cpu_fork")
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
        children.append(pid)
    if any([os.waitpid(pid, 0)[1] for pid in children]):
        raise RuntimeError("branch stopped")
    raise SystemExit(0)


Evaluator.run = launch
sys.argv = [
    "tree100",
    "--scenario-source",
    "py123d",
    "--py123d-data-root",
    str(base),
    "--py123d-scene-index",
    "0",
    "--render-backend",
    "nurec_grpc",
    "--model-type",
    "tree100",
    "--checkpoint",
    "none",
    "--eval-frames",
    "1200",
    "--traffic-mode",
    "semi_reactive",
    "--route-time-limit-s",
    "120",
    "--ego-replay-frames",
    "8",
    "--terminate-on-collision",
    "--controller",
    "lqr",
    "--execution-mode",
    "controller",
    "--replan-rate",
    "5",
    "--camera-resolution-scale",
    "1.0",
    "--output-dir",
    str(work / t),
    "--eval-seed",
    "0",
    "--recipe-dir",
    str(recipes),
    "--navsafe-prune-artifacts",
]
runpy.run_module("navsafe.cli.eval_entry", run_name="__main__")
