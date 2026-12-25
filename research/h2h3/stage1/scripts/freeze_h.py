from common_h import *
import numpy as np
from research.h2h3.forecast import run
from datetime import datetime, timezone

D = O / "inputs"
F = O / "frozen_predictions"
backup = O / "readonly_copy"
assert not F.exists() and not backup.exists()
assert all(not (O / "training" / a / "progress.json").exists() for a in ("G01", "G10"))
assert len(js(O / "audit/heads.json")) == 8
assert len(js(O / "audit/staged_verified.json")) == len(js(O / "audit/cache.json"))
assert all(js(O / "audit/alignment.json")[k]["role_changes"] == 0 for k in ("G00G01", "G10G11"))
assert js(D / "input_check.json")["rows_sha256"] == sha(D / "rows.jsonl")
R = np.load(D / "linear.npz")
K = dict(np.load(D / "matrices.npz"))
J = {(c, int(f)): u for c, f, u in zip(R["scene"], R["frame"], R["J"])}
records = []
hashes = {}
deltas = []
slopes = []
g = []
half = []
for c in K["gram_scene"]:
    d = O / "geometry" / c
    q = js(d / "margins.json")
    assert sha(d / "raw.json") == q["raw_sha"]
    hashes[str(c)] = {
        k: sha(p)
        for k, p in dict(
            raw=d / "raw.json",
            margins=d / "margins.json",
            plan=Y / f"bank/root/orig/{ts[c]}/plan_records.json",
            controller=Y / f"study/controller/root/{ts[c]}.json",
        ).items()
    }
    deltas.append(q["replay_diff"])
    assert len([r for r in q["rows"] if r["kind"] == "road"]) == 4
    for r in q["rows"]:
        t = r["f"]
        u = J[c, t]
        a = np.array(r["slope"])
        b = np.array(r["half"])
        slopes.append(a @ u)
        g.append(a)
        half.append(b)
        records.append(
            dict(
                case=c,
                frame=t,
                kind=r["kind"],
                base=r["base"],
                ticks=r["n"],
                sat=r["sat"],
                switch=r["switch"],
                sign=r["sign"],
                half_error=np.linalg.norm(a - b),
                position_error=r["position_error"],
            )
        )
assert set(K["gram_scene"]) == {c for c, r in cases.items() if r["group"] == "keep"}
np.savez(
    D / "forecast_inputs.npz",
    **K,
    scene=[x["case"] for x in records],
    base=[x["base"] for x in records],
    units=np.ones(len(records)),
    slope=slopes,
)
np.savez(D / "physics.npz", jac=g, half=half)
writecsv(D / "windows.csv", records)
dump(D / "history_sha256.json", hashes)
sim = Path(os.environ["OFF"])
commit = lambda p: sp.check_output(["git", "-C", str(p), "rev-parse", "HEAD"], text=True).strip()
meta = dict(
    commit=commit(R0),
    navsafe=commit(sim),
    physical=dict(
        dynamics="NavSafe EgoDynamics 0.1 s, scene speed cap, normalized controls clipped to [-1,1], speed column excluded",
        footprint=[4.515, 1.852],
        traffic="semi-reactive replay of native parent plans, hold resulting actor poses fixed for finite differences, all collidable classes",
        actors="min signed rectangle gap, penetration via separating axes, omit absent",
        road="distance of footprint to lane union boundary when covered, else negative maximum outside depth over cut polygon boundary sampled at 0.05 m plus representative point",
        unit_m=1,
        step=0.05,
        half_step=0.025,
        scale=1,
        anchors=4,
        command_units=[0.8] + [0.085] * 5 + [0.15] * 5,
    ),
    directions="B minus A predicted minimum margin; smaller RMS favoured by magnitude baseline",
    training_seed=1222240,
    eval_seed=0,
    bootstrap_seed=241223,
    schedule=js(D / "schedule.json"),
    max_replay_gap_m=max(deltas),
    max_short_gap_m=max(x["position_error"] for x in records),
    rows=len(records),
    teacher_seed="original archived A",
    basis=js(D / "matrix_check.json"),
)
assert meta["commit"].startswith("63d9e0d")
paths = (
    [
        Y / k
        for k in (
            "learn.py",
            "tail.py",
            "response.py",
            "tracker.py",
            "library.py",
            "commands.py",
            "choose.py",
            "encode240.py",
            "native.py",
            "episode_base.sh",
            "pool_base.py",
            "evaluate.py",
            "stage.py",
        )
    ]
    + [P / "final_resident.py", P / "env.sh", P.parent / "renderer.sh"]
    + list((P.parent / "plugin").glob("*.py"))
    + [
        sim / f"navsafe/{x}.py"
        for x in [
            "core/ego_dynamics",
            "core/controllers",
            "env/navsafe_env",
            "evaluation/evaluator",
            "evaluation/utils/lane_proxy",
            "benchmark/termination",
        ]
    ]
)
meta["archive_sha256"] = {p.name: sha(p) for p in paths}
meta["design_sha256"] = {a: sha(O / f"training/{a}/design.json") for a in ["G01", "G10"]}
meta["staged_features_sha256"] = sha(O / "audit/staged_verified.json")
meta["input_files"] = {p.name: sha(p) for p in sorted(D.iterdir()) if p.is_file()}
work = O / "freeze_in_progress"
run(D / "forecast_inputs.npz", work, 1.0)
w = np.load(work / "response.npz")["w"]
np.savez(
    work / "signed_controls.npz",
    scene=R["scene"],
    frame=R["frame"],
    direction=R["J"] @ w.T,
    signed_change=np.array(slopes) @ w.T,
)
assert len(csvs(work / "forecast.csv")) == 436
shutil.copytree(D0, work / "design")
for k in (
    "matrix_check.json",
    "windows.csv",
    "history_sha256.json",
    "input_check.json",
    "anchors.csv",
    "schedule.json",
):
    shutil.copyfile(D / k, work / k)
shutil.copytree(O / "code", work / "implementation", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(
    R0 / "research/h2h3", work / "protocol_code", ignore=shutil.ignore_patterns("__pycache__")
)
meta["utc"] = datetime.now(timezone.utc).isoformat()
dump(work / "provenance.json", meta)
manifest = "".join(
    sha(p) + "  " + str(p.relative_to(work)) + "\n" for p in sorted(work.rglob("*")) if p.is_file()
)
(work / "SHA256SUMS").write_text(manifest)
work.rename(F)
shutil.copytree(F, backup)
for folder in (F, backup):
    for p in list(folder.rglob("*")) + [folder]:
        p.chmod(0o555 if p.is_dir() else 0o444)
    sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=folder, check=True)
with (O / "FREEZE_LOCK").open("x") as f:
    f.write(sha(F / "SHA256SUMS") + "\n")
(O / "FREEZE_LOCK").chmod(0o444)
print(
    meta["utc"],
    meta["max_replay_gap_m"],
    meta["max_short_gap_m"],
    len(records),
    sha(F / "SHA256SUMS"),
)
