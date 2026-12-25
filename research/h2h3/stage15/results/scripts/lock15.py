from common15 import *
import torch, numpy

guard()
record = dict(
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    commit=(O / "code_commit.txt").read_text().strip(),
    snapshot=js(O / "plan/limits.json"),
    runtime=[
        torch.__version__,
        numpy.__version__,
        sp.check_output(["git", "-C", os.environ["OFF"], "rev-parse", "HEAD"], text=True).strip(),
    ],
    code={p.name: sha(p) for p in (O / "code").glob("*") if p.is_file()},
    inputs={
        str(p.relative_to(O)): sha(p)
        for p in [O / "verified.json", H / "inputs/rows.jsonl"][:1] + list((O / "plan").glob("*"))
    },
    stage1_manifest=sha(H / "frozen_predictions/SHA256SUMS"),
    anchors=sha(H / "inputs/rows.jsonl"),
    A="112 fixed tasks, same native seed=0, reset, ordered slots within each rep/case. Two reps independently executed, concurrent allowed. Report unaltered first valid. No policy fallback.",
    B=dict(
        short="identical 3000-step schedule, exactly one prefix per arm to last missing checkpoint. Compare logged stats. 500 original when available.",
        linear="retain original scales and ridge. Recompute 384 leading eigenvectors of weighted bank response, same four assignments.",
        layers="root plus output projection only vs root plus expert layers 23-27 and expert norm only at step 500 and final. Post hoc.",
        probes="audit32 all prefixes K4, expanded 184 endpoints K4 and K16, all five prefixes expanded K4. K16 paired prefix fixed at 500 (longest in budget). split-half swap. K4 four anchors C. Same K4 62001-4 on all noncalibration probes, calibration 61001-4, text seed frame. No changes based on observed scores.",
        comparison="scene mean cosine for weighted L,J,J-L, magnitude error, three splits, drive intervals 20000 seed 241223",
    ),
    C="C1 frozen. C2 signed linear mapping applied to actual mean student-minus-root control. C3 same mapping all recoverable anchors. C4 integrate full student commands at common starts 5/10/20 ticks vs fixed actors; also same-start semi-reactive where supported. C5 native executed body vs lane and actors, min over frame 8 to termination. Report only diagnostic, contact vs off-drivable separate. Score predicted B minus A min margin and opposite, RMS, fragility and constants on 218 and excluding four. No tuning.",
    D="sorted drive SHA256 of stage15-split-241223/<drive> first 8 hex mod 10, 0..4 candidate,5..6 calibration,7..9 confirmation. Parent strict failures only. Verified qualified teachers goal, 0 contacts, DS>=95, route >=95%, pair DS gap <=2, route gap <=2pp, switch gap >=10 ticks or shared time executed XY RMS >=0.5m post first switch. Exclude historical drives for independent use.",
)
with (O / "lock.json").open("x") as f:
    json.dump(record, f, indent=2)
(O / "lock.json").chmod(0o444)
print(sha(O / "lock.json"))
