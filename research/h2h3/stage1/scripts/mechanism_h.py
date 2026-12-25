"""Post-training diagnostics. Never rewrite the frozen predictions."""

from common_h import *
from research.h2h3.drift import UNITS, COEFF
import numpy as np
from updates_h import cosine


def run():
    dest = O / "analysis"
    full = np.load(O / "inputs/linear.npz")
    linear = {(str(c), int(f)): u for c, f, u in zip(full["scene"], full["frame"], full["J"])}
    records = csvs(O / "frozen_predictions/windows.csv")
    jac = np.load(O / "inputs/physics.npz")["jac"]
    w = np.load(O / "frozen_predictions/response.npz")["w"]
    v = np.load(dest / "actual_projection.npz")["projected"]
    results = []
    directions = []
    group = []
    for phase in ["pilot", "audit", "diag"]:
        files = sorted((O / "fm" / phase).glob("*.npz"))
        data = [dict(np.load(f)) for f in files]
        for c in sorted(set(str(r["scene"]) for r in data)):
            rows = [r for r in data if str(r["scene"]) == c]
            if cases[c]["group"] != "keep":
                continue
            vec = []
            weights = []
            margins = []
            for r in rows:
                f = int(r["frame"])
                X = linear[c, f]
                diff = (r["cmd"][1:] - r["cmd"][:1]) / UNITS
                assert r["names"].tolist() == ["root", *arms]
                y = diff.mean(1)
                u = np.stack([w @ X.T, v @ X.T, y])
                ww = COEFF * np.r_[1, r["mask"], r["mask"]]
                ww /= ww.sum()
                weights.append(ww)
                vec.append(u)
                ix = [i for i, q in enumerate(records) if q["case"] == c and int(q["frame"]) == f]
                assert ix
                base = np.array([float(records[i]["base"]) for i in ix])
                margins.append((u @ jac[ix].T) + base)
                for a, cmd in zip(arms, y):
                    directions.append(
                        dict(
                            phase=phase,
                            case=c,
                            frame=f,
                            arm=a,
                            **{"delta_" + str(i): x for i, x in enumerate(cmd)},
                        )
                    )
            adjust = np.sqrt(np.stack(weights)[:, None, None, :] / len(vec))
            z = (np.stack(vec) * adjust).transpose(1, 2, 0, 3).reshape(3, 4, -1)
            m = np.concatenate(margins, axis=-1).min(-1)
            for bg, (i, j) in enumerate([(0, 1), (2, 3)]):
                scores = m[:, j] - m[:, i]
                d = z[:, j] - z[:, i]
                results.append(
                    dict(
                        phase=phase,
                        case=c,
                        background=bg,
                        predicted_at_two=scores[0],
                        projected_head_at_two=scores[1],
                        measured_action_at_two=scores[2],
                        forecast_vs_action_cos=cosine(d[0], d[2]),
                        head_vs_action_cos=cosine(d[1], d[2]),
                        forecast_vs_head_cos=cosine(d[0], d[1]),
                        forecast_vs_action_same_sign=0.5 * (1 + np.sign(scores[0] * scores[2])),
                        forecast_norm=np.linalg.norm(d[0]),
                        head_norm=np.linalg.norm(d[1]),
                        action_norm=np.linalg.norm(d[2]),
                    )
                )
    for phase in ["pilot", "audit", "diag"]:
        for bg in [0, 1]:
            rr = [r for r in results if r["phase"] == phase and r["background"] == bg]
            keys = list(rr[0])[6:]
            group.append(
                dict(
                    phase=phase,
                    background=bg,
                    n=len(rr),
                    **{k: np.mean([r[k] for r in rr]) for k in keys},
                )
            )
    writecsv(dest / "mechanism.csv", results)
    writecsv(dest / "mechanism_groups.csv", group)
    writecsv(dest / "directions.csv", directions)


if __name__ == "__main__":
    run()
