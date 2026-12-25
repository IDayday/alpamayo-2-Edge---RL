"""Post-fit mechanism check. Never called by the forecast program."""

from common_h import *
from evaluation_h import policy
import numpy as np
import torch


def state(a):
    v = policy(a)
    p = Path(v["snapshot"])
    assert sha(p) == v["sha256"]
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def affine(z):
    return (
        torch.cat(
            [z["action_out_proj.weight"].double(), z["action_out_proj.bias"].double()[:, None]],
            dim=1,
        )
        .flatten()
        .numpy()
    )


def cosine(u, v):
    return float((u * v).sum() / max(1e-16, np.linalg.norm(u) * np.linalg.norm(v)))


def fit():
    m = state("root")
    Z = torch.load(L0 / "Q192.pt", map_location="cpu", weights_only=True, mmap=True)
    V = Z["C"].numpy()
    ww = np.load(O / "frozen_predictions/response.npz")["w"]
    stats = []
    projections = []
    curves = []
    training = []
    for a, pred in zip(arms, ww):
        h = state(a)
        assert m.keys() == h.keys()
        diff = [k for k in h if not torch.equal(h[k], m[k])]
        assert all(
            k.startswith(("action_out_proj.", "expert.norm."))
            or k.startswith(tuple("expert.layers." + str(i) + "." for i in range(23, 28)))
            for k in diff
        )
        d = affine(h) - affine(m)
        proj = d @ V
        projections.append(proj)
        stats.append(
            dict(
                plan=a,
                tensors_changed=len(diff),
                affine_norm=np.linalg.norm(d),
                projected_norm=np.linalg.norm(proj),
                pred_norm=np.linalg.norm(pred),
                cosine=cosine(pred, proj),
                in_basis_fraction=float(proj @ proj / max(d @ d, 1e-16)),
            )
        )
        t = Path(policy(a)["snapshot"]).parents[1]
        values = [json.loads(l) for l in (t / "training.jsonl").open()]
        assert [r["k"] for r in values] == list(range(1, 3001))
        for r in values:
            assert np.isfinite([*r["stats"], r["gnorm"]]).all()
            curves.append(
                dict(
                    plan=a,
                    step=r["k"],
                    lr=r["lr"],
                    grad_before_clip=r["gnorm"],
                    elapsed_s=r["elapsed"],
                    **dict(
                        zip(
                            [
                                "loss",
                                "track_repair",
                                "track_stable",
                                "shape_repair",
                                "field_repair",
                                "field_stable",
                                "repair_fraction",
                                "delta",
                            ],
                            r["stats"],
                        )
                    ),
                )
            )
        timing = [js(q) for q in t.glob("timing?.json")]
        training.append(
            dict(
                plan=a,
                head_sha256=policy(a)["sha256"],
                assignment_digest=plans[a]["assignment_digest"],
                steps=len(values),
                train_loop_s=values[-1]["elapsed"],
                runtime_s=max(v["end"] for v in timing) - min(v["start"] for v in timing)
                if timing
                else "",
                peak_allocated_GiB=max(v["allocated"] for v in timing) / 2**30 if timing else "",
                loss_first200=np.mean([r["loss"] for r in values[:200]]),
                loss_last200=np.mean([r["loss"] for r in values[-200:]]),
                max_gnorm=max(r["gnorm"] for r in values),
                clip_steps=sum(r["gnorm"] > 1 for r in values),
                steps_per_sec=3000 / values[-1]["elapsed"],
            )
        )
    out = O / "analysis"
    out.mkdir(exist_ok=True)
    writecsv(out / "updates.csv", stats)
    writecsv(out / "curves.csv", curves)
    writecsv(out / "training.csv", training)
    np.savez(out / "actual_projection.npz", projected=projections)
    writecsv(
        out / "substitution.csv",
        [
            dict(
                background=i,
                cosine=cosine(
                    ww[2 * i + 1] - ww[2 * i], projections[2 * i + 1] - projections[2 * i]
                ),
            )
            for i in [0, 1]
        ],
    )


if __name__ == "__main__":
    fit()
