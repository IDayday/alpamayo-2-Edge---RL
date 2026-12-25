"""Collect frozen RC102 inputs on the new part of the admitted programs."""

from cache import *
from predict456 import native_predict
from research.reference.supervision import response_rows
import numpy as np
import math

DEPTH = 5


def boot():
    os.environ["NAVSAFE_EVAL_SEED"] = "0"
    m = edge_server.load(os.environ["WE_MODEL"])
    m.expert.load_state_dict(state("root"))
    raw = m._sample_actions

    def collect(cache, n, pos, mask, *args, **kw):
        m.h.update(n=n, pos=pos, mask=mask)
        v = raw(cache, n, pos, mask, *args, **kw)
        m.h["native"] = v
        m.h["kv"] = torch.stack(
            [torch.stack([l.keys[0, :, :n], l.values[0, :, :n]]) for l in cache.layers[-DEPTH:]]
        )
        return v

    m._sample_actions = collect

    def before(mod, args):
        m.h["blocks"].append(args[0])

    def after(mod, args, out):
        m.h["out"].append(args[0])
        m.h["vs"].append(out.reshape(1, 64, 2))

    m.expert.expert.layers[-DEPTH].register_forward_pre_hook(before)
    m.expert.action_out_proj.register_forward_hook(after)
    return m


@torch.inference_mode()
def encode(m, p, path):
    a = js(p)
    m.h = dict(blocks=[], out=[], vs=[])
    native_predict(m, a)
    pack = edge_server.pack(a)
    h = m.h
    for k in ["blocks", "out", "vs"]:
        h[k] = torch.cat(h[k], 0)
    states = [pack[k].cuda() for k in ["ego_history_xyz", "ego_history_rot"]]
    item = {k: h[k].cpu().contiguous() for k in ["kv", "blocks", "vs", "pos"]}
    item["kv"] = item["kv"].bfloat16()
    stat = m.expert.action_space.estimate_t0_states(*states)
    item.update(
        n=int(h["n"]),
        frame=a["frame"],
        native=h["native"].reshape(1, 64, 2).float().cpu(),
        feat=h["out"].float().mean(0).cpu(),
        t0={k: v.cpu() for k, v in stat.items()},
    )
    tmp = path.with_suffix(".tmp")
    torch.save(item, tmp)
    tmp.replace(path)


def context(ticks, f):
    t = [ticks[k] for k in range(f, f + 5)]
    h = t[0]["heading"]
    c, s = math.cos(h), math.sin(h)
    xy = (np.array([r["position"] for r in t]) - t[0]["position"]) @ np.array([[c, -s], [s, c]])
    obs = np.column_stack([xy, [r["heading"] - h for r in t], [r["speed"] for r in t]])
    return (
        [t[0]["angle"]]
        + obs.ravel().tolist()
        + sum((r["action"][:2] for r in t), [])
        + [1] * 5
        + [r["control"]["target_speed_mps"] for r in t]
    )


def build(j):
    authorize()
    b = j["branch"]
    old = branch_data("c065-14", book, ts)
    d = O / "features" / b
    with claim(d):
        if complete(d):
            return
        mark(d, j, "encode", "running", 0, 1)
        ticks = {r["frame"]: r for r in js(O / "P8" / b / "ticks.json")}
        br = dict(key=b, before=[dict(r, owner=b) for r in old["before"]], decisions=[])
        model = None
        for f in j["frames"]:
            guard()
            if f == 148:
                name = old["decisions"][0]["name"]
            else:
                if f == 153:
                    src = O / "proposers" / j["source"]
                    name = f"mix_{j['source']}/{f}"
                else:
                    src = O / "sensors" / b
                    name = f"{b}/{f}"
                path = O / "features" / (name + ".pt")
                with claim(path.parent / str(f)):
                    if not path.exists():
                        if model is None:
                            model = boot()
                        while not (src / f"{f}.json").exists():
                            guard()
                            if (O / "logs/cam8.rc").exists() and not (src / f"{f}.json").exists():
                                raise RuntimeError("capture stopped")
                            time.sleep(2)
                        encode(model, src / f"{f}.json", path)
            br["decisions"].append(
                dict(owner=b, name=name, f=f, role="repair", delta=f - 148, ctx=context(ticks, f))
            )
            print(b, f, flush=True)
        V = torch.load(Y / "study/main/Q192.pt", map_location="cpu", weights_only=True, mmap=True)[
            "C"
        ].double()
        X = []
        y = []
        for r, p in learn.entries(br):
            o = feature(r["name"])
            A, target, alpha, base, reliability = response_rows(
                o["native"],
                o["feat"][None],
                learn.state(o)[None],
                torch.tensor([r["ctx"]], dtype=torch.float64),
                torch.tensor([r["role"] == "repair"]),
                torch.tensor([p], dtype=torch.float64),
            )
            r.update(
                prob=p,
                n=int(o["n"]),
                alpha=(alpha[0] / p).tolist(),
                base=base[0].tolist(),
                target=target[0].tolist(),
                reliability=reliability[0].tolist(),
            )
            weight = alpha[0].double().sqrt()
            X.append((A[0].double() * weight[:, None]) @ V)
            y.append(target[0].double() * weight)
        X = torch.cat(X)
        y = torch.cat(y)
        (O / "matrix").mkdir(exist_ok=True)
        np.savez(O / "matrix" / (b + ".npz"), H=X.T @ X, q=X.T @ y, c=y @ y)
        write(d / "branch.json", br)
        mark(d, j, "encode", "done", len(br["decisions"]), 1)


if __name__ == "__main__":
    build(js(O / "camera.json")[int(sys.argv[1])])
