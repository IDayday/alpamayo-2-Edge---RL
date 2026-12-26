from jobs import *
from concurrent.futures import ThreadPoolExecutor
import torch
import learn, tracker, edge_server
from research.compatibility.p456.runtime import panel as historical_panel
from research.compatibility.p456.slots import branch_data
from research.compatibility.p19_20.slots import panel_names
from research.compatibility.p27_28.slots import materialize, sampling_seeds

torch.set_num_threads(1)
ts = cases()
book = js(Y / "study/main/library.json")
tune = {(r["owner"], r["name"]): r for r in js(Y / "study/main/tune.json")}
cfg = js(Y / "training/local/design.json")


def state(head, step=None):
    return torch.load(checkpoint(head, step), map_location="cpu", weights_only=True, mmap=True)


def expert():
    net = edge_server.load(os.environ["WE_MODEL"])
    return net.expert


overlay = {}
for b, br in overlay.items():
    for rec, prob in learn.entries(br):
        tune[b, rec["name"]] = rec


def panel(job, keep_rows, book, ts, tune):
    for b in job["branches"].split():
        if b in overlay:
            for r in overlay[b]["decisions"]:
                yield (
                    dict(
                        stage=job["stage"],
                        head=job["head"],
                        step=int(job["step"]),
                        branch=b,
                        row=f"{b}@{r['f']}",
                        frame=r["f"],
                        role=r["role"],
                        prob=r["prob"],
                    ),
                    r,
                )
        else:
            yield from historical_panel(dict(job, branches=b, keep_panel=0), [], book, ts, tune)
    if keep_rows:
        yield from historical_panel(dict(job, branches=""), keep_rows, book, ts, tune)


def feature(name):
    if name.startswith("alternate/"):return torch.load(alternate_path(name.removeprefix("alternate/")),map_location="cpu",mmap=True,weights_only=True)
    if name.startswith("live_"):
        path=O/"live"/(name+".pt")
        if not path.exists():path=OLD2324/"live"/(name+".pt")
        return torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    if name.startswith("mix_"):
        return torch.load(
            OLD789 / "features" / (name + ".pt"), map_location="cpu", mmap=True, weights_only=True
        )
    for base in ("EMBED_CACHE", "LOCAL", "FEATURES"):
        try:
            return torch.load(
                Path(os.environ[base]) / (name + ".pt"),
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
        except FileNotFoundError:
            if base == "FEATURES":
                raise


def sample(key):
    if key.startswith("alt:"):
        row=sample(key[4:]);meta=js(alternate_path(row["name"]).with_suffix(".json"))
        return dict(row,name="alternate/"+row["name"],n=int(meta["n"]))
    if key.startswith("live_"):
        path=O/"live"/(key+".json")
        if not path.exists():path=OLD2324/"live"/(key+".json")
        return js(path)
    branch, f = key.split("@")
    if branch in overlay:
        return next(r for r, _ in learn.entries(overlay[branch]) if r["f"] == int(f))
    seq = (
        [r for r, _ in learn.entries(branch_data(branch, book, ts))]
        if "-" in branch
        else book["keep"][ts[branch]]
    )
    r = next(x for x in seq if int(x["f"]) == int(f))
    z = tune[r["owner"], r["name"]]
    return dict(r, alpha=z["alpha"], base=z["base"])


def length(row):
    if row["name"].startswith("alternate/"):return int(row["n"])
    if row["name"].startswith("live_"):
        return int(row["n"])
    if row["name"].startswith("mix_"):
        return row["n"]
    return js(Y / "features" / (row["name"] + ".json"))["n"]


def bank(records, dim=None):
    dim = dim or max(map(length, records))

    def load(row):
        o = feature(row["name"])
        if dim < o["n"]:
            raise ValueError("Sample exceeds the prescribed attention padding")
        return dict(
            kv=learn.F.pad(o["kv"], (0, 0, 0, dim - o["n"])),
            pos=o["pos"][:, 0],
            vs=o["vs"],
            blocks=o["blocks"],
            native=o["native"][0],
            s=learn.state(o),
            n=torch.tensor(o["n"]),
        )

    result = {}
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(records), 8):
            data = learn.assemble(list(pool.map(load, records[i : i + 8])))
            for k, t in data.items():
                if k not in result:
                    result[k] = t.new_empty(len(records), *t.shape[1:])
                result[k][i : i + len(t)].copy_(t)
    for k in ("ctx", "alpha", "base"):
        result[k] = torch.tensor([x[k] for x in records], device="cuda")
    result["repair"] = torch.tensor([x["role"] == "repair" for x in records], device="cuda")
    return result


def splitloss_parts(h, b, ids):
    u, v = learn.packed(h, b, ids)
    xy, vs = learn.integrate(u, b["s"])
    ref, oldv = learn.integrate(b["native"], b["s"])
    dev = tracker.ctrl_residual(xy, b["ctx"]) - torch.where(
        b["repair"][:, None], 0.0, tracker.ctrl_residual(ref, b["ctx"])
    )
    C = (
        b["alpha"] * learn.F.smooth_l1_loss(dev, torch.zeros_like(dev), beta=1.0, reduction="none")
    ).sum(-1)
    D = (u - b["native"]).square().mean((1, 2))
    V = v.square().mean((1, 2, 3))
    I = learn.F.relu(learn.F.relu(-vs) - learn.F.relu(-oldv)).square().mean(-1)
    P = (xy - ref).norm(dim=-1).mean(1)
    loss = torch.where(
        b["repair"], C + (0.065 * (D + V) + 0.15 * I), C + 0.55 * V + 0.45 * D + 0.05 * P
    )
    return loss, torch.stack([C, D, V, I, P], -1), xy


def details(b, loss, terms, xy):
    with torch.no_grad():
        cmd, speed = tracker.lqr(xy.detach(), b["ctx"])
        return [
            dict(
                loss=l,
                C=c,
                D=d,
                V=v,
                I=i,
                P=p,
                cmd=x,
                speed=s,
                target=ctx[21:31],
                valid=ctx[31:36],
                target_speed=ctx[36:41],
                alpha=a,
            )
            for l, (c, d, v, i, p), x, s, ctx, a in zip(
                loss.detach().tolist(),
                terms.tolist(),
                cmd.tolist(),
                speed.tolist(),
                b["ctx"].tolist(),
                b["alpha"].tolist(),
            )
        ]


def splitloss(h,b,ids):
    loss,terms,xy=splitloss_parts(h,b,ids)
    return loss,terms.detach(),xy
