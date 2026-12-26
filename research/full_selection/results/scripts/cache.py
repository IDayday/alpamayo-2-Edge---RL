from jobs import *
from concurrent.futures import ThreadPoolExecutor
import torch
import native_modules
import learn, tracker, edge_server
from research.compatibility.p456.runtime import panel as historical_panel
from research.compatibility.p456.slots import branch_data
from research.compatibility.p19_20.slots import panel_names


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
    try:return torch.load(O/'features'/(name+'.pt'),map_location='cpu',mmap=True,weights_only=True)
    except FileNotFoundError:pass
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


def length(row):return js(Y/'features'/(row['name']+'.json'))['n']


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
    targets=[r.get('xy',[])[:40] for r in records]
    result['xy']=torch.tensor([v+[[0.,0.]]*(40-len(v)) for v in targets],device='cuda')
    result['valid']=torch.tensor([[True]*len(v)+[False]*(40-len(v)) for v in targets],device='cuda')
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
