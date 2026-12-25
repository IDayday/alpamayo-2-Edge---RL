from pilot import *
import stage, tracker

stage.local = path
os.environ["RC_LOCAL"] = "1"


def model():
    net = learn.load_head()
    h = net.expert
    m = learn.Master(h, 5)
    assert m.master.numel() == 35396098
    assert not any(p.requires_grad for p in net.parameters() if id(p) not in set(map(id, m.ps)))
    return net, h, m


def splits(h, m):
    ix = 0
    d = {}
    for k, z in h.named_parameters():
        if not z.requires_grad:
            continue
        part = (
            "out"
            if "action_out_proj" in k
            else "layer" + k.split(".")[2]
            if "layers." in k
            else "norm"
        )
        d[part] = [d.get(part, [ix])[0], ix + z.numel()]
        ix += z.numel()
    assert len(d) == 7 and ix == m.master.numel()
    return d


def batch(rows, dim=None):
    v = [enrich(r) for r in rows]
    dim = dim or max(info()[r["name"]]["length"] for r in rows)
    b = learn.assemble([learn.read(r["name"], dim) for r in rows])
    for key in ["ctx", "alpha", "base"]:
        b[key] = torch.tensor([x[key] for x in v], device="cuda")
    b["repair"] = torch.tensor([r["role"] == "repair" for r in rows], device="cuda")
    return b


@lru_cache(None)
def info():
    return js(O / "features.json")


def splitloss(h, b, ids):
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
    return loss, torch.stack([C, D, V, I, P], -1).detach(), xy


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


def grad(m):
    g = torch.cat([p.grad.detach().flatten() for p in m.ps]).float()
    for p in m.ps:
        p.grad = None
    return g


def ids4(k):
    return [(10 * j // 4 + k) % 10 for j in range(4)]


def gradmean(h, m, samples):
    g = torch.zeros_like(m.master)
    records = []
    for r, ids in samples:
        b = batch([r])
        loss, terms, xy = splitloss(h, b, torch.tensor(ids, device="cuda"))
        loss.sum().backward()
        z = grad(m)
        g.add_(z)
        records.append(
            dict(
                row=idx(r),
                phase=ids,
                grad_sq=z.double().square().sum().item(),
                **details(b, loss, terms, xy)[0],
            )
        )
    g.div_(len(samples))
    assert torch.isfinite(g).all()
    return g, records


def samples(b):
    return [(select(b, (i + 0.5) / 4), ids4(k)) for i, k in enumerate((1, 4, 7, 10))]


def measure(h, m, tag, b, seq):
    d = O / "grad" / tag
    d.mkdir(exist_ok=True, parents=True)
    f = d / (b + ".npy")
    r = d / (b + ".json")
    key = signature([sha(AUD / "p1_lock.json"), tag, b, [(idx(row), ids) for row, ids in seq]])
    if r.exists():
        a = js(r)
        assert a["sha"] == sha(f) and a["key"] == key
        return
    g, rec = gradmean(h, m, seq)
    a = g.detach().cpu().numpy()
    tmp = f.with_suffix(".part")
    with tmp.open("wb") as fp:
        np.save(fp, a)
    tmp.replace(f)
    atomic(r, dict(branch=b, mode=tag, rows=rec, sha=sha(f), key=key))


def main():
    monitor(P1)
    verify_inputs()
    assert (
        hashes([O / "code" / x for x in js(AUD / "p1_lock.json")["files"]])
        == js(AUD / "p1_lock.json")["files"]
    )
    torch.manual_seed(241225)
    net, h, m = model()
    if sys.argv[1] == "core":
        atomic(P1 / "layers.json", splits(h, m))
        for j, b in enumerate([*core, *keep]):
            monitor(P1)
            measure(h, m, "root", b, samples(b))
            if b in keep or j == 0:
                measure(h, m, "replicate", b, samples(b))
            print(j, b, "ok", flush=True)
    else:
        seal(O / "locked")
        for a in ("G00_100", "G00_500", "root"):
            f = refheads()[a]
            assert sha(Path(f["path"])) == f["sha"]
            h.load_state_dict(
                torch.load(f["path"], map_location="cpu", weights_only=True, mmap=True)
            )
            for b in selected():
                monitor(P1)
                if a != "root":
                    measure(h, m, a, b, samples(b))
                for name, ids in bands.items():
                    for locname, rs in [
                        ("entry", [data(b)["decisions"][0]]),
                        ("suffix", [z for z, _ in samples(b)]),
                    ]:
                        measure(h, m, a + "_" + locname + "_" + name, b, [(r, ids) for r in rs])
                if data(b)["before"]:
                    measure(h, m, a + "_before", b, [(data(b)["before"][-1], ids4(1))])
                print(a, b, "ok", flush=True)


def selected():
    return [b for r in csvs(O / "locked/triples.csv") for b in triple(r)]


def triple(r):
    return (r["a"] + "-" + r["ia"], r["b"] + "-" + r["ib"], r["b"] + "-" + r["ibp"])


bands = dict(high=[0, 1, 2, 3], mid=[4, 5, 6], low=[7, 8, 9])
if __name__ == "__main__":
    main()
