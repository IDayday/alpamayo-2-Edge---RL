from partitions import *
import torch.distributed as dist
from contextlib import contextmanager
import datetime


def init():
    global rank, h, m, jobs, old, refs, base, baseline, tri, obs
    monitor()
    validate()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=6))
    assert rank == dist.get_rank() and dist.get_world_size() == 2
    seed(241225)
    net, h, m = model()
    base = m.master.detach().clone()
    tri, _, _ = context()
    jobs = alljobs()
    old = rowkeys()
    obs = csvs(AUD / "probes.csv")
    refs = defaultdict(list)
    for r in obs:
        refs[r["branch"]].append(r["row"])
    baseline = sha(AUD / "schedule_lock.json")


def seed(i):
    random.seed(i)
    np.random.seed(i)
    torch.manual_seed(i)


def rng():
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
        np.random.get_state(),
        random.getstate(),
    )


def reset(x):
    torch.set_rng_state(x[0])
    torch.cuda.set_rng_state(x[1])
    np.random.set_state(x[2])
    random.setstate(x[3])


@contextmanager
def observe():
    x = rng()
    mode = h.training
    h.eval()
    try:
        yield
    finally:
        h.train(mode)
        reset(x)


def bank(runs, extra):
    global state, address
    state = None
    names = {r["row"] for a in runs for r in jobs[a] if int(r["rank"]) == rank}
    names.update(k for b in extra for k in refs[b])
    address = {n: i for i, n in enumerate(sorted(names))}
    torch.cuda.empty_cache()
    state = learn.build_bank([enrich(old[n]) for n in address])
    dist.barrier()


def take(keys):
    z = torch.tensor([address[k] for k in keys], device="cuda")
    return {k: t.index_select(0, z) for k, t in state.items()}


def probe(run, bs, step):
    with observe(), torch.no_grad():
        keys = [(b, y) for b in bs for y in refs[b]]
        out = []
        for i in range(0, len(keys), 4):
            items = keys[i : i + 4]
            b = take([y for _, y in items])
            readings = details(b, *splitloss(h, b, learn.denoising_ids(4, 2)))
            for (u, key), x in zip(items, readings):
                out.append(dict(run=run, step=step, branch=u, row=key, phase=2, **x))
        return out


def backward(run, i):
    seq = jobs[run][i * 8 + 4 * rank : i * 8 + 4 * (rank + 1)]
    k = int(seq[0]["k"])
    assert all(int(x["k"]) == k for x in seq)
    b = take([x["row"] for x in seq])
    active = torch.tensor([int(x["active"]) for x in seq], device="cuda", dtype=torch.float)
    ids = learn.denoising_ids(4, k)
    losses, z, xy = splitloss(h, b, ids)
    if i == 0:
        with torch.no_grad():
            ref = learn.step_loss(h, b, ids, cfg)[0]
            torch.testing.assert_close(losses.detach().mean(), ref)
    loss = (losses * active).mean()
    loss.backward()
    g = grad(m)
    dist.all_reduce(g)
    g.mul_(0.5)
    mat = torch.cat([losses.detach()[:, None], z, active[:, None]], dim=1)
    both = torch.empty(8, 7, device="cuda")
    dist.all_gather_into_tensor(both, mat.contiguous())
    m.master.grad = g
    norm = torch.nn.utils.clip_grad_norm_([m.master], 1.0, error_if_nonfinite=True)
    return k, norm, both


def put_state(d, k):
    z = dict(
        master=m.master.detach(),
        optimizer=m.opt.state_dict(),
        rng=rng(),
        cursor=k,
        schedule=baseline,
        rank=rank,
        partition=jobs["warm"][rank * 4 :][:4],
        lr=learn.rate(k, cfg),
    )
    save(d / f"state{rank}.pt", z)


def restore(d):
    global m
    r = torch.load(d / f"state{rank}.pt", map_location="cpu", weights_only=False)
    assert r["cursor"] == 100 and r["schedule"] == baseline and r["rank"] == rank
    m.master.data.copy_(r["master"])
    m.publish()
    m.opt.load_state_dict(r["optimizer"])
    assert int(m.opt.state[m.master]["step"]) == 100
    reset(r["rng"])


def snapshot(d, run, k):
    if rank == 0:
        f = d / "head.pt"
        snap = {n: p.cpu() for n, p in h.state_dict().items()}
        assert len(snap) == 237 and sum(p.numel() for p in snap.values()) == 198769666
        save(f, snap)
        atomic(
            d / "policy.json",
            dict(
                snapshot=str(f),
                sha256=sha(f),
                version=k,
                updates=k,
                source=M["sha256"],
                seed=0,
                study=baseline,
                arm=run,
                params=35396098,
            ),
        )


def already(d):
    if (d / "complete.json").exists():
        v = js(d / "complete.json")
        assert v["schedule"] == baseline and all(sha(d / n) == s for n, s in v["files"].items())
        return True
    return False


def done(d, run):
    dist.barrier()
    if rank == 0:
        assert len(lines(d / "steps.jsonl")) == 100
        atomic(
            d / "complete.json",
            dict(
                run=run,
                schedule=baseline,
                files=hashes([p for p in d.iterdir() if p.suffix in (".jsonl", ".json", ".pt")]),
                utc=time.time(),
            ),
        )
    dist.barrier()


def train(run, section):
    global m
    d = O / "heads" / run
    if already(d):
        return
    if rank == 0:
        d.mkdir(exist_ok=True, parents=True)
    dist.barrier()
    if run == "warm":
        seed(241225)
    elif section == 2:
        restore(O / "heads/warm")
    else:
        seed(int(run.split("_")[1]))
        m.master.data.copy_(base)
        m.publish()
        m = learn.Master(h, 5)
        assert torch.equal(m.master, base) and not m.opt.state
    h.train()
    bs = selected() + keep if run == "warm" else list(triple(tri[run.split("_")[0]])) + keep
    moments = (100,) if run == "warm" else (1, 10, 100) if section == 2 else (0, 10, 50, 100)
    if rank == 0:
        log = (d / "steps.jsonl").open("x", buffering=1)
        probes = (d / "probes.jsonl").open("x", buffering=1)

    def record(i):
        if rank == 0 and i in moments:
            for row in probe(run, bs, i):
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=probes)

    record(0)
    t = clock()
    before = m.master.detach().clone()
    for i in range(100):
        if i % 5 == 0:
            monitor(d, P2 if section == 2 else P3)
        k, norm, both = backward(run, i)
        rate = learn.rate(k, cfg)
        m.opt.param_groups[0]["lr"] = rate
        m.opt.step()
        m.opt.zero_grad(set_to_none=True)
        m.publish()
        delta = (m.master - before).norm()
        before.copy_(m.master)
        assert int(m.opt.state[m.master]["step"]) == k
        if rank == 0:
            g = norm.item()
            rec = dict(
                run=run,
                step=i + 1,
                k=k,
                rate=rate,
                gnorm=g,
                clip=min(1.0, 1.0 / (g + 1e-6)),
                update=delta.item(),
                loss=(both[:, 0] * both[:, -1]).mean().item(),
                active=int(both[:, -1].sum()),
                denom=8,
                slots=both.tolist(),
                elapsed=clock() - t,
            )
            print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=log)
        record(i + 1)
        if (i + 1) % 25 == 0 and rank == 0:
            print(run, i + 1, "elapsed", round(clock() - t, 1), flush=True)
    dist.barrier()
    if rank == 0:
        log.close()
        probes.close()
    digest = rawhash(m.master.detach().cpu().numpy())
    ranks = [None] * 2
    dist.all_gather_object(ranks, digest)
    assert ranks[0] == ranks[1]
    if run == "warm":
        put_state(d, k)
    snapshot(d, run, k)
    if rank == 0:
        atomic(d / "ranks.json", dict(master=ranks, step=k, peak=torch.cuda.max_memory_allocated()))
    done(d, run)


def prelock():
    dest = P2 / "prelock.json"
    if dest.exists():
        z = js(dest)
        assert z["schedule"] == baseline and all(sha(P2 / k) == v for k, v in z["files"].items())
        return
    warm = O / "heads/warm"
    restore(warm)
    bs = selected() + keep
    records = []
    vectors = []
    with observe():
        if rank == 0:
            for b in bs:
                monitor(P2)
                g, raw = gradmean(h, m, [(old[y], ids4(2)) for y in refs[b]])
                vectors.append(g)
                records.append(dict(branch=b, rows=raw))
            emit(P2 / "pre_probes.jsonl", records)
            X = torch.stack(vectors)
            del vectors
            torch.backends.cuda.matmul.allow_tf32 = False
            mat = sum((v @ v.T).double() for v in X.split(131072, dim=1))
            np.savez(P2 / "warm_gram.npz", branch=bs, gram=mat.cpu().numpy())
        dist.barrier()
        offline = []
        for job in csvs(O / "locked/p2.csv"):
            run = jobid(job)
            monitor(P2)
            k, n, both = backward(run, 0)
            assert k == 101
            if rank == 0:
                s = m.opt.state[m.master]
                a = s["exp_avg"]
                v = s["exp_avg_sq"]
                b1, b2 = m.opt.param_groups[0]["betas"]
                eps = m.opt.param_groups[0]["eps"]
                grad0 = m.master.grad
                mom = a.lerp(grad0, 1 - b1)
                var = v * b2 + (1 - b2) * grad0.square()
                step = (
                    -learn.rate(k, cfg)
                    / (1 - b1**k)
                    * mom
                    / (var.sqrt() / ((1 - b2**k) ** 0.5) + eps)
                )
                inc = (m.master.detach() + step) - m.master.detach()
                val = torch.stack([grad0, inc])
                cross = sum(
                    (x @ y.T).double() for x, y in zip(X.split(131072, 1), val.split(131072, 1))
                )
                offline.append(
                    dict(
                        run=run,
                        gnorm=n.item(),
                        lr=learn.rate(k, cfg),
                        delta=inc.norm().item(),
                        probe=bs,
                        grad_delta=cross.tolist(),
                        unreduced=both.tolist(),
                    )
                )
            m.opt.zero_grad(set_to_none=True)
        assert int(m.opt.state[m.master]["step"]) == 100
        if rank == 0:
            emit(P2 / "planned.jsonl", offline)
            lockset = [
                P2 / k
                for k in (
                    "warm_gram.npz",
                    "pre_probes.jsonl",
                    "planned.jsonl",
                    "background.csv",
                    "inject.csv",
                )
            ]
            atomic(
                dest,
                dict(
                    schedule=baseline,
                    files=hashes(lockset),
                    warm=sha(warm / "complete.json"),
                    time=time.time(),
                ),
            )
            dest.chmod(0o400)
    dist.barrier()


def main():
    init()
    if sys.argv[1] == "p2":
        runs = ["warm"] + [jobid(x) for x in csvs(O / "locked/p2.csv")]
        bank(runs, selected() + keep)
        train("warm", 2)
        prelock()
        for n in runs[1:]:
            train(n, 2)
    else:
        assert all(already(O / "heads" / a) for a in jobs if "_122224" not in a)
        for s in plan.SEEDS:
            for group in tri:
                runs = [
                    r["head"]
                    for r in csvs(O / "locked/train.csv")
                    if int(r["seed"]) == s and r["group"] == group
                ]
                if all(already(O / "heads" / a) for a in runs):
                    continue
                bank(runs, list(triple(tri[group])) + keep)
                for n in runs:
                    train(n, 3)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
