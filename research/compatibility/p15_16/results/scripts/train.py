"""Two ranks per order. Within each order keep identical K and padding across arms."""

from cache import *
import random, numpy as np
import torch.distributed as dist
from contextlib import nullcontext


def save(path, item):
    tmp = path.with_suffix(".part")
    torch.save(item, tmp)
    tmp.replace(path)


def fit(job, slots):
    head = job["head"]
    d = O / "train" / head
    with claim(d) if rank == 0 else nullcontext():
        dist.barrier()
        if complete(d):
            return
        train_one(job, slots, d)


def train_one(job, slots, d):
    dist.all_gather_object(dims, actual_pad[job["head"]])
    seed = int(job["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    h.load_state_dict(root)
    m = learn.Master(h, 5)
    h.train()
    start = 0
    log = []
    if (d / "resume.pt").exists():
        saved = torch.load(d / "resume.pt", map_location="cpu", weights_only=False)
        start = saved["step"]
        log = saved["log"]
        m.master.data.copy_(saved["master"])
        m.publish()
        m.opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
    if not rank:
        mark(d, job, "train", "running", start, 2)
        with (d / "slots.csv").open("w") as fp:
            w = csv.DictWriter(
                fp, fieldnames=[*slots[0], "pad_length", "padding_ref", "original_padding"]
            )
            w.writeheader()
            for s in slots:
                w.writerow(
                    dict(
                        s,
                        pad_length=dims[int(s["rank"])],
                        padding_ref=job["padding_ref"],
                        original_padding=all_original_pad[job["head"]][int(s["rank"])],
                    )
                )
    dist.barrier()
    begin = time.time()
    before = m.master.detach().clone()
    for i in range(start, 100):
        if i % 5 == 0:
            guard(d)
        seq = slots[i * 8 + rank * 4 : i * 8 + rank * 4 + 4]
        k = int(seq[0]["k"])
        ix = torch.tensor([addr[s["row"]] for s in seq], device="cuda")
        b = {key: t.index_select(0, ix) for key, t in data.items()}
        b["kv"] = b["kv"][..., : actual_pad[job["head"]], :]
        active = torch.tensor([int(s["active"]) for s in seq], device="cuda", dtype=torch.float32)
        ids = learn.denoising_ids(4, k)
        loss, terms, _ = splitloss(h, b, ids)
        (loss * active).mean().backward()
        g = torch.cat([p.grad.detach().flatten() for p in m.ps]).float()
        for p in m.ps:
            p.grad = None
        dist.all_reduce(g)
        m.master.grad = g.mul_(0.5)
        both = torch.empty((8, 7), device="cuda")
        dist.all_gather_into_tensor(
            both, torch.cat([loss.detach()[:, None], terms, active[:, None]], 1)
        )
        norm = torch.nn.utils.clip_grad_norm_([m.master], 1.0, error_if_nonfinite=True)
        rate = learn.rate(k, cfg)
        m.opt.param_groups[0]["lr"] = rate
        m.opt.step()
        m.opt.zero_grad(set_to_none=True)
        m.publish()
        delta = (m.master - before).norm()
        before.copy_(m.master)
        if not rank:
            gn = norm.item()
            log.append(
                dict(
                    run=job["head"],
                    seed=seed,
                    step=k,
                    rate=rate,
                    gnorm=gn,
                    clip=min(1.0, 1.0 / (gn + 1e-6)),
                    update=delta.item(),
                    ids=ids.tolist(),
                    loss=(both[:, 0] * both[:, -1]).mean().item(),
                    active=int(both[:, -1].sum()),
                    denom=8,
                    slots=both.tolist(),
                    elapsed=time.time() - begin,
                )
            )
            if k % 10 == 0:
                write(d / "log.json", log)
                mark(d, job, "train", "running", k, 2)
                print(job["head"], k, flush=True)
            if k in (50, 100):
                save(d / f"{k}.pt", {name: p.cpu() for name, p in h.state_dict().items()})
                save(
                    d / "resume.pt",
                    dict(
                        step=k,
                        master=m.master.detach(),
                        opt=m.opt.state_dict(),
                        log=log,
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                )
        if k in (50, 100):
            dist.barrier()
    if not rank:
        mark(d, job, "train", "done", 100, 2)
    dist.barrier()


if __name__ == "__main__":
    authorize()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    stage, group, order, part, stride = sys.argv[1:]
    if stage == "P16b" and not (O / "P16a/frozen.json").exists():
        raise RuntimeError("P16a predictions not frozen")
    jobs = [
        j
        for j in rows("train")
        if j["stage"] == stage and j["group"] == group and j["seed"] == order
    ]
    schedules = [
        materialize(j, book, ts, learn.entries, rows("retain"), rows("order")) for j in jobs
    ]
    keys = [
        sorted({s["row"] for seq in schedules for s in seq if int(s["rank"]) == r}) for r in (0, 1)
    ]
    all_original_pad = {}
    actual_pad = {}
    for j in jobs:
        ref = read(OLD1314 / "train" / j["padding_ref"] / "slots.csv")
        all_original_pad[j["head"]] = [
            int(next(s for s in ref if int(s["rank"]) == r)["pad_length"]) for r in (0, 1)
        ]
        actual_pad[j["head"]] = all_original_pad[j["head"]][rank]
    need = max(length(sample(k)) for k in keys[rank])
    if stage == "P16b":
        expanded = max(need, *actual_pad.values())
        actual_pad = {h: expanded for h in actual_pad}
    dim = max(need, *actual_pad.values())
    dims = [None, None]
    dist.all_gather_object(dims, dim)
    h = expert()
    root = state("root")
    addr = {k: i for i, k in enumerate(keys[rank])}
    data = bank([sample(k) for k in addr], dim)
    for job, slots in list(zip(jobs, schedules))[int(part) :: int(stride)]:
        fit(job, slots)
    dist.destroy_process_group()
