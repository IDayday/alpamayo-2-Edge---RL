from cache import *


@torch.no_grad()
def main():
    authorize()
    h = expert().eval()
    stage = sys.argv[1]
    jobs = rows("dense")
    keep = rows("keep")
    previous = None
    for index in map(int, sys.argv[2:]):
        j = dict(jobs[index])
        j["branches"]=" ".join(panel_names(j["bank"],book,ts))
        d = O / "dense" / stage / str(index)
        with claim(d):
            if alias(spec(j['head'])['run']):
                write(d/'reuse.json',dict(head=j['head'],source_run=resolve_run(spec(j['head'])['run']),reason=alias(spec(j['head'])['run'])['reason']))
                mark(d,j,'dense','referenced',0,0)
                continue
            if blocked(j["head"]):
                mark(d,j,"dense","blocked",0,0)
                continue
            if complete(d):
                continue
            mark(d, j, "dense_" + j["step"], "running", 0, 1)
            pairs = list(panel(j, keep if int(j["keep_panel"]) else [], book, ts, tune))
            if j["head"] == "root":
                historical = read(OLD1314 / "plan/dense.csv")
                reused = {
                    b
                    for row in historical
                    if row["head"] == "root"
                    for b in row["branches"].split()
                }
                pairs = [(meta, r) for meta, r in pairs if meta["branch"] not in reused]
                savecsv(
                    d / "reuse.csv",
                    [
                        dict(
                            task=index,
                            branch=b,
                            head="root",
                            step=0,
                            origin="p13_14/results/P14a/dense.jsonl.gz",
                            phases=j["phases"],
                        )
                        for b in j["branches"].split()
                        if b in reused
                    ],
                )
            while source(j["head"]) == "new" and not checkpoint(j["head"], int(j["step"])).exists():
                guard(d)
                time.sleep(3)
            h.load_state_dict(state(j["head"], int(j["step"])))
            key = (j["branches"], j["keep_panel"])
            if previous != key:
                if previous is not None:
                    del data
                data = bank([r for _, r in pairs])
                previous = key
            dest = d / "data.jsonl"
            with dest.open("a", buffering=1) as log:
                for phase in map(int, j["phases"].split()):
                    guard(d)
                    if (d / f"{phase}.jsonl").exists():
                        continue
                    ids = learn.denoising_ids(4, phase)
                    raw = ids.tolist()
                    with (d / "part").open("w") as f:
                        for i in range(0, len(pairs), 4):
                            b = {k: t[i : i + 4] for k, t in data.items()}
                            obs = details(b, *splitloss(h, b, ids))
                            for (meta, _), z in zip(pairs[i : i + 4], obs):
                                print(
                                    json.dumps(
                                        dict(**meta, phase=phase, ids=raw, **z), allow_nan=False
                                    ),
                                    file=f,
                                )
                    (d / "part").replace(d / f"{phase}.jsonl")
                    print(phase, file=log)
            mark(d, j, "dense_" + j["step"], "done", 10, 1)
            print("dense", index, j["head"], j["step"], flush=True)


if __name__ == "__main__":
    main()
