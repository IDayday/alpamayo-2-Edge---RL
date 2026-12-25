from cache import *


@torch.no_grad()
def main():
    authorize()
    h = expert().eval()
    stage = sys.argv[1]
    jobs = rows(stage + "_dense")
    keep = rows("keep")
    previous = None
    for index in map(int, sys.argv[2:]):
        j = jobs[index]
        d = O / "dense" / stage / str(index)
        with claim(d):
            if complete(d):
                continue
            mark(d, j, "dense_" + j["step"], "running", 0, 1)
            pairs = list(panel(j, keep, book, ts, tune))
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
