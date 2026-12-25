"""Record exact attached supervision, one row per referenced feature and branch."""

from partitions import *


def emit_inputs():
    validate()
    rr = rowkeys()
    features = {**info(), **js(O / "background.json")}
    seen = {r["row"] for x in alljobs().values() for r in x}
    seen.update(v["row"] for v in csvs(AUD / "probes.csv"))
    seen.update(z["row"] for r in lines(P1 / "measurements.jsonl") for z in r["rows"])
    seen.update(idx(data(b)["decisions"][0]) for b in core)

    def item(key):
        r = rr[key]
        a = enrich(r)
        n = path(a["name"])
        t = tune[r["owner"], r["name"]]
        f = torch.load(n, weights_only=True, map_location="cpu", mmap=True)
        assert f["frame"] == r["f"] and f["n"] == features[r["name"]]["length"]
        assert f["xs"].shape[0] == f["blocks"].shape[0] == f["vs"].shape[0] == 10
        return dict(
            row=key,
            role=r["role"],
            frame=r["f"],
            feature=features[r["name"]]["feature"],
            prob=t["prob"],
            alpha=a["alpha"],
            base=a["base"],
            initial=signature(a["ctx"][:5]),
            control_states=signature(a["ctx"][1:21]),
            valid=a["ctx"][31:36],
            cmd=a["ctx"][21:31],
            speed=a["ctx"][36:41],
            seed=a["f"],
            noise=rawhash(f["xs"][0].float().numpy()),
            denoise=rawhash(f["xs"].float().numpy()),
            hidden=rawhash(f["blocks"].float().numpy()),
            native=rawhash(f["native"].float().numpy()),
        )

    with ThreadPoolExecutor(6) as pool:
        raw = list(pool.map(item, sorted(seen)))
    emit(AUD / "targets.jsonl", raw)
    find = {r["row"]: r for r in raw}
    first = {r["branch"]: r for r in csvs(P1 / "entry.csv")}
    both = []
    for row in csvs(P1 / "paired_entry.csv"):
        a, b = [row["case"] + "-" + row[k] for k in ("x", "y")]
        r, s = [find[idx(data(x)["decisions"][0])] for x in (a, b)]
        inputs = {
            k: int(first[a][k] == first[b][k])
            for k in (
                "frame",
                "sensor",
                "history",
                "condition",
                "entry_control",
                "mask",
                "noise",
                "feature",
                "rgb",
            )
        }
        inputs.update(
            hidden=int(r["hidden"] == s["hidden"]), denoise=int(r["denoise"] == s["denoise"])
        )
        active = [j for j in range(5) if r["valid"][j] and s["valid"][j]]
        mismatch = [
            j
            for j in active
            if (r["cmd"][2 * j : 2 * j + 2], r["speed"][j])
            != (s["cmd"][2 * j : 2 * j + 2], s["speed"][j])
        ]
        both.append(
            dict(
                x=a,
                y=b,
                **inputs,
                controller_stack_equal=row["control"],
                changed_valid_ticks=" ".join(map(str, mismatch)),
                same_current_input_different_target=int(all(inputs.values()) and bool(mismatch)),
            )
        )
    writecsv(P1 / "entry_current.csv", both)
    print("verified target rows", len(raw))


if __name__ == "__main__":
    emit_inputs()
