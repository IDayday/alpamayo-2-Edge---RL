"""Repackage only predeclared paired inputs. Seal outputs before invoking response/assess."""

from common15 import *
import numpy as np, torch
from research.h2h3 import drift

B = O / "B"


def seal(d):
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SEALED.json")
    freeze = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        inputs_sha=sha(O / "LOCK"),
        sha256={str(p.relative_to(d)): sha(p) for p in files},
    )
    if (d / "SEALED.json").exists():
        assert js(d / "SEALED.json")["sha256"] == freeze["sha256"]
    else:
        dump(d / "SEALED.json", freeze)
    for p in files + [d / "SEALED.json"]:
        p.chmod(0o440)


def head_hash(name):
    heads = js(B / "heads.json")
    if name in heads:
        return heads[name]["sha"]
    a, k, layer = name.split("_")

    def get(label):
        h = heads[label]
        assert sha(Path(h["path"])) == h["sha"]
        return torch.load(h["path"], map_location="cpu", weights_only=True, mmap=True)

    state = get("root")
    sub = {
        k: t
        for k, t in get(a + "_" + k).items()
        if (
            k.startswith("action_out_proj.")
            if layer == "out"
            else k.startswith(
                ("expert.norm.", *["expert.layers." + str(i) + "." for i in range(23, 28)])
            )
        )
    }
    assert len(sub) == (2 if layer == "out" else 41)
    state.update(sub)
    h = hashlib.sha256()
    for k, t in sorted(state.items()):
        h.update(str((k, list(t.shape), t.dtype)).encode())
        h.update(t.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def pack(panel, K):
    dest = B / f"{panel}_K{K}"
    if (dest / "SEALED.json").exists():
        seal(dest)
        return dest
    dest.mkdir(exist_ok=True)
    rows = [json.loads(x) for x in (H / "inputs/rows.jsonl").open()]
    rows = sorted(
        [
            r
            for r in rows
            if r["pilot"]
            and (r["split"] == "audit32" or (panel == "expanded" and r["split"] == "audit_rest"))
        ],
        key=lambda r: (r["scene"], r["frame"]),
    )
    assert len(rows) == (64 if panel == "audit32" else 368)
    samples = []
    metadata = []
    noise = None
    for r in rows:
        p = B / "samples" / f"{r['scene']}_{r['frame']}.npz"
        with np.load(p) as z:
            assert (
                str(z["row"]) == signature(r)
                and np.array_equal(z["mask"], r["ctx"][31:36])
                and list(z["seeds"]) == list(range(62001, 62017))
            )
            if noise is None:
                noise = z["noise"]
            assert np.array_equal(noise, z["noise"])
            samples.append(
                {
                    a: x[:K]
                    for a, x, n in zip(z["names"], z["cmd"], z["counts"], strict=True)
                    if n >= K
                }
            )
            metadata.append(
                dict(
                    case=r["scene"],
                    frame=r["frame"],
                    image=r["expected"],
                    row_hash=signature(r),
                    text=str(z["text"]),
                    sha256=sha(p),
                )
            )
    writecsv(dest / "probes.csv", metadata)
    meta = dict(
        scene=[r["scene"] for r in rows],
        group=["keep"] * len(rows),
        frame=[r["frame"] for r in rows],
        probe_sha256=signature([signature(r) for r in rows]),
        text_sha256=[q["text"] for q in metadata],
        mask=[r["ctx"][31:36] for r in rows],
        noise_seed=np.arange(62001, 62001 + K),
        order_seed=1222240,
    )
    tags = ["3000", "500"]
    if K == 4:
        tags += ["10", "50", "100", "300"]
    if panel == "audit32" and K == 4:
        tags += ["500_out", "500_blocks", "3000_out", "3000_blocks"]
    dump(dest / "schedule.json", dict(panel=panel, k=K, tags=tags, noise=noise[:K].tolist()))
    for tag in tags:
        sub = dest / tag
        sub.mkdir(exist_ok=True)
        for bg in (0, 1):
            arm = ["root", f"G{bg}0", f"G{bg}1"]
            names = ["root"] + [v + "_" + tag for v in arm[1:]]
            cmds = np.array([[x[k] for x in samples] for k in names])
            p = sub / f"bg{bg}.npz"
            np.savez_compressed(
                p, commands=cmds, arm=arm, head_sha256=[head_hash(a) for a in names], **meta
            )
            drift._read(p)
            if panel == "audit32" and K == 4 and tag == "3000":
                with np.load(S / f"drift/audit/bg{bg}.npz") as z:
                    for key in [
                        "commands",
                        "scene",
                        "frame",
                        "mask",
                        "text_sha256",
                        "noise_seed",
                        "head_sha256",
                    ]:
                        ix = np.lexsort((z["frame"], z["scene"]))
                        x = z[key]
                        if key == "commands":
                            x = x[:, ix]
                        elif key in ("scene", "frame", "mask", "text_sha256"):
                            x = x[ix]
                        assert np.array_equal(x, np.load(p)[key]), key
    seal(dest)
    print("sealed", dest.name, flush=True)
    return dest


if __name__ == "__main__":
    for k in [4, 16]:
        pack(sys.argv[1], k)
