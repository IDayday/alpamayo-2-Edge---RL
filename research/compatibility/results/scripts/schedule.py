from observe import *
import copy


def context():
    seal(O / "locked")
    triples = {r["group"]: r for r in csvs(O / "locked/triples.csv")}
    drives = {r[k] for r in triples.values() for k in ("da", "db")}
    assert len(drives) == 6
    retain = {
        t: v
        for t, v in book["keep"].items()
        if cs[t] not in keep and cases[cs[t]]["drive"] not in drives
    }
    repair = {t: v for t, v in book["groups"].items() if cases[cs[t]]["drive"] not in drives}
    return triples, retain, repair


def rowkeys():
    return {
        idx(r): r
        for r in [
            r
            for b in sorted(
                set(core)
                | {cs[t] + "-" + str(book["groups"][t].index(k)) for t, k in arms["G00"].items()}
            )
            for r, _ in learn.entries(data(b))
        ]
        + [r for t in book["keep"].values() for r in t]
    }


def jobid(r):
    return r.get("head", r["group"] + "_" + r["arm"])


known = dict(js(H / "audit/staged_verified.json"))


def verify(n):
    s = Y / "features" / n
    h = js(s.with_suffix(".json"))
    j = js(Path(h["p"]))
    assert (
        h["head"] == M["sha256"]
        and h["checkpoint"] == "b5a"
        and h["frame"] == int(s.name) == j["frame"]
    )
    assert h["sha_rgb"] == j["sha256"] and s.with_suffix(".short").exists()
    rgb = Path(j["rgb"])
    if rgb.exists():
        assert sha(rgb) == h["sha_rgb"]
    src = s.with_suffix(".pt")
    dest = path(n)
    assert src.stat().st_size == h["size"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
    assert dest.stat().st_size == h["size"]
    sig = sha(dest)
    assert sig == (known[n] if n in known else sha(src))
    return n, dict(
        feature=sig,
        rgb=h["sha_rgb"],
        rgb_file=int(rgb.exists()),
        size=h["size"],
        length=h["n"],
        header=sha(s.with_suffix(".json")),
        sensor=sha(Path(h["p"])),
        history=signature(j["hist"]),
        condition=signature([j["nav"], j["ids"], j["ts"]]),
        source="verified" if n in known else "archive",
    )


def make():
    guard()
    verify_inputs()
    tri, retain, repair = context()
    book2 = dict(book, groups=repair, keep=retain)
    choice = {t: arms["G00"][t] for t in repair}
    orders = learn.order(book2, choice, list(tune.values()), 2, 3000, 241225)
    old = rowkeys()
    extra = [r for r in old.values() if r["name"] not in info() and r["owner"] in choice.values()]
    with ThreadPoolExecutor(6) as pool:
        more = dict(pool.map(verify, sorted({r["name"] for r in extra})))
    if extra:
        writecsv(
            AUD / "background_features.csv", [dict(row=idx(r), **more[r["name"]]) for r in extra]
        )
    atomic(O / "background.json", more)
    probe = []
    for b in selected() + keep:
        rr = data(b)["decisions"] if b not in keep else book["keep"][ts[b]]
        seen = {idx(x) for x, _ in samples(b)}
        clean = [x for x in rr if idx(x) not in seen]
        seq = (
            clean
            if len(clean) >= 4
            else sorted(
                clean + [x for x in rr if idx(x) in seen][: 4 - len(clean)], key=lambda x: x["f"]
            )
        )
        for j in np.rint(np.linspace(0, len(seq) - 1, min(4, len(seq)))).astype(int):
            x = seq[j]
            probe.append(dict(branch=b, row=idx(x), p1_overlap=int(idx(x) in seen), phase=2))
    writecsv(AUD / "probes.csv", probe)

    def slot(run, k, rank, s, r, role, on=1, quantile=""):
        key = idx(r)
        assert key in old and old[key]["name"] == r["name"] and old[key]["ctx"] == r["ctx"]
        return dict(
            run=run,
            k=k,
            rank=rank,
            slot=s,
            row=key,
            role=role,
            active=int(on),
            sample=r["role"],
            phase=k % 10,
            quantile=quantile,
        )

    common = []
    for k in range(1, 201):
        for rank, d in enumerate(orders):
            for s, j in enumerate(d["batches"][k - 1]):
                r = d["rows"][j]
                common.append(
                    slot(
                        "warm" if k <= 100 else "post",
                        k,
                        rank,
                        s,
                        r,
                        "K" if r["token"] in retain else "R",
                    )
                )
    writecsv(P2 / "background.csv", common)
    inject = []
    for job in csvs(O / "locked/p2.csv"):
        g = job["group"]
        arm = job["arm"]
        _, x, y = triple(tri[g])
        i = 0
        for a in common[800:808]:
            if a["role"] == "R":
                q = (i + 0.5) / 5
                i += 1
                r = select(y if arm == "Bp" else x, q)
                a = slot(jobid(job), 101, a["rank"], a["slot"], r, "B", arm != "null", q)
            inject.append(dict(a, run=jobid(job)))
        assert i == 5
    writecsv(P2 / "inject.csv", inject)
    p3 = []
    ex = []
    ks = sorted(retain)
    sched = csvs(O / "locked/slots.csv")
    for job in csvs(O / "locked/train.csv"):
        g = job["group"]
        a, x, y = triple(tri[g])
        allowed = bool(data(x)["before"]) == bool(data(y)["before"])
        ex.append(
            dict(
                head=job["head"],
                prefix_matched=int(allowed),
                prefix_x=len(data(x)["before"]),
                prefix_y=len(data(y)["before"]),
            )
        )
        for z in sched:
            if job["seed"] != z["seed"] or g != z["group"]:
                continue
            u, v, w = [(int(z["draw_hex"][j : j + 13], 16) + 0.5) / 2**52 for j in (0, 13, 26)]
            role = z["role"]
            active = 1
            if role == "K":
                r = select(cs[ks[min(int(w * len(ks)), len(ks) - 1)]], v)
            else:
                b = a if role == "A" else job["b"] + "-" + job["ib"]
                active = int(job["active_" + role.lower()])
                r = select(b, v, u < 0.12 and (role == "A" or allowed))
            p3.append(
                slot(
                    job["head"],
                    int(z["step"]),
                    int(z["rank"]),
                    int(z["slot"]),
                    r,
                    role,
                    active,
                    z["draw_hex"],
                )
            )
    writecsv(P3 / "slots.csv", p3)
    writecsv(P3 / "prefix.csv", ex)
    ident = []
    for b in selected() + keep + list(core):
        if b in keep:
            continue
        r = data(b)["decisions"][0]
        z = info()[r["name"]]
        f = torch.load(path(r["name"]), map_location="cpu", weights_only=True, mmap=True)
        ident.append(
            dict(
                branch=b,
                frame=r["f"],
                feature=z["feature"],
                rgb=z["rgb"],
                sensor=z["sensor"],
                history=z["history"],
                condition=z["condition"],
                entry_control=signature(r["ctx"][:5]),
                control=signature(r["ctx"][:21]),
                mask=signature(r["ctx"][31:36]),
                noise=rawhash(f["xs"][0].float().numpy()),
                target=signature(r["ctx"][21:41]),
            )
        )
    ids = {x["branch"]: x for x in ident}
    writecsv(P1 / "entry.csv", list(ids.values()))
    entries = []
    for c, x, y in sorted({(r["b"], r["x"], r["y"]) for r in csvs(O / "plan/edges.csv")}):
        a, b = [ids[c + "-" + j] for j in (x, y)]
        dic = {k: int(a[k] == b[k]) for k in a if k not in ("branch", "target")}
        entries.append(
            dict(
                case=c,
                x=x,
                y=y,
                **dic,
                target_equal=int(a["target"] == b["target"]),
                same_input_new_target=int(all(dic.values()) and a["target"] != b["target"]),
            )
        )
    writecsv(P1 / "paired_entry.csv", entries)
    print("scheduled", len(common), len(inject), len(p3), len(probe))


if __name__ == "__main__":
    make()
