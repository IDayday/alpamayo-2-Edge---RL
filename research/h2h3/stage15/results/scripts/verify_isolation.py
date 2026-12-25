"""Verify a distinct actor-admission set per semi-reactive branch. Compare each horizon before reduction."""

from common15 import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor

home = O / "C"


def compare(p):
    c = p.parent.name
    assert (p.parent / "ok.json").is_file()
    old = home / p.relative_to(home / "isolated")
    a = np.load(old)
    b = np.load(p)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return dict(
        case=c,
        frame=p.stem,
        prior_sha=sha(old),
        isolated_sha=sha(p),
        branches=len(a),
        changed=int((a != b).any(1).sum()),
        max_m=float(np.max(abs(a - b))),
    )


def run():
    d = home / "isolated"
    q = sorted(d.glob("*react/*/*.npy"))
    assert len(q) == 3600
    with ThreadPoolExecutor(6) as threads:
        rows = list(threads.map(compare, q))
    writecsv(d / "comparison.csv", rows)
    count = sum(r["changed"] for r in rows)
    runs = list(d.glob("*react/*/ok.json"))
    assert len(runs) == 460
    check = dict(
        protocol="independent per-branch first-appearance state",
        starts=len(q),
        branches=sum(r["branches"] for r in rows),
        same_vectors=sum(not r["changed"] for r in rows),
        changed_branches=count,
        max_change_m=max(r["max_m"] for r in rows),
        runtime_s=sum(js(p)["seconds"] for p in runs),
        original_seal=sha(home / "sealed/SEALED.json"),
        original_scores=sha(home / "results/summary.csv"),
        new_seal=sha(d / "sealed/SEALED.json"),
    )
    dump(d / "isolation.json", check)
    print(check)


if __name__ == "__main__":
    run()
