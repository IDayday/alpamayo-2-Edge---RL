from common_h import *

sys.path.insert(0, str(Y))
import audit
from concurrent.futures import ThreadPoolExecutor

h = js(O / "audit/heads.json")
out = {}
for a in ["root", "local", "joint", "rootR", "local2", "joint2", "local3", "joint3"]:
    p = Y / f"eval/{a}"
    rows = js(Y / f"reports/{a}/rows.json")
    todo = []
    for d in p.glob("*"):
        if not (d / "policy.json").exists():
            continue
        z = js(d / "policy.json")
        assert z["sha256"] == h[a]["weights_sha256"] and z["seed"] == 0 and "extension" not in z
        todo.extend((d, f.name) for f in (d / "done").glob("*"))
    assert len(todo) == len(set(t for d, t in todo)) == 280
    with ThreadPoolExecutor(6) as pool:
        for v in pool.map(audit.record, todo):
            assert v == rows[v["token"]]
    out[a] = len(todo)
    print(out, flush=True)
dump(O / "audit/raw_verified.json", out)
