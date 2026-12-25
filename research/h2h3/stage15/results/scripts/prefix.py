"""Replay a prefix of the original full schedule without changing its length or seed."""

import os, sys, inspect

sys.path[:0] = [os.environ["Y"], os.environ["R"]]
from common15 import *
import learn, stage, torch

a = sys.argv[1]
d = O / "prefix" / a
guard(d)


def readonly(name):
    p = Path(os.environ["EMBED_CACHE"]) / (name + ".pt")
    assert p.is_file()
    return p


stage.local = readonly
meta = js(O / "verified.json")[a]
limit = max(meta["missing"])
assert limit in (300, 500) and sha(d / "design.json") == meta["study"]
assert sha(Path(__file__)) == js(O / "lock.json")["code"]["prefix.py"]
src = inspect.getsource(learn.train)
for old, new in [
    ("d=Y/'training'/arm", "d=O/'prefix'/arm"),
    (
        "for k in range(1,len(batches)+1):",
        "assert len(batches)==3000\n    for k in range(1,limit+1):",
    ),
    ("if k==len(batches)or (len(batches)>=1000 and k%1000==0):", "if k in (10,50,100,300,500):"),
    ("if k==len(batches):put", "if k==limit:put"),
    ("run_id=Y.name", "run_id=O.name"),
    ("rec=dict(k=k", "rec=dict(allocated=torch.cuda.max_memory_allocated(),k=k"),
]:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
env = dict(vars(learn), check=guard, O=O, limit=limit)
exec(compile(src, "prefix", "exec"), env)
rank = int(os.environ["LOCAL_RANK"])
if rank == 0:
    (d / "executed.py").write_text(src)
t = time.time()
env["train"](a)
dump(
    d / f"timing{rank}.json",
    dict(start=t, end=time.time(), allocated=torch.cuda.max_memory_allocated(), rank=rank),
)
