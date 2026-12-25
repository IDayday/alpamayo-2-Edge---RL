"""Launch one registered cell. Reuse training and change destination, save cadence, instrumentation only."""

import os, sys, inspect

sys.path[:0] = [os.environ["Y"], os.environ["R"]]
from common_h import *
from research.h2h3.design import digest
import learn, stage
from learn import torch

stage.SSD = Path("/tmp") / O.name


def guard(d):
    assert os.environ["AUTHORIZED_HOST"] == socket.gethostname()
    assert os.environ["AUTHORIZED_UID"] in Path("/proc/self/cgroup").read_text()
    assert all(not (v / f).exists() for v in [O, d] for f in ("STOP", "PAUSE", "FAILED"))
    return socket.gethostname()


def verify(a):
    assert a in ("G01", "G10")
    d = O / "training" / a
    guard(d)
    for v in ["frozen_predictions", "readonly_copy"]:
        F = O / v
        assert sha(F / "SHA256SUMS") == (O / "FREEZE_LOCK").read_text().strip()
        sp.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=F, check=True)
    c = js(d / "design.json")
    assert sha(d / "design.json") == js(F / "provenance.json")["design_sha256"][a]
    assert digest(reverse(c["assignment"])) == js(F / "freeze.json")["assignments"][a]
    assert sha(Path(__file__)) == sha(F / "implementation/fit_h.py")
    return d


if __name__ == "__main__":
    a = sys.argv[1]
    d = verify(a)
    code = inspect.getsource(learn.train)
    for old, new in [
        ("d=Y/'training'/arm", "d=O/'training'/arm"),
        ("k%1000==0", "k%500==0"),
        (
            "rec=dict(k=k",
            "rec=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),k=k",
        ),
        ("run_id=Y.name", "run_id=O.name"),
    ]:
        assert code.count(old) == 1
        code = code.replace(old, new)
    namespace = dict(vars(learn), check=guard, O=O)
    exec(compile(code, "archived_train", "exec"), namespace)
    rank = int(os.environ["LOCAL_RANK"])
    if rank == 0:
        (d / "executed.py").write_text(code)
    start = time.time()
    namespace["train"](a)
    dump(
        d / f"timing{rank}.json",
        dict(
            start=start,
            end=time.time(),
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name(rank),
        ),
    )
