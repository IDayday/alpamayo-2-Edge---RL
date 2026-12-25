from common_h import *
from concurrent.futures import ThreadPoolExecutor
import stage

stage.SSD = Path("/tmp") / O.name
assert socket.gethostname() == os.environ["AUTHORIZED_HOST"]


def stageone(row):
    k, n, size, h = row
    assert not (O / "STOP").exists()
    path = stage.local(k)
    digest = sha(path)
    assert sha(Y / f"features/{k}.pt") == digest
    return [k, digest]


with ThreadPoolExecutor(6) as pool:
    v = []
    for i, r in enumerate(pool.map(stageone, js(O / "audit/cache.json"))):
        v.append(r)
        if i % 100 == 0:
            print(i, time.time(), flush=True)
dump(O / "audit/staged_verified.json", v)
