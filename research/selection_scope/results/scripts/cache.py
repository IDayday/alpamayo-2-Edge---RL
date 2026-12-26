from jobs import *
from concurrent.futures import ThreadPoolExecutor
import torch
import native_modules
import learn, tracker, edge_server
torch.set_num_threads(1)
ts = cases()
book = js(Y / "study/main/library.json")
tune = {(r["owner"], r["name"]): r for r in js(Y / "study/main/tune.json")}
cfg = js(Y / "training/u_main/design.json")


def state(head, step=None):
    return torch.load(checkpoint(head, step), map_location="cpu", weights_only=True, mmap=True)


def expert():
    net = edge_server.load(os.environ["WE_MODEL"])
    return net.expert


def feature(name):
    for root in (Path('/tmp/rc242_1222/embed'),Y/'features'):
        try:return torch.load(root/(name+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        except FileNotFoundError:pass
    raise FileNotFoundError('C feature unavailable: '+name)

def length(row):return js(Y/'features'/(row['name']+'.json'))['n']


def bank(records, dim=None):
    dim = dim or max(map(length, records))

    def load(row):
        o = feature(row["name"])
        if dim < o["n"]:
            raise ValueError("Sample exceeds the prescribed attention padding")
        return dict(
            kv=learn.F.pad(o["kv"], (0, 0, 0, dim - o["n"])),
            pos=o["pos"][:, 0],
            vs=o["vs"],
            blocks=o["blocks"],
            native=o["native"][0],
            s=learn.state(o),
            n=torch.tensor(o["n"]),
        )

    result = {}
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(records), 8):
            data = learn.assemble(list(pool.map(load, records[i : i + 8])))
            for k, t in data.items():
                if k not in result:
                    result[k] = t.new_empty(len(records), *t.shape[1:])
                result[k][i : i + len(t)].copy_(t)
    for k in ("ctx", "alpha", "base"):
        result[k] = torch.tensor([x[k] for x in records], device="cuda")
    result["repair"] = torch.tensor([x["role"] == "repair" for x in records], device="cuda")
    targets=[r.get('xy',[])[:40] for r in records]
    result['xy']=torch.tensor([v+[[0.,0.]]*(40-len(v)) for v in targets],device='cuda')
    result['valid']=torch.tensor([[True]*len(v)+[False]*(40-len(v)) for v in targets],device='cuda')
    return result


