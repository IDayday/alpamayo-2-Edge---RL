"""Use original resident loading/decoding. Swap only before frame zero of an independent episode."""

from common15 import *
import torch, numpy as np, runpy

sys.path.insert(0, str(P.parent / "plugin"))
import edge_server as es

old = es.predict
cur = None
buf = {}
noise = []
tokens = []


def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def predict(m, d):
    global cur
    if d["frame"] == 0:
        cur = js(Path(os.environ["A_CURRENT"]))
        v = js(Path(cur["meta"]))
        h = v["sha256"]
        if h not in buf:
            assert sha(Path(v["snapshot"])) == h and "extension" not in v
            buf[h] = torch.load(v["snapshot"], map_location="cpu", weights_only=True, mmap=True)
        m.expert.load_state_dict(buf[h], strict=True)
        assert all(
            torch.equal(t.cpu(), buf[h][k]) and t.dtype == buf[h][k].dtype
            for k, t in m.expert.state_dict().items()
        )
        print("EXPERT_OK", h, v["version"], len(buf[h]), cur["run_id"], flush=True)
        if not getattr(m, "_trace_ready", False):
            orig = m.sample_trajectories_from_data

            def trace(*args, **kwargs):
                result = orig(*args, **kwargs)
                tokens.append(result[-1]["generated_ids"])
                return result

            m.sample_trajectories_from_data = trace

            def capture(mod, args):
                if not noise:
                    noise.append(args[0].detach().clone())

            m.expert.action_in_proj.register_forward_pre_hook(capture)
            m._trace_ready = True
    assert cur == js(Path(os.environ["A_CURRENT"]))
    noise.clear()
    tokens.clear()
    result = old(m, d)
    assert len(tokens) == len(noise) == 1
    rec = dict(
        frame=d["frame"],
        seed=d["frame"],
        rgb=sha(Path(d["rgb"])),
        timestamps=d["ts"],
        ids=d["ids"],
        nav=d["nav"],
        hist=d["hist"],
        text=tokens[0].tolist(),
        noise=digest(noise[0]),
        plan=signature(result["plan"]),
        head=cur["head"],
        rid=cur["run_id"],
    )
    with (Path(cur["out"]) / "queries.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return result


es.predict = predict
runpy.run_path(str(P / "final_resident.py"), run_name="__main__")
