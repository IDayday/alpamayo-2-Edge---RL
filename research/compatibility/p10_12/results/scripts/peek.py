from jobs import *
import torch

for file in ["Q192.pt", "proxy.pt"]:
    z = torch.load(Y / "study/main" / file, map_location="cpu", weights_only=True, mmap=True)
    print(file, {k: (v.shape if hasattr(v, "shape") else type(v).__name__) for k, v in z.items()})
    print("keys", z["keys"][:2], "lengths", z.get("lengths", [])[:3])
