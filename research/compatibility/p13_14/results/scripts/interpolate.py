from cache import *

authorize()
head = next(j for j in rows("heads") if j["source"] == "interpolate")
d = O / "interpolate"
with claim(d):
    if not checkpoint(head["head"]).exists():
        root = state("root")
        parent = state(head["parent"])
        alpha = float(head["alpha"])
        for k, t in root.items():
            selected = k.startswith(
                (
                    "expert.norm.",
                    "action_out_proj.",
                    *[f"expert.layers.{i}." for i in range(23, 28)],
                )
            )
            if selected and t.is_floating_point():
                root[k] = (t.float() + alpha * (parent[k].float() - t.float())).to(t.dtype)
        tmp = d / "weights.part"
        torch.save(root, tmp)
        tmp.replace(checkpoint(head["head"]))
        write(
            d / "record.json",
            dict(
                head=head["head"],
                parent=head["parent"],
                alpha=alpha,
                source="interpolate",
                state="done",
            ),
        )
